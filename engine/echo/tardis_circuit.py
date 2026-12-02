"""Stage 3 (circuit plug-in): the TARDIS echo as a Trotterised gate circuit.

Same H_eff as tardis_exact, split into terms that each become one rotation gate:

    H-H pair flip  kappa*hh_sign*d_ij (I+I+ + I-I-) = c/2 (XX - YY)  ->  RXX(c dt), RYY(-c dt)
    H-13C link     kappa*w_hc*(d_ij + pi J_ij) 2 Iz Sz = c/2 ZZ       ->  RZZ(c dt)
    field          h Iz                              = h/2 Z          ->  RZ(h dt)
    poke           exp(-i theta n.I), per spin       ->  R_axis(theta), or for a general axis
                   n = (sin b cos a, sin b sin a, cos b):  RZ(-a) RY(-b) RZ(theta) RY(b) RZ(a)

with R_P(a) = exp(-i a/2 P). XX and YY on the same pair commute, so each pair flip is exact;
the only approximation is splitting time into ticks (Trotter steps). Order 2 (default) is the
symmetric split: half the diagonal terms, the pair flips forward at half angle, the pair
flips backward at half angle, half the diagonal terms. Every tick reads the same both ways.

The reverse half is the exact inverse of the Trotterised forward half (gates in reverse
order, angles negated), matching the `reversal: exact` assumption of the exact plug-in.

Qubit order = spin order in the spec; qubit 0 is the most significant bit and bit 0 = spin up
(Z = +1), as in tardis_exact.
"""
from dataclasses import dataclass
import math

import numpy as np

from .tardis_exact import _op, _PAULI, hc_rate, poke_angles, poke_axis

DEFAULT_DT_MS = 0.0125     # largest tick: 273 symmetric ticks at 3.4 ms keep toluene within 0.001
                           # of the exact simulator (5e-4; a 0.025 ms tick gives 2e-3)


@dataclass(frozen=True)
class Gate:
    kind: str              # rx ry rz rxx ryy rzz
    qubits: tuple[int, ...]
    angle: float           # rad, R_P(angle) = exp(-i angle/2 P)

    def inverse(self) -> "Gate":
        return Gate(self.kind, self.qubits, -self.angle)


_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]])
_Z = np.diag([1.0 + 0j, -1.0])
_P1 = {"rx": _X, "ry": _Y, "rz": _Z}
_P2 = {"rxx": np.kron(_X, _X), "ryy": np.kron(_Y, _Y), "rzz": np.kron(_Z, _Z)}


def gate_matrix(g: Gate) -> np.ndarray:
    """exp(-i a/2 P) = cos(a/2) I - i sin(a/2) P, since P^2 = I."""
    P = _P1[g.kind] if g.kind in _P1 else _P2[g.kind]
    return math.cos(g.angle / 2) * np.eye(len(P)) - 1j * math.sin(g.angle / 2) * P


# --- circuit construction ---------------------------------------------------------------

def _terms(D, protocol, spins, phi):
    """(pair-flip gates, diagonal gates) for one unit of time: angles are rad per second."""
    N = len(spins)
    is_h = [s["type"] == "H" for s in spins]
    kappa = protocol.get("kappa", 1.0)
    flips, diag = [], []
    for i in range(N):
        for j in range(i + 1, N):
            if is_h[i] and is_h[j]:
                c = kappa * protocol.get("hh_sign", 1) * D[i, j]
                flips.append((("rxx", (i, j), c), ("ryy", (i, j), -c)))
            elif is_h[i] != is_h[j]:
                diag.append(("rzz", (i, j), kappa * protocol.get("w_hc", 1.0) * hc_rate(D, protocol, spins, i, j)))
    if phi:
        h = 3 * phi / (2 * np.pi * protocol["t_c_ms"] * 1e-3)
        diag += [("rz", (k,), h) for k, s in enumerate(spins) if s["type"] == protocol.get("field_spins", "H")]
    return flips, diag


def tick(D, protocol, spins, phi: float, dt: float) -> list[Gate]:
    """One Trotter step of length dt seconds."""
    flips, diag = _terms(D, protocol, spins, phi)
    order = protocol.get("trotter_order", 2)

    def gates(terms, scale):
        return [Gate(k, q, rate * dt * scale) for k, q, rate in terms]

    flat = [t for pair in flips for t in pair]
    if order == 1:
        return gates(diag, 1) + gates(flat, 1)
    if order == 2:
        back = [t for pair in reversed(flips) for t in pair]
        return gates(diag, 0.5) + gates(flat, 0.5) + gates(back, 0.5) + gates(diag, 0.5)
    raise ValueError(f"trotter_order must be 1 or 2, not {order!r}")


def n_ticks(t_s: float, protocol: dict) -> int:
    dt_max = protocol.get("trotter_dt_ms", DEFAULT_DT_MS) * 1e-3
    return max(1, math.ceil(t_s / dt_max - 1e-9))


def poke(protocol: dict, spins: list[dict]) -> list[Gate]:
    """exp(-i theta_k n.I_k) = exp(-i theta_k/2 n.sigma) on each poke-group spin k.

    Along x, y or z that is one gate R_axis(theta). Otherwise rotate n onto z, turn about z,
    and rotate back: five gates per spin, kept even at theta = 0 so a no-poke run carries
    the same gates (and so the same gate noise) as the poked run."""
    angles = poke_angles(protocol, spins)
    axis = protocol.get("poke_axis", "x")
    if isinstance(axis, str):
        return [Gate("r" + axis, (k,), th) for k, th in angles.items()]
    n = poke_axis(protocol)
    b = math.acos(max(-1.0, min(1.0, n[2])))         # polar angle of n
    a = math.atan2(n[1], n[0])                        # azimuth of n
    out = []
    for k, th in angles.items():
        # time order: RZ(-a), RY(-b) take n to z; RZ(th); RY(b), RZ(a) take z back to n
        seq = [("rz", -a), ("ry", -b), ("rz", th), ("ry", b), ("rz", a)]
        out += [Gate(kind, (k,), ang) for kind, ang in seq]
    return out


def inverse(gates: list[Gate]) -> list[Gate]:
    return [g.inverse() for g in reversed(gates)]


def echo_circuit(D, protocol, spins, phi: float, t_s: float) -> list[Gate]:
    """Forward ticks, poke, exact inverse of the forward ticks: the circuit run on hardware
    after preparing a start state; then M is measured along protocol['probe_op']."""
    n = n_ticks(t_s, protocol)
    forward = tick(D, protocol, spins, phi, t_s / n) * n
    return forward + poke(protocol, spins) + inverse(forward)


# --- statevector simulation ---------------------------------------------------------------

def apply(gates: list[Gate], psi: np.ndarray, N: int) -> np.ndarray:
    """Apply gates to psi of shape (2**N,) or (2**N, B): a batch of B statevectors."""
    batch = psi.shape[1:]
    T = psi.reshape((2,) * N + batch)
    for g in gates:
        U = gate_matrix(g).reshape((2,) * (2 * len(g.qubits)))
        k = len(g.qubits)
        T = np.tensordot(U, T, axes=(list(range(k, 2 * k)), list(g.qubits)))
        T = np.moveaxis(T, list(range(k)), list(g.qubits))
    return T.reshape((2**N,) + batch)


def unitary(gates: list[Gate], N: int) -> np.ndarray:
    return apply(gates, np.eye(2**N, dtype=complex), N)


def echo_unitary(D, protocol, spins, phi: float, t_s: float) -> np.ndarray:
    """V = U_c^dag P U_c for the Trotterised U_c: same gates as echo_circuit, built by
    simulating one tick and raising it to the number of ticks."""
    N = len(spins)
    n = n_ticks(t_s, protocol)
    Ut = np.linalg.matrix_power(unitary(tick(D, protocol, spins, phi, t_s / n), N), n)
    P = unitary(poke(protocol, spins), N)
    return Ut.conj().T @ P @ Ut


def simulate_echo(D, protocol, spins, *, return_cone=False):
    """Same interface and normalisation as tardis_exact.simulate_echo:
    F(t) = Tr[A V A V^dag] / Tr[A^2], A = probe spin operator."""
    if return_cone:
        raise NotImplementedError("light-cone weights come from the exact plug-in only")
    N = len(spins)
    names = [s["name"] for s in spins]
    A = _op(_PAULI[protocol.get("probe_op", "x")], names.index(protocol["probe"]), N)
    norm = np.trace(A @ A).real
    curves = {}
    for ds in protocol["datasets"]:
        t = np.asarray(ds.get("times_ms", protocol["times_ms"]), dtype=float) * 1e-3
        F = np.empty(len(t))
        for n, tn in enumerate(t):
            V = echo_unitary(D, protocol, spins, ds.get("phi", 0.0), tn)
            F[n] = np.trace(A @ V @ A @ V.conj().T).real / norm
        curves[ds["name"]] = F
    return curves


def sample_echo(D, protocol, spins, phi: float, t_s: float, shots: int, rng) -> tuple[float, float]:
    """Random-start estimate of F (Algorithm tab, section 7), as the hardware would give it.

    Each shot: probe in the + or - eigenstate of its axis at random, every other qubit a
    random 0 or 1; run the echo circuit; measure the probe on the same axis; score
    (outcome sign) x (start sign). The mean score estimates F. Returns (mean, std error).
    Shots are drawn from exact outcome probabilities, so the only error is shot noise.
    """
    N = len(spins)
    names = [s["name"] for s in spins]
    p = names.index(protocol["probe"])
    S = _PAULI[protocol.get("probe_op", "x")] * 2              # Pauli on the probe
    evals, evecs = np.linalg.eigh(S)                           # columns: -1, +1 eigenstates
    V = echo_unitary(D, protocol, spins, phi, t_s)
    O = V.conj().T @ _op(S, p, N) @ V                          # probe Pauli after the echo
    sign = rng.choice([-1, 1], size=shots)
    bits = rng.integers(0, 2, size=(shots, N))
    psi = np.ones((1, shots), dtype=complex)
    for k in range(N):
        one = evecs[:, (sign > 0).astype(int)] if k == p else np.eye(2)[:, bits[:, k]]
        psi = np.einsum("as,bs->abs", psi, one).reshape(-1, shots)
    expect = np.einsum("as,ab,bs->s", psi.conj(), O, psi).real
    outcome = np.where(rng.random(shots) < (1 + expect) / 2, 1, -1)
    score = outcome * sign
    return float(score.mean()), float(score.std(ddof=1) / math.sqrt(shots))


def gate_counts(gates: list[Gate]) -> dict[str, int]:
    out: dict[str, int] = {}
    for g in gates:
        out[g.kind] = out.get(g.kind, 0) + 1
    return out
