"""Stage 3 (reference plug-in): exact TARDIS echo by full diagonalisation.

H_eff = kappa * [ hh_sign * sum_{H<H} d_ij (I+_i I+_j + I-_i I-_j)
                  + w_hc * sum_{H,C} d_ij 2 Iz_i Sz_j ]
        + h * sum_{field spins} Iz,     h = 3 phi / (2 pi t_c)

Echo: forward U(t) = exp(-i H t), poke P on the poke group, exact reverse U(t)^dag.
V = U^dag P U,  F(t) = Tr[A V A V^dag] / Tr[A^2], A = probe spin operator along
protocol['probe_op'] (x: transverse 13C magnetisation; Sz would commute with H_eff).
F(0) = 1, F = 1 without a poke, and F <= 1 (Cauchy-Schwarz).
H_eff is real symmetric in the Z basis, so one eigh per dataset gives every time.
"""
import numpy as np
from scipy.linalg import expm

_SX = np.array([[0, 0.5], [0.5, 0]])
_SY = np.array([[0, -0.5j], [0.5j, 0]])
_SZ = np.diag([0.5, -0.5])
_SP = np.array([[0.0, 1.0], [0.0, 0.0]])
_SM = _SP.T
_PAULI = {"x": _SX, "y": _SY, "z": _SZ}


def _op(single: np.ndarray, k: int, N: int) -> np.ndarray:
    out = np.eye(1)
    for j in range(N):
        out = np.kron(out, single if j == k else np.eye(2))
    return out


def _zdiag(k: int, N: int) -> np.ndarray:
    """Diagonal of Sz_k as a vector (spin 0 = most significant bit)."""
    bits = (np.arange(2**N) >> (N - 1 - k)) & 1
    return 0.5 - bits


def build_hamiltonian(D: np.ndarray, protocol: dict, spins: list[dict], phi: float) -> np.ndarray:
    N = len(spins)
    is_h = [s["type"] == "H" for s in spins]
    kappa = protocol.get("kappa", 1.0)
    H = np.zeros((2**N, 2**N))
    diag = np.zeros(2**N)
    for i in range(N):
        for j in range(i + 1, N):
            if is_h[i] and is_h[j]:
                dq = _op(_SP, i, N) @ _op(_SP, j, N)
                H += kappa * protocol.get("hh_sign", 1) * D[i, j] * (dq + dq.T)
            elif is_h[i] != is_h[j]:
                diag += kappa * protocol.get("w_hc", 1.0) * D[i, j] * 2 * _zdiag(i, N) * _zdiag(j, N)
    if phi:
        h = 3 * phi / (2 * np.pi * protocol["t_c_ms"] * 1e-3)
        for k, s in enumerate(spins):
            if s["type"] == protocol.get("field_spins", "H"):
                diag += h * _zdiag(k, N)
    return H + np.diag(diag)


def poke_unitary(protocol: dict, spins: list[dict]) -> np.ndarray:
    names = [s["name"] for s in spins]
    N = len(spins)
    gen = sum(_op(_PAULI[protocol.get("poke_axis", "x")], names.index(n), N) for n in protocol["poke_group"])
    return expm(-1j * protocol["poke_angle"] * gen)


def spin_weights(O: np.ndarray, N: int) -> np.ndarray:
    """Per-spin weight of operator O: 1 - |Tr_k(O) (x) I/2|^2 / |O|^2 (Frobenius)."""
    T = O.reshape((2,) * (2 * N))
    norm2 = np.vdot(O, O).real
    w = np.empty(N)
    for k in range(N):
        red = np.trace(T, axis1=k, axis2=N + k)
        w[k] = 1 - 0.5 * np.vdot(red, red).real / norm2
    return w


def simulate_echo(D: np.ndarray, protocol: dict, spins: list[dict], *, return_cone: bool = False):
    """-> {dataset: F(t)}; with return_cone also {dataset: (n_times, N) spin weights of A(t)}."""
    N = len(spins)
    names = [s["name"] for s in spins]
    A = _op(_PAULI[protocol.get("probe_op", "x")], names.index(protocol["probe"]), N)
    norm = np.trace(A @ A).real
    P = poke_unitary(protocol, spins)
    curves, cones = {}, {}
    for ds in protocol["datasets"]:
        t = np.asarray(ds.get("times_ms", protocol["times_ms"]), dtype=float) * 1e-3
        E, Q = np.linalg.eigh(build_hamiltonian(D, protocol, spins, ds.get("phi", 0.0)))
        Pt = Q.T @ P @ Q
        Aq = Q.T @ A @ Q if return_cone else None          # probe operator in the eigenbasis
        F, cone = np.empty(len(t)), []
        for n, tn in enumerate(t):
            ph = np.exp(1j * E * tn)
            V = Q @ ((ph[:, None] * Pt) * ph.conj()[None, :]) @ Q.T   # U^dag P U
            F[n] = np.vdot(V, A @ V @ A).real / norm          # Tr[A V A V^dag]
            if return_cone:
                O = Q @ ((ph[:, None] * Aq) * ph.conj()[None, :]) @ Q.T  # A(t) = U^dag A U
                cone.append(spin_weights(O, N))
        curves[ds["name"]] = F
        if return_cone:
            cones[ds["name"]] = np.array(cone)
    return (curves, cones) if return_cone else curves
