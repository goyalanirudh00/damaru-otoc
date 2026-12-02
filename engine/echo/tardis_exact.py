"""Stage 3 (reference plug-in): exact TARDIS echo by full diagonalisation.

H_eff = kappa * [ hh_sign * sum_{H<H} d_ij (I+_i I+_j + I-_i I-_j)
                  + w_hc * sum_{H,C} (d_ij + pi J_ij) 2 Iz_i Sz_j ]
        + h * sum_{field spins} Iz,     h = 3 phi / (2 pi t_c)

J_ij (Hz) is the scalar coupling of protocol['j_hc_hz']: the paper's D + J/2 (Eq. S30), in rad/s.
Echo: forward U(t) = exp(-i H t), poke P on the poke group, exact reverse U(t)^dag.
The poke rotates each poke-group spin k by its own angle theta_k about one axis n:
P = prod_k exp(-i theta_k n.I_k). n is 'x', 'y', 'z' or a 3-vector (normalised here).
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


_AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}


def poke_axis(protocol: dict) -> np.ndarray:
    """Unit vector of the poke rotation axis."""
    a = protocol.get("poke_axis", "x")
    n = np.asarray(_AXES[a] if isinstance(a, str) else a, dtype=float)
    return n / np.linalg.norm(n)


def poke_angles(protocol: dict, spins: list[dict]) -> dict[int, float]:
    """{spin index: rotation angle} over the poke group. poke_angle is one angle for the
    whole group or a {spin name: angle} map (the loader builds one from chemical shifts)."""
    a = protocol["poke_angle"]
    return {k: float(a[s["name"]] if isinstance(a, dict) else a)
            for k, s in enumerate(spins) if s["name"] in protocol["poke_group"]}


def hc_rate(D: np.ndarray, protocol: dict, spins: list[dict], i: int, j: int) -> float:
    """H-13C coupling of the 2 Iz Sz term, rad/s: D_ij + pi J_ij (paper: D + J/2 in Hz)."""
    h = spins[i]["name"] if spins[i]["type"] == "H" else spins[j]["name"]
    return D[i, j] + np.pi * protocol.get("j_hc_hz", {}).get(h, 0.0)


def coupling_hamiltonian(D: np.ndarray, protocol: dict, spins: list[dict]) -> np.ndarray:
    """kappa * (H-H double-quantum + H-13C 2 Iz Sz) as a dense real matrix."""
    N = len(spins)
    is_h = [s["type"] == "H" for s in spins]
    kappa = protocol.get("kappa", 1.0)
    idx = np.arange(2**N)
    H = np.zeros((2**N, 2**N))
    diag = np.zeros(2**N)
    for i in range(N):
        for j in range(i + 1, N):
            if is_h[i] and is_h[j]:
                # I+_i I+_j takes both spins from down (bit 1) to up (bit 0); plus its transpose
                mask = (1 << (N - 1 - i)) | (1 << (N - 1 - j))
                b = idx[(idx & mask) == mask]
                c = kappa * protocol.get("hh_sign", 1) * D[i, j]
                H[b ^ mask, b] += c
                H[b, b ^ mask] += c
            elif is_h[i] != is_h[j]:
                diag += kappa * protocol.get("w_hc", 1.0) * hc_rate(D, protocol, spins, i, j) * 2 * _zdiag(i, N) * _zdiag(j, N)
    return H + np.diag(diag)


def field_diag(protocol: dict, spins: list[dict], phi: float) -> np.ndarray:
    """Diagonal of h * sum Iz over the field spins, h = 3 phi / (2 pi t_c) in rad/s."""
    N = len(spins)
    out = np.zeros(2**N)
    if phi:
        h = 3 * phi / (2 * np.pi * protocol["t_c_ms"] * 1e-3)
        for k, s in enumerate(spins):
            if s["type"] == protocol.get("field_spins", "H"):
                out += h * _zdiag(k, N)
    return out


def build_hamiltonian(D: np.ndarray, protocol: dict, spins: list[dict], phi: float) -> np.ndarray:
    return coupling_hamiltonian(D, protocol, spins) + np.diag(field_diag(protocol, spins, phi))


def poke_unitary(protocol: dict, spins: list[dict]) -> np.ndarray:
    """prod_k exp(-i theta_k n.I_k) over the poke group: a product of single-spin rotations."""
    n = poke_axis(protocol)
    nI = n[0] * _SX + n[1] * _SY + n[2] * _SZ
    angles = poke_angles(protocol, spins)
    out = np.eye(1)
    for k in range(len(spins)):
        out = np.kron(out, expm(-1j * angles[k] * nI) if k in angles else np.eye(2))
    return out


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
    H0 = coupling_hamiltonian(D, protocol, spins)
    curves, cones = {}, {}
    for ds in protocol["datasets"]:
        t = np.asarray(ds.get("times_ms", protocol["times_ms"]), dtype=float) * 1e-3
        H = H0 + np.diag(field_diag(protocol, spins, ds.get("phi", 0.0)))
        E, Q = np.linalg.eigh(H)
        Pt = Q.T @ P @ Q                                    # everything in the eigenbasis
        At = Q.T @ A @ Q
        F, cone = np.empty(len(t)), []
        for n, tn in enumerate(t):
            ph = np.exp(1j * E * tn)
            Vt = (ph[:, None] * Pt) * ph.conj()[None, :]    # U^dag P U
            AV = At @ Vt.real + 1j * (At @ Vt.imag)          # real @ complex as two real matmuls
            AVA = AV.real @ At + 1j * (AV.imag @ At)
            F[n] = np.vdot(Vt, AVA).real / norm               # Tr[A V A V^dag]
            if return_cone:
                Ot = (ph[:, None] * At) * ph.conj()[None, :]  # A(t) = U^dag A U
                cone.append(spin_weights(Q @ Ot @ Q.T, N))
        curves[ds["name"]] = F
        if return_cone:
            cones[ds["name"]] = np.array(cone)
    return (curves, cones) if return_cone else curves
