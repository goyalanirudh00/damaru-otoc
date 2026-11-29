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
                diag += kappa * protocol.get("w_hc", 1.0) * D[i, j] * 2 * _zdiag(i, N) * _zdiag(j, N)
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
    """exp(-i theta sum_poke I_axis) = product of single-spin rotations."""
    r = expm(-1j * protocol["poke_angle"] * _PAULI[protocol.get("poke_axis", "x")])
    out = np.eye(1)
    for s in spins:
        out = np.kron(out, r if s["name"] in protocol["poke_group"] else np.eye(2))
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
