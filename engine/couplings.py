"""Stage 2: positions + environment -> dipolar couplings D_ij (rad/s), spec sheet 2.

D_ij = -(mu0/4pi) gamma_i gamma_j hbar / r_ij^3 * sum_ab S_ab cos_a cos_b
"""
import numpy as np

MU0_OVER_4PI = 1e-7          # T m / A
HBAR = 1.054571817e-34       # J s


def order_matrix(env: dict, params: dict) -> np.ndarray:
    if env["order_matrix"] != "diagonal":
        raise ValueError(f"unknown order_matrix form {env['order_matrix']!r}")
    sxx, syy = params["S_xx"], params["S_yy"]
    return np.diag([sxx, syy, -(sxx + syy)])


def build_couplings(pos: np.ndarray, env: dict, params: dict, spins: list[dict]) -> np.ndarray:
    pos = pos if pos.ndim == 3 else pos[None]                 # (K, N, 3)
    gam = np.array([float(env["gammas"][s["type"]]) for s in spins])  # PyYAML reads 1.0e6 as a string
    S = order_matrix(env, params)
    rvec = pos[:, None, :, :] - pos[:, :, None, :]            # (K, N, N, 3)
    r = np.linalg.norm(rvec, axis=-1)
    N = len(spins)
    off = ~np.eye(N, dtype=bool)
    u = np.zeros_like(rvec)
    u[:, off] = rvec[:, off] / r[:, off, None]
    ang = np.einsum("kija,ab,kijb->kij", u, S, u)
    r_m = np.where(off, r, 1.0) * 1e-10
    pref = -env.get("prefactor_scale", 1.0) * MU0_OVER_4PI * HBAR * np.outer(gam, gam)
    D = np.where(off, pref * ang / r_m**3, 0.0)
    return D.mean(axis=0)
