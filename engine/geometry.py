"""Stage 1: molecule layer + unknowns -> spin positions in Å.

Returns (N, 3), or (K, N, 3) when the molecule has a fast rotor sampled at K angles
(build_couplings averages over the leading axis).
"""
import numpy as np


def _explicit(g: dict) -> dict[str, np.ndarray]:
    return {name: np.array(xyz, dtype=float) for name, xyz in g["positions"].items()}


def _aryl_methyl(g: dict) -> dict[str, np.ndarray]:
    """Toluene-like: regular hexagon in xy, C4 (= M) on +x, C1 (methyl) on -x.

    Ring carbon k sits at angle 60*(4-k) degrees, so C3 at 60, C2 at 120, ...
    Methyl H positions come back as (K, 3) over K rotor angles.
    """
    R, ch = g["cc"], g["ch"]
    atoms = {}
    for k in range(1, 7):
        a = np.deg2rad(60.0 * (4 - k))
        u = np.array([np.cos(a), np.sin(a), 0.0])
        atoms[f"C{k}"] = R * u
        if k == 4:
            atoms["M"] = R * u
        if k != 1:
            atoms[f"H{k}"] = (R + ch) * u
    cme = np.array([-(R + g["c_cme"]), 0.0, 0.0])
    tilt = np.deg2rad(180.0 - 109.4712206)          # H off the rotor axis (-x)
    K = g.get("n_rotor", 1)
    phi0 = np.arange(K) * 2 * np.pi / K               # each H sweeps the full turn (fast rotation)
    for m in range(3):
        phi = phi0 + 2 * np.pi * m / 3
        d = np.stack([-np.cos(tilt) * np.ones(K),
                      np.sin(tilt) * np.cos(phi),
                      np.sin(tilt) * np.sin(phi)], axis=1)
        atoms[f"HM{m + 1}"] = cme + g["cme_h"] * d
    return atoms


BUILDERS = {"explicit": _explicit, "aryl_methyl": _aryl_methyl}


def _set_distance(atoms: dict, rule: dict, value: float) -> None:
    """Move `movers` along `axis` (each by sign * delta/2) so the pair is `value` apart along it."""
    axis = np.asarray(rule["axis"], dtype=float)
    axis /= np.linalg.norm(axis)
    a, b = rule["pair"]
    current = abs(np.dot(atoms[b] - atoms[a], axis))
    delta = (value - current) / 2
    for name, sign in rule["movers"].items():
        atoms[name] = atoms[name] + sign * delta * axis


RULES = {"set_distance": _set_distance}


def build_geometry(molecule: dict, params: dict) -> np.ndarray:
    g = molecule["geometry"]
    atoms = BUILDERS[g["builder"]](g)
    for rule in molecule.get("rules", []):
        RULES[rule["kind"]](atoms, rule, params[rule["param"]])
    names = [s["name"] for s in molecule["spins"]]
    K = max(atoms[n].shape[0] if atoms[n].ndim == 2 else 1 for n in names)
    pos = np.stack([np.broadcast_to(atoms[n], (K, 3)) for n in names], axis=1)
    return pos[0] if K == 1 else pos
