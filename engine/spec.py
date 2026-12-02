"""Load and validate a spec file (one YAML per experiment)."""
import csv
from pathlib import Path

import numpy as np
import yaml

REQUIRED = {
    "molecule": ["spins", "geometry"],
    "environment": ["order_matrix", "gammas"],
    "params": [],
    "protocol": ["echo_type", "probe", "poke_group", "times_ms", "datasets"],
    "data": ["curves"],
    "fit": ["params", "init", "bounds"],
}

# Every key the engine understands, per section. Anything else is a typo or an unbuilt
# option, and would otherwise be ignored while the engine quietly used a default.
KNOWN = {
    "environment": {"solvent", "field_axis", "order_matrix", "prefactor_scale", "gammas"},
    "protocol": {"echo_type", "probe", "probe_op", "poke_group", "poke_angle", "poke_axis",
                 "chemical_shifts_hz", "poke_rad_per_hz", "j_hc_hz",
                 "c13_pulses", "kappa", "hh_sign", "w_hc", "field_spins", "t_c_ms",
                 "reversal", "normalisation", "times_ms", "datasets",
                 "trotter_dt_ms", "trotter_order"},             # circuit plug-in only
    "fit": {"params", "init", "bounds", "scan"},
}
KNOWN_DATASET = {"name", "phi", "h_khz", "times_ms"}

# Settings with only one behaviour built so far. Any other value must fail, not be ignored:
# a physics answer that needs a different value needs code before the spec can say it.
IMPLEMENTED = {
    ("environment", "field_axis"): {"z"},
    ("environment", "order_matrix"): {"diagonal"},
    ("protocol", "echo_type"): {"tardis_exact", "tardis_circuit"},
    ("protocol", "trotter_order"): {1, 2},
    ("protocol", "probe_op"): {"x", "y", "z"},
    ("protocol", "c13_pulses"): {"identity"},
    ("protocol", "reversal"): {"exact"},
    ("protocol", "normalisation"): {"trace"},
}


def _check_keys(name: str, spec: dict) -> None:
    for section, allowed in KNOWN.items():
        unknown = set(spec[section]) - allowed
        if unknown:
            raise ValueError(f"{name}: unknown key(s) in '{section}': {', '.join(sorted(unknown))}")
    for ds in spec["protocol"]["datasets"]:
        unknown = set(ds) - KNOWN_DATASET
        if unknown:
            raise ValueError(f"{name}: unknown key(s) in dataset '{ds.get('name')}': {', '.join(sorted(unknown))}")
    for (section, key), allowed in IMPLEMENTED.items():
        if key in spec[section] and spec[section][key] not in allowed:
            raise ValueError(f"{name}: {section}.{key} = {spec[section][key]!r} is not implemented "
                             f"(the engine only does {', '.join(map(repr, sorted(allowed)))})")


def _check_poke(name: str, spec: dict) -> None:
    """poke_axis is 'x', 'y', 'z' or a nonzero 3-vector. The poke angle is either poke_angle
    (one angle, or a {spin: angle} map) or chemical_shifts_hz with poke_rad_per_hz, which
    gives each spin theta = poke_rad_per_hz * shift (the paper's Eq. S34). Builds poke_angle."""
    pr = spec["protocol"]
    names = {s["name"] for s in spec["molecule"]["spins"]}
    axis = pr.get("poke_axis", "x")
    if isinstance(axis, str):
        if axis not in ("x", "y", "z"):
            raise ValueError(f"{name}: protocol.poke_axis = {axis!r} is not implemented "
                             "(the engine does 'x', 'y', 'z' or a 3-vector)")
    elif len(axis) != 3 or not np.any(np.asarray(axis, dtype=float)):
        raise ValueError(f"{name}: protocol.poke_axis must be 'x', 'y', 'z' or a nonzero 3-vector")
    if "chemical_shifts_hz" in pr:
        if "poke_angle" in pr:
            raise ValueError(f"{name}: give poke_angle or chemical_shifts_hz, not both")
        if "poke_rad_per_hz" not in pr:
            raise ValueError(f"{name}: chemical_shifts_hz needs poke_rad_per_hz")
        missing = [n for n in pr["poke_group"] if n not in pr["chemical_shifts_hz"]]
        if missing:
            raise ValueError(f"{name}: poke_group spin(s) without a chemical shift: {', '.join(missing)}")
        pr["poke_angle"] = {n: pr["poke_rad_per_hz"] * pr["chemical_shifts_hz"][n] for n in pr["poke_group"]}
    elif "poke_rad_per_hz" in pr:
        raise ValueError(f"{name}: poke_rad_per_hz needs chemical_shifts_hz")
    if "poke_angle" not in pr:
        raise ValueError(f"{name}: missing 'protocol.poke_angle' (or chemical_shifts_hz)")
    if isinstance(pr["poke_angle"], dict):
        missing = [n for n in pr["poke_group"] if n not in pr["poke_angle"]]
        if missing:
            raise ValueError(f"{name}: poke_group spin(s) without a poke angle: {', '.join(missing)}")
    for key in ("chemical_shifts_hz", "j_hc_hz"):
        unknown = set(pr.get(key, {})) - names
        if unknown:
            raise ValueError(f"{name}: protocol.{key} names unknown spin(s): {', '.join(sorted(unknown))}")
    types = {s["name"]: s["type"] for s in spec["molecule"]["spins"]}
    n_c = sum(t != "H" for t in types.values())
    if pr.get("j_hc_hz") and (n_c != 1 or any(types[n] != "H" for n in pr["j_hc_hz"])):
        raise ValueError(f"{name}: protocol.j_hc_hz is keyed by hydrogen and needs exactly one carbon")


def get_path(spec: dict, path: str):
    """Resolve a dotted path like 'protocol.kappa' or 'molecule.rules.0'."""
    node = spec
    for key in path.split("."):
        node = node[int(key)] if isinstance(node, list) else node[key]
    return node


def load_spec(path) -> dict:
    path = Path(path)
    spec = yaml.safe_load(path.read_text())
    for section, keys in REQUIRED.items():
        if section not in spec:
            raise ValueError(f"{path.name}: missing section '{section}'")
        for k in keys:
            if k not in spec[section]:
                raise ValueError(f"{path.name}: missing '{section}.{k}'")
    _check_keys(path.name, spec)
    _check_poke(path.name, spec)
    for a in spec.get("assumptions", []):
        try:
            get_path(spec, a["path"])
        except (KeyError, IndexError, ValueError) as e:
            raise ValueError(f"{path.name}: assumption path '{a['path']}' does not resolve") from e
    names = [s["name"] for s in spec["molecule"]["spins"]]
    for n in [spec["protocol"]["probe"], *spec["protocol"]["poke_group"]]:
        if n not in names:
            raise ValueError(f"{path.name}: protocol names unknown spin '{n}'")
    for p in spec["fit"]["params"]:
        if p not in spec["params"]:
            raise ValueError(f"{path.name}: fit param '{p}' has no value in params")
    # A dataset may give its on-site field as a frequency, h_khz, as the paper's Fig. S14 does.
    # The echo plug-ins take the phase phi with h = 3 phi / (2 pi t_c) in rad/s, so convert.
    for ds in spec["protocol"]["datasets"]:
        if "h_khz" in ds:
            if "phi" in ds:
                raise ValueError(f"{path.name}: dataset '{ds['name']}' gives both phi and h_khz")
            h = 2 * np.pi * ds["h_khz"] * 1e3                 # rad/s
            ds["phi"] = 2 * np.pi * spec["protocol"]["t_c_ms"] * 1e-3 * h / 3
    # Data paths are relative to the spec file.
    for k in ("curves", "real_curves"):
        if k in spec["data"]:
            spec["data"][k] = str((path.parent / spec["data"][k]).resolve())
    return spec


def load_curves(csv_path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """CSV with columns dataset,t_ms,signal -> {dataset: (t_ms, signal)}."""
    rows: dict[str, list] = {}
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            rows.setdefault(r["dataset"], []).append((float(r["t_ms"]), float(r["signal"])))
    return {k: (np.array([t for t, _ in v]), np.array([s for _, s in v])) for k, v in rows.items()}


def write_curves(csv_path, curves: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "t_ms", "signal"])
        for name, (t, s) in curves.items():
            for ti, si in zip(t, s):
                w.writerow([name, f"{ti:.6g}", f"{si:.10g}"])
