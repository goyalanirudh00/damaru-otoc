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
