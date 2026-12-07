"""Molecule drawing and signal-spread data for site/index.html, merged into site/data.json (under a minute).

    python scripts/make_site_extra.py        # run after scripts/make_site_data.py

- molecule: 2D (x, y) positions in Å of toluene's ring carbons, methyl carbon and nine spins, for each
  z_om the slider offers. The ring lies in the xy plane; methyl hydrogens use rotor angle 90°, so all three show.
- spread: how far the probe's signal has spread onto each spin over echo time (the engine's
  return_cone spin weights), dataset d1 at the fitted z_om, plus the echo F(t) at the same times.
- poke: the angle each hydrogen turns in the nudge, from its chemical shift (rad).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from engine.fit import predict  # noqa: E402
from engine.geometry import BUILDERS, build_geometry  # noqa: E402
from engine.spec import load_spec  # noqa: E402

FIT_Z = 2.4775


def xy(a):
    return [round(float(a[0]), 3), round(float(a[1]), 3)]


def main():
    out_path = ROOT / "site" / "data.json"
    out = json.loads(out_path.read_text())
    spec = load_spec(ROOT / "specs" / "toluene.yaml")
    mol = spec["molecule"]
    g = mol["geometry"]
    names = [s["name"] for s in mol["spins"]]
    base = {**spec["params"], **spec["fit"]["init"]}

    skel = BUILDERS[g["builder"]](g)
    carbons = {f"C{k}": xy(skel[f"C{k}"]) for k in range(1, 7)}
    carbons["CMe"] = [round(-(g["cc"] + g["c_cme"]), 3), 0.0]
    frames = {}
    for z in out["toluene"]["z"]:
        pos = build_geometry(mol, {**base, "z_om": float(z)})
        p0 = pos[pos.shape[0] // 4] if pos.ndim == 3 else pos   # rotor at 90°: the three methyl H separate in xy
        frames[z] = {n: xy(p0[i]) for i, n in enumerate(names)}

    proto = spec["protocol"]
    d1 = proto["datasets"][0]
    tt = np.linspace(0, 3.0, 61)
    curves, cones = predict(spec, {**base, "z_om": FIT_Z},
                            {**proto, "datasets": [{**d1, "times_ms": tt}]}, return_cone=True)
    w = cones[d1["name"]]
    shifts = proto["chemical_shifts_hz"]
    poke = {n: round(float(proto["poke_rad_per_hz"] * shifts[n]), 3) for n in proto["poke_group"]}

    out["molecule"] = {"spins": names, "probe": proto["probe"], "carbons": carbons, "frames": frames}
    out["spread"] = {"t": [round(float(t), 3) for t in tt], "dataset": d1["name"],
                     "w": [[round(float(v), 3) for v in row] for row in w],
                     "F": [round(float(v), 4) for v in curves[d1["name"]]]}
    out["poke"] = poke
    out_path.write_text(json.dumps(out, separators=(",", ":")))
    print("spins", names)
    print("spread at 0, 0.5, 1, 2, 3 ms:")
    for k in (0, 10, 20, 40, 60):
        print(f"  {tt[k]:.2f}", np.round(w[k], 2), "F", round(float(curves[d1['name']][k]), 3))
    print("poke", poke)
    print("wrote", out_path, out_path.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
