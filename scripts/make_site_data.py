"""Data for the mobile explainer page (site/index.html), written to site/data.json (about 6 minutes).

    python scripts/make_site_data.py

- toluene: the paper's measured points, and predicted curves for z_om from 2.30 to 2.60 Å in
  0.02 Å steps plus the fitted 2.4775 (S_xx, S_yy held at the spec's Table 3 values, as in the fit), with the loss at each.
- pulls: |coupling| in Hz (the engine works in rad/s) between the carbon-13 probe and each hydrogen, at z_om = 2.48.
- acetylene: the exact curve at the true 3.329 Å and the IonQ Forte-1 noise-model points (saved counts).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from engine.couplings import build_couplings  # noqa: E402
from engine.echo import tardis_exact as ex  # noqa: E402
from engine.fit import predict, with_times  # noqa: E402
from engine.geometry import build_geometry  # noqa: E402
from engine.spec import load_curves, load_spec  # noqa: E402

FIT_Z = 2.4775


def r(a, n=4):
    return [round(float(x), n) for x in a]


def toluene():
    spec = load_spec(ROOT / "specs" / "toluene.yaml")
    data = load_curves(spec["data"]["curves"])
    proto = with_times(spec["protocol"], data)
    order = [d["name"] for d in proto["datasets"]]
    base = {**spec["params"], **spec["fit"]["init"]}
    tmax = max(data[n][0].max() for n in order)
    tt = np.linspace(0, tmax, 61)

    zs = np.round(np.arange(2.30, 2.6001, 0.02), 2).tolist() + [FIT_Z]
    zs.sort()
    # One simulation per shape: each dataset's dense times followed by its measured times.
    both = {**spec["protocol"], "datasets": [{**d, "times_ms": np.concatenate([tt, data[d["name"]][0]])}
                                             for d in proto["datasets"]]}
    curves, losses = {}, {}
    for z in zs:
        c = predict(spec, {**base, "z_om": z}, both)
        curves[f"{z:.4f}"] = {n: r(c[n][:len(tt)], 4) for n in order}
        losses[f"{z:.4f}"] = round(float(sum(((c[n][len(tt):] - data[n][1]) ** 2).sum() for n in order)), 5)
        print(f"z_om {z:.4f}  loss {losses[f'{z:.4f}']:.4f}", flush=True)

    measured = {n: {"t": r(data[n][0], 3), "y": r(data[n][1], 4)} for n in order}

    # Probe-to-hydrogen pulls at the fitted shape.
    p = {**base, "z_om": FIT_Z}
    spins = spec["molecule"]["spins"]
    pos = build_geometry(spec["molecule"], p)
    D = build_couplings(pos, spec["environment"], p, spins)
    pos0 = pos[0] if pos.ndim == 3 else pos
    names = [s["name"] for s in spins]
    probe = names.index(spec["protocol"]["probe"])
    pulls = []
    for j, nm in enumerate(names):
        if j == probe:
            continue
        d = float(np.linalg.norm(pos0[j] - pos0[probe]))
        pulls.append({"name": nm, "dist": round(d, 3), "hz": round(abs(float(D[probe, j])) / (2 * np.pi), 1)})
    pulls.sort(key=lambda x: x["dist"])
    return {"t": r(tt, 3), "datasets": order, "z": [f"{z:.4f}" for z in zs], "curves": curves,
            "loss": losses, "measured": measured, "fit_z": FIT_Z}, pulls


def acetylene():
    spec = load_spec(ROOT / "specs" / "acetylene_hw.yaml")
    p = spec["params"]
    spins = spec["molecule"]["spins"]
    pos = build_geometry(spec["molecule"], p)
    D = build_couplings(pos, spec["environment"], p, spins)
    tt = np.linspace(0, 2.0, 81)
    name = spec["protocol"]["datasets"][0]["name"]
    exact = ex.simulate_echo(D, {**spec["protocol"], "datasets": [{**spec["protocol"]["datasets"][0],
                                                                   "times_ms": tt}]}, spins)[name]
    out = {"t": r(tt, 3), "exact": r(exact, 4)}
    for kind in ("trotter", "block"):
        rows = np.genfromtxt(ROOT / "data" / f"acetylene_hw_device_ionq_ionq_sim_simulator_forte-1_native_{kind}.csv",
                             delimiter=",", names=True, dtype=None, encoding=None)
        out[kind] = {"t": r(rows["t_ms"], 3), "corrected": r(rows["signal"], 4), "raw": r(rows["raw"], 4)}
    return out


def main():
    tol, pulls = toluene()
    out = {"toluene": tol, "pulls": pulls, "acetylene": acetylene()}
    site = ROOT / "site"
    site.mkdir(exist_ok=True)
    (site / "data.json").write_text(json.dumps(out, separators=(",", ":")))
    print("pulls:", pulls)
    print("wrote", site / "data.json", (site / "data.json").stat().st_size, "bytes")


if __name__ == "__main__":
    main()
