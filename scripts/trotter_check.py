"""Build steps 3 and 4 of the Trotterised circuit: how small the ticks must be, and how many shots.

    python scripts/trotter_check.py [--spec specs/toluene.yaml] [--tol 0.001] [--noise 0.005]

1. Sweeps the tick length for the simple (order 1) and symmetric (order 2) splits, and reports
   the largest gap between circuit and exact simulator over every point of every dataset.
2. Picks the longest tick that meets --tol, prints its gate counts at the longest echo time.
3. Shots per point so that shot noise alone stays below --noise: each shot scores +1 or -1
   with mean F, so its variance is 1 - F^2 and shots = (1 - F^2) / noise^2.
4. Checks the random-start estimator against the circuit at the latest time.
Writes plots/trotter_gap.png.
"""
import argparse
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from engine.couplings import build_couplings  # noqa: E402
from engine.echo import tardis_circuit as tc  # noqa: E402
from engine.echo import tardis_exact as ex  # noqa: E402
from engine.geometry import build_geometry  # noqa: E402
from engine.spec import load_spec  # noqa: E402

DTS_MS = [0.2, 0.1, 0.05, 0.04, 0.03, 0.025, 0.02]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default=str(ROOT / "specs" / "toluene.yaml"))
    ap.add_argument("--tol", type=float, default=0.001, help="largest allowed gap to the exact simulator")
    ap.add_argument("--noise", type=float, default=0.005,
                    help="target shot noise per point; default = the synthetic data's noise (an assumption)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    spec = load_spec(a.spec)
    p, spins, proto = spec["params"], spec["molecule"]["spins"], spec["protocol"]
    D = build_couplings(build_geometry(spec["molecule"], p), spec["environment"], p, spins)
    exact = ex.simulate_echo(D, proto, spins)
    t_max = max(proto["times_ms"])

    print(f"Tick sweep, {spec['name']}: largest gap to the exact simulator over all points")
    gaps = {1: [], 2: []}
    for order in (1, 2):
        for dt in DTS_MS:
            c = tc.simulate_echo(D, {**proto, "trotter_order": order, "trotter_dt_ms": dt}, spins)
            gaps[order].append(max(np.abs(c[k] - exact[k]).max() for k in exact))
            print(f"  order {order}  tick {dt:5.3f} ms  ({math.ceil(t_max / dt - 1e-9):3d} ticks at {t_max} ms)  gap {gaps[order][-1]:.1e}")

    ok = [dt for dt, g in zip(DTS_MS, gaps[2]) if g <= a.tol]
    if not ok:
        sys.exit(f"no tick in {DTS_MS} meets tol {a.tol}; extend DTS_MS")
    dt = max(ok)
    chosen = {**proto, "trotter_order": 2, "trotter_dt_ms": dt}
    last = proto["datasets"][-1]
    gates = tc.echo_circuit(D, chosen, spins, last.get("phi", 0.0), t_max * 1e-3)
    counts = tc.gate_counts(gates)
    print(f"\nLongest symmetric tick within {a.tol}: {dt} ms ({math.ceil(t_max / dt - 1e-9)} ticks at {t_max} ms)")
    print(f"  gates for one echo at {t_max} ms: {len(gates):,} ({', '.join(f'{k} {v:,}' for k, v in sorted(counts.items()))})")
    print(f"  two-qubit gates: {sum(v for k, v in counts.items() if len(k) == 3):,}")

    print(f"\nShots per point for shot noise <= {a.noise} (assumed data noise):")
    total = 0
    for ds in proto["datasets"]:
        F = exact[ds["name"]]
        shots = np.ceil((1 - F**2) / a.noise**2).astype(int)
        total += shots.sum()
        print(f"  {ds['name']}: " + ", ".join(f"{s:,}" for s in shots))
    print(f"  total for all {sum(len(exact[k]) for k in exact)} points: {total:,}")

    rng = np.random.default_rng(a.seed)
    F_c = tc.simulate_echo(D, {**chosen, "datasets": [last], "times_ms": [t_max]}, spins)[last["name"]][0]
    shots = int(math.ceil((1 - F_c**2) / a.noise**2))
    mean, err = tc.sample_echo(D, chosen, spins, last.get("phi", 0.0), t_max * 1e-3, shots, rng)
    print(f"\nRandom-start check, {last['name']} at {t_max} ms: circuit F = {F_c:.4f}, "
          f"{shots:,} random-start shots give {mean:.4f} +- {err:.4f} ({abs(mean - F_c) / err:.1f} sigma)")

    ticks = [t_max / d for d in DTS_MS]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog(ticks, gaps[1], "s--", color="#c05621", label="simple order")
    ax.loglog(ticks, gaps[2], "o-", color="#2b6cb0", label="symmetric order")
    ax.axhline(a.tol, color="0.5", ls=":", lw=1, label=f"target {a.tol}")
    ax.set_xlabel(f"ticks at {t_max} ms")
    ax.set_ylabel("largest gap to exact simulator")
    ax.set_title(f"Trotter error, {spec['name']}: symmetric meets {a.tol} at {math.ceil(t_max / dt - 1e-9)} ticks")
    ax.legend(frameon=False)
    fig.tight_layout()
    (ROOT / "plots").mkdir(exist_ok=True)
    fig.savefig(ROOT / "plots" / "trotter_gap.png", dpi=150)
    print("\nwrote plots/trotter_gap.png")


if __name__ == "__main__":
    main()
