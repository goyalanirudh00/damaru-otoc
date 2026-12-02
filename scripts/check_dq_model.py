"""Does our echo stage reproduce the paper's own double-quantum model (Fig. S14, light grey)?

    python scripts/check_dq_model.py [--scale 1 0.5]

Runs our exact echo at the paper's values (z_om = 2.46 A, Table 3 order parameters, every
protocol value in specs/toluene.yaml) and compares it point by point with the light-grey
curves read out of Fig. S14 (data/paper_s14_dq_model.csv). No fitting: the paper's model and
ours should agree if we built the same Hamiltonian. Each --scale multiplies poke_rad_per_hz,
to test the factor of 2 between Eq. S33 (I) and Eq. S34 (sigma = 2I).
Writes plots/dq_model_check.png.
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from engine.fit import predict  # noqa: E402
from engine.spec import load_spec  # noqa: E402


def load_model(path):
    out: dict[str, list] = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            out.setdefault(r["dataset"], []).append((float(r["t_ms"]), float(r["model"])))
    return {k: (np.array([t for t, _ in v]), np.array([m for _, m in v])) for k, v in out.items()}


def ours(spec, paper, scale):
    pr = spec["protocol"]
    angles = {n: a * scale for n, a in pr["poke_angle"].items()}
    proto = {**pr, "poke_angle": angles,
             "datasets": [{**d, "times_ms": paper[d["name"]][0]} for d in pr["datasets"]]}
    return predict(spec, {}, proto)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, nargs="+", default=[1.0, 0.5])
    a = ap.parse_args()
    spec = load_spec(ROOT / "specs" / "toluene.yaml")
    paper = load_model(ROOT / "data" / "paper_s14_dq_model.csv")
    names = [d["name"] for d in spec["protocol"]["datasets"]]
    runs = {s: ours(spec, paper, s) for s in a.scale}

    print("gap = ours - paper's double-quantum model, at the paper's values (no fit)")
    for s, c in runs.items():
        gaps = np.concatenate([c[n] - paper[n][1] for n in names])
        print(f"  poke scale {s:g}: max |gap| {np.abs(gaps).max():.3f}, rms {np.sqrt((gaps ** 2).mean()):.3f}")
        for n in names:
            g = c[n] - paper[n][1]
            print(f"    {n}: max |gap| {np.abs(g).max():.3f}   ours {np.round(c[n], 3)}")

    fig, axes = plt.subplots(1, 5, figsize=(18, 3.8), sharey=True)
    styles = ["-", "--", ":"]
    for ax, n, d in zip(axes, names, spec["protocol"]["datasets"]):
        t, m = paper[n]
        ax.plot(t, m, "o", color="#999", ms=7, label="paper's DQ model")
        for (s, c), ls in zip(runs.items(), styles):
            ax.plot(t, c[n], ls, lw=2, label=f"ours, poke × {s:g}")
        ax.set_title(f"{n}: h = {d['h_khz']} kHz", fontsize=11)
        ax.set_xlabel("echo time (ms)")
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("echo signal")
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle("Our echo vs the paper's double-quantum model (Fig. S14 light grey), no fitting", x=0.01, ha="left")
    fig.tight_layout()
    out = ROOT / "plots" / "dq_model_check.png"
    fig.savefig(out, dpi=130)
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
