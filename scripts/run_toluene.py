"""Fit toluene's z_om and order parameters, then draw the slide-4 plots.

    python scripts/run_toluene.py [--data PATH] [--tag NAME]

Defaults to the spec's data.curves: the paper's measured curves.
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from engine.fit import fit, predict, with_times  # noqa: E402
from engine.spec import load_curves, load_spec  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default=str(ROOT / "specs" / "toluene.yaml"))
    ap.add_argument("--data", help="curves CSV; defaults to the spec's data.curves")
    ap.add_argument("--tag", help="suffix for plot file names; default 'synthetic' or 'measured' from the data file name")
    a = ap.parse_args()
    spec = load_spec(a.spec)
    data_path = a.data or spec["data"]["curves"]
    data = load_curves(data_path)
    a.tag = a.tag or ("synthetic" if "synthetic" in Path(data_path).name else "measured")

    print("Assumptions in force:")
    for x in spec["assumptions"]:
        print(f"  [{x['flag']:7}] {x['path']}: {x['note']}")

    res = fit(spec, data=data)
    print(f"\nfit: {res.message} ({len(res.history)} model evaluations)")
    for n in res.param_names:
        print(f"  {n:5} = {res.best[n]:.4f} +- {res.stderr[n]:.4f}")
    print(f"  loss = {res.loss:.3e}")
    J = res.jac / np.linalg.norm(res.jac, axis=0)
    print("  sensitivity correlation |cos| between unknowns (1 = data can't tell them apart):")
    print("  " + np.array2string(np.abs(J.T @ J), precision=3).replace("\n", "\n  "))

    plots = ROOT / "plots"
    plots.mkdir(exist_ok=True)
    order = [d["name"] for d in with_times(spec["protocol"], data)["datasets"]]

    # Loss against guessed z_om, order parameters held at their best-fit values.
    proto = with_times(spec["protocol"], data)
    zs = np.linspace(*spec["fit"]["bounds"]["z_om"], 31)
    losses = []
    for z in zs:
        c = predict(spec, {**res.best, "z_om": z}, proto)
        losses.append(sum(((c[n] - data[n][1]) ** 2).sum() for n in order))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(zs, losses, "-", color="#2b6cb0")
    ax.axvline(res.best["z_om"], color="#c05621", ls="--", lw=1, label=f"fit {res.best['z_om']:.3f} Å")
    ax.axvline(2.46, color="0.5", ls=":", lw=1, label="reference 2.46 Å")
    ax.set_xlabel("guessed z_om (Å)")
    ax.set_ylabel("loss (sum of squared gaps)")
    ax.set_title("Loss against guessed ortho-meta distance")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(plots / f"loss_vs_zom_{a.tag}.png", dpi=150)

    # Predicted (dense) against data points, one colour per dataset.
    tmax = max(data[n][0].max() for n in order)
    dense = {**spec["protocol"], "datasets": [{**d, "times_ms": np.linspace(0, tmax, 60)}
                                              for d in proto["datasets"]]}
    pred = predict(spec, res.best, dense)
    fig, ax = plt.subplots(figsize=(6, 4))
    for k, n in enumerate(order):
        col = plt.cm.viridis(k / max(len(order) - 1, 1))
        phi = next(d["phi"] for d in proto["datasets"] if d["name"] == n)
        ax.plot(dense["datasets"][k]["times_ms"], pred[n], color=col, lw=1.5, label=f"{n} (phi={phi:.2f})")
        ax.plot(*data[n], "o", color=col, ms=5)
    ax.set_xlabel("echo time (ms)")
    ax.set_ylabel("signal at M")
    ax.set_title(f"Predicted vs {a.tag} curves: z_om = {res.best['z_om']:.3f} ± {res.stderr['z_om']:.3f} Å")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(plots / f"predicted_vs_{a.tag}.png", dpi=150)
    print(f"\nwrote plots/loss_vs_zom_{a.tag}.png and plots/predicted_vs_{a.tag}.png")


if __name__ == "__main__":
    main()
