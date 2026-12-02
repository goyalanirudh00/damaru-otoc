"""Slide-quality figures for slides 4 to 6, written to plots/slides/ (about 3 minutes).

    python scripts/make_slide_plots.py [--data data/toluene_curves.csv --label "measured"]

Slide 4  slide4_fit.png              loss against guessed z_om, and predicted vs data curves
Slide 5  slide5_light_cone.png       how far the probe's signal has spread, spin by spin, over time
         slide5_memory.png           memory an exact simulation needs as molecules grow
Slide 6  slide6_circuit_accuracy.png circuit vs exact simulator, against the number of ticks
         slide6_hardware_toy.png     what the hardware toy should show on a perfect and a noisy device

Slide 4 defaults to the noisy synthetic curves; pass --data data/toluene_curves.csv --label measured
for the paper's measured curves. The title says which.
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
from engine.couplings import build_couplings  # noqa: E402
from engine.echo import tardis_circuit as tc  # noqa: E402
from engine.echo import tardis_exact as ex  # noqa: E402
from engine.echo.noisy import Noise, noisy_echo  # noqa: E402
from engine.fit import fit, predict, with_times  # noqa: E402
from engine.geometry import build_geometry  # noqa: E402
from engine.spec import load_curves, load_spec  # noqa: E402

OUT = ROOT / "plots" / "slides"
BLUE, ORANGE, GRAY, INK = "#2b6cb0", "#c05621", "#8a8a85", "#1f1f1f"
SIZE = (10, 5.625)                       # 16:9

plt.rcParams.update({
    "font.size": 14, "axes.titlesize": 17, "axes.labelsize": 14, "legend.fontsize": 12,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRAY,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.titlecolor": INK,
    "axes.titleweight": "regular", "axes.titlelocation": "left", "savefig.dpi": 192,
})


def setup(name):
    spec = load_spec(ROOT / "specs" / f"{name}.yaml")
    p, spins = spec["params"], spec["molecule"]["spins"]
    D = build_couplings(build_geometry(spec["molecule"], p), spec["environment"], p, spins)
    return spec, D, spins


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote plots/slides/{name}")


def slide4(data_path: str, label: str):
    spec = load_spec(ROOT / "specs" / "toluene.yaml")
    data = load_curves(data_path)
    res = fit(spec, data=data)
    z, dz = res.best["z_om"], res.stderr["z_om"]
    proto = with_times(spec["protocol"], data)
    order = [d["name"] for d in proto["datasets"]]

    fig, (a, b) = plt.subplots(1, 2, figsize=SIZE, gridspec_kw={"wspace": 0.28})
    zs = np.linspace(*spec["fit"]["bounds"]["z_om"], 41)
    loss = [sum(((predict(spec, {**res.best, "z_om": g}, proto)[n] - data[n][1]) ** 2).sum() for n in order) for g in zs]
    a.plot(zs, loss, color=BLUE, lw=2.5)
    a.axvline(2.46, color=GRAY, ls=":", lw=1.5)
    a.plot([z], [res.loss], "o", color=ORANGE, ms=10, zorder=3)
    a.annotate(f"fit {z:.3f} ± {dz:.3f} Å", (z, res.loss), xytext=(0.55, 0.42), textcoords="axes fraction",
               color=ORANGE, arrowprops={"arrowstyle": "-", "color": ORANGE, "lw": 1.2})
    a.text(2.46, max(loss) * 0.92, " paper: 2.46 Å", color=GRAY, fontsize=12)
    a.set_xlabel("guessed ortho–meta distance z_om (Å)")
    a.set_ylabel("mismatch with the data")
    a.set_title("One clear minimum")

    tmax = max(data[n][0].max() for n in order)
    dense = {**spec["protocol"], "datasets": [{**d, "times_ms": np.linspace(0, tmax, 80)} for d in proto["datasets"]]}
    pred = predict(spec, res.best, dense)
    for k, n in enumerate(order):
        col = plt.cm.viridis(0.1 + 0.75 * k / max(len(order) - 1, 1))
        b.plot(dense["datasets"][k]["times_ms"], pred[n], color=col, lw=2)
        b.plot(*data[n], "o", color=col, ms=6)
    b.set_xlabel("echo time (ms)")
    b.set_ylabel("echo signal at the carbon")
    b.set_title("Predicted curves through the data")
    held = [k for k in ("S_xx", "S_yy") if k not in res.param_names]
    note = "\nS_xx, S_yy held at the paper's measured values" if held else ""
    b.text(0.02, 0.04, "lines: fitted model   dots: data\n5 curves, one per field setting" + note,
           transform=b.transAxes, fontsize=11, color=GRAY)
    fig.suptitle(f"The fit recovers z_om = {z:.2f} ± {dz:.2f} Å from {label} echo curves",
                 x=0.06, y=1.04, ha="left", fontsize=19, color=INK)
    save(fig, "slide4_fit.png")
    print(f"    z_om = {z:.4f} ± {dz:.4f} Å")


def slide5_cone():
    spec, D, spins = setup("toluene")
    ts = np.linspace(0, 4, 81)
    proto = {**spec["protocol"], "datasets": spec["protocol"]["datasets"][:1], "times_ms": ts}
    _, cone = ex.simulate_echo(D, proto, spins, return_cone=True)
    W = cone[proto["datasets"][0]["name"]].T                     # (spins, times)
    labels = {"M": "carbon M (probe)", "H4": "H4 (next to M)", "H3": "H3 meta", "H5": "H5 meta",
              "H2": "H2 ortho", "H6": "H6 ortho", "HM1": "methyl H", "HM2": "methyl H", "HM3": "methyl H"}
    fig, ax = plt.subplots(figsize=SIZE)
    im = ax.imshow(W, aspect="auto", origin="upper", cmap="Blues", vmin=0, vmax=1,
                   extent=[ts[0], ts[-1], len(spins) - 0.5, -0.5], interpolation="nearest")
    ax.set_yticks(range(len(spins)), [labels.get(s["name"], s["name"]) for s in spins])
    ax.set_xlabel("echo time (ms)")
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.04)
    cb.set_label("share of the probe's signal on this spin")
    cb.outline.set_visible(False)
    ax.set_title("The probe's signal spreads across the molecule: the light cone", fontsize=19)
    save(fig, "slide5_light_cone.png")


def slide5_memory():
    n = np.arange(5, 61)
    mem = 2.0**n * 16                                            # bytes: one complex number per state
    fig, ax = plt.subplots(figsize=SIZE)
    ax.semilogy(n, mem, color=BLUE, lw=2.5)
    ax.axhline(16e9, color=GRAY, ls=":", lw=1.5)
    ax.text(5.5, 16e9 * 1.8, "16 GB: a laptop", color=GRAY, fontsize=12)

    def human(b):
        for unit, s in (("PB", 1e15), ("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
            if b >= s:
                return f"{b / s:,.0f} {unit}"
        return f"{b:.0f} B"

    for k, name in ((9, "toluene"), (15, "dimethylbiphenyl"), (30, "30 spins"), (50, "50 spins")):
        b = 2.0**k * 16
        ax.plot([k], [b], "o", color=ORANGE, ms=9, zorder=3)
        ax.annotate(f"{name}\n{human(b)}", (k, b), xytext=(10, -28 if k < 20 else 8),
                    textcoords="offset points", fontsize=12, color=INK)
    ax.set_xlabel("spins in the molecule")
    ax.set_ylabel("memory for an exact simulation (bytes)")
    ax.set_title("Every added spin doubles the memory a classical computer needs", fontsize=19)
    save(fig, "slide5_memory.png")


def slide6_accuracy():
    spec, D, spins = setup("toluene")
    proto = spec["protocol"]
    exact = ex.simulate_echo(D, proto, spins)
    t_max = max(proto["times_ms"])
    dts = [0.1, 0.05, 0.025, 0.0125]
    fig, ax = plt.subplots(figsize=SIZE)
    for order, col, style, name in ((1, ORANGE, "s--", "simple order"), (2, BLUE, "o-", "symmetric order")):
        gaps = []
        for dt in dts:
            c = tc.simulate_echo(D, {**proto, "trotter_order": order, "trotter_dt_ms": dt}, spins)
            gaps.append(max(np.abs(c[k] - exact[k]).max() for k in exact))
        ax.loglog([t_max / d for d in dts], gaps, style, color=col, lw=2.5, ms=8, label=name)
        print(f"    order {order}: " + ", ".join(f"{t_max / d:.0f} ticks {g:.1e}" for d, g in zip(dts, gaps)))
        if order == 2:
            enough = next((round(t_max / d) for d, g in zip(dts, gaps) if g < 1e-3), None)
    ax.axhline(1e-3, color=GRAY, ls=":", lw=1.5)
    ticks = [round(t_max / d) for d in dts]
    ax.text(ticks[0] * 1.05, 1.15e-3, "target: 0.1% of the signal", color=GRAY, fontsize=12)
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel(f"ticks (Trotter steps) for a {t_max:g} ms echo")
    ax.set_ylabel("worst gap to the exact simulator")
    ax.legend(frameon=False, loc="upper right")
    ax.set_title(f"The gate circuit matches the exact simulator: {enough} ticks reach 0.1%"
                 if enough else "The gate circuit converges on the exact simulator", fontsize=19)
    save(fig, "slide6_circuit_accuracy.png")


def slide6_toy():
    spec, D, spins = setup("toy3_hw")
    proto = spec["protocol"]
    d = proto["datasets"][0]
    dense = ex.simulate_echo(D, {**proto, "times_ms": np.linspace(0, 2.2, 120)}, spins)[d["name"]]
    ts = proto["times_ms"]
    circ = tc.simulate_echo(D, proto, spins)[d["name"]]
    noise = Noise(e1=5e-4, e2=5e-3, readout=0.01)
    raw, fixed = [], []
    for t in ts:
        f = noisy_echo(D, proto, spins, d["phi"], t * 1e-3, noise)
        f0 = noisy_echo(D, proto, spins, d["phi"], t * 1e-3, noise, poke=False)
        raw.append(f)
        fixed.append(f / f0)
    fig, ax = plt.subplots(figsize=SIZE)
    ax.plot(np.linspace(0, 2.2, 120), dense, color=GRAY, lw=2, label="exact simulator")
    ax.plot(ts, circ, "o", color=BLUE, ms=11, label="gate circuit, perfect device")
    ax.plot(ts, raw, "x", color=ORANGE, ms=10, mew=2.5, label="noisy device, raw")
    ax.plot(ts, fixed, "D", mfc="none", color=ORANGE, ms=10, mew=2, label="noisy device, ÷ no-poke run")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("echo time (ms)")
    ax.set_ylabel("echo signal at the carbon")
    ax.legend(frameon=False, loc="lower left")
    ax.text(0.99, 0.03, "3-spin hardware toy, ≤128 two-qubit gates per circuit\n"
            "noisy device: simulated, 0.5% error per two-qubit gate",
            transform=ax.transAxes, ha="right", fontsize=11, color=GRAY)
    ax.set_title("On a 3-spin toy, a noisy device should still recover the echo", fontsize=19)
    save(fig, "slide6_hardware_toy.png")
    for t, c, r, f in zip(ts, circ, raw, fixed):
        print(f"    toy {t} ms: circuit {c:.3f}, raw {r:.3f}, corrected {f:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "toluene_synthetic_noisy.csv"))
    ap.add_argument("--label", default="simulated", help="word for the data in slide 4's title")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    slide4(a.data, a.label)
    slide5_cone()
    slide5_memory()
    slide6_toy()
    slide6_accuracy()


if __name__ == "__main__":
    main()
