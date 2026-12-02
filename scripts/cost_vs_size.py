"""What the echo costs as molecules grow: quantum gates against classical memory (about 20 seconds).

    python scripts/cost_vs_size.py

Writes plots/slides/slide7_cost_vs_size.png and prints the table behind it.

Quantum: two-qubit gates in one echo (forward and backward) of the Trotter circuit. Each
hydrogen-hydrogen pair costs 2 gates and each carbon-hydrogen pair 1, and the symmetric step
doubles both, so one step has 4 x (H-H pairs) + 2 x (C-H pairs) gates. Toluene's count comes from
the circuit builder itself; larger molecules (one carbon, N-1 hydrogens) use the same formula with
toluene's 273 steps, an estimate: stronger couplings would need more steps.

Classical: memory to hold the quantum state, 2^N complex numbers of 16 bytes. That is the least
any exact simulation needs; our exact simulator, which stores the full 2^N x 2^N matrix, needs more.
"""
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
from engine.geometry import build_geometry  # noqa: E402
from engine.spec import load_spec  # noqa: E402

BLUE, ORANGE, GRAY, INK = "#2b6cb0", "#c05621", "#8a8a85", "#1f1f1f"
plt.rcParams.update({
    "font.size": 14, "axes.titlesize": 16, "axes.labelsize": 13,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRAY,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.titlecolor": INK,
    "axes.titlelocation": "left", "savefig.dpi": 192,
})
MOLECULES = [(9, "toluene"), (15, "dimethylbiphenyl"), (30, "30 spins"), (50, "50 spins"), (100, "100 spins")]


def gates_per_step(n: int) -> int:
    hh, ch = (n - 1) * (n - 2) // 2, n - 1
    return 4 * hh + 2 * ch


SUP = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def human_bytes(b: float) -> str:
    if b >= 1e21:                                            # past exabytes: plain powers of ten
        e = int(np.floor(np.log10(b)))
        return f"about {b / 10**e:.0f} × 10{str(e).translate(SUP)} bytes"
    for unit, s in (("EB", 1e18), ("PB", 1e15), ("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if b >= s:
            return f"{b / s:,.0f} {unit}"
    return f"{b:.0f} B"


def human_count(g: float) -> str:
    return f"{g / 1e6:.1f} million" if g >= 1e6 else f"{g / 1e3:.0f} thousand"


def main():
    spec = load_spec(ROOT / "specs" / "toluene.yaml")
    p, spins, pr = spec["params"], spec["molecule"]["spins"], spec["protocol"]
    D = build_couplings(build_geometry(spec["molecule"], p), spec["environment"], p, spins)
    t_s = max(pr["times_ms"]) * 1e-3
    steps = tc.n_ticks(t_s, pr)
    built = tc.gate_counts(tc.echo_circuit(D, pr, spins, pr["datasets"][-1]["phi"], t_s))
    toluene_gates = sum(v for k, v in built.items() if len(k) == 3)
    assert toluene_gates == 2 * steps * gates_per_step(9), "formula disagrees with the circuit builder"

    n = np.arange(3, 101)
    echo = 2 * steps * np.array([gates_per_step(k) for k in n], dtype=float)
    mem = 16.0 * 2.0 ** n
    print(f"{'spins':>5} {'molecule':18} {'gates/step':>10} {'gates/echo':>12} {'state memory':>14}")
    for k, name in MOLECULES:
        print(f"{k:>5} {name:18} {gates_per_step(k):>10,} {2 * steps * gates_per_step(k):>12,} {human_bytes(16.0 * 2.0 ** k):>14}")

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw={"wspace": 0.32})
    a.semilogy(n, echo, color=BLUE, lw=2)
    b.semilogy(n, mem, color=ORANGE, lw=2)
    for k, name in MOLECULES:
        g, m = 2 * steps * gates_per_step(k), 16.0 * 2.0 ** k
        a.plot([k], [g], "o", color=BLUE, ms=8, zorder=3)
        b.plot([k], [m], "o", color=ORANGE, ms=8, zorder=3)
        if name in ("toluene", "50 spins", "100 spins"):
            right = k < 60                                   # the 100-spin labels sit left of their point
            off = (10, -32) if right else (-12, -36)
            ha = "left" if right else "right"
            a.annotate(f"{name}\n{human_count(g)}", (k, g), xytext=off, textcoords="offset points",
                       fontsize=11, color=INK, ha=ha)
            b.annotate(f"{name}\n{human_bytes(m)}", (k, m), xytext=off, textcoords="offset points",
                       fontsize=11, color=INK, ha=ha)
    a.axhline(100, color=GRAY, ls=":", lw=1.5)
    a.text(4, 130, "~100 gates: IonQ's noise model already\nloses most of the signal (our 3-spin run)",
           fontsize=10, color=GRAY, va="bottom")
    b.axhline(16e9, color=GRAY, ls=":", lw=1.5)
    b.text(62, 16e9 * 2.2, "16 GB: a laptop", fontsize=10, color=GRAY)
    a.set_title("Quantum: gates per echo grow like N²")
    b.set_title("Classical: memory doubles with every spin")
    a.set_xlabel("spins in the molecule")
    b.set_xlabel("spins in the molecule")
    a.set_ylabel("two-qubit gates in one echo")
    b.set_ylabel("memory to hold the state (bytes)")
    fig.text(0.01, -0.04, f"Gates: Trotter circuit, {steps} steps each way as for toluene (an estimate for larger "
             "molecules). Memory: 2^N numbers of 16 bytes, the least an exact simulation needs.",
             fontsize=10, color=GRAY)
    out = ROOT / "plots" / "slides" / "slide7_cost_vs_size.png"
    fig.savefig(out, bbox_inches="tight")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
