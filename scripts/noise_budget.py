"""What a noisy device would report for the echo, and how many ticks to use on one.

    python scripts/noise_budget.py [--spec specs/toluene.yaml] [--times 0.67 1.33]

For each echo time and two-qubit gate error e2 (single-qubit error e2/10, readout 0.5%:
illustrative device numbers, not a specific machine), sweeps the number of ticks and reports:
  ideal     the exact simulator: the answer we want
  noisy     the echo a device would report (many shots)
  ratio     noisy / noisy no-poke run: divides out noise that hits both runs alike
  error     |ratio - ideal|, compared with the size of the signal, 1 - ideal
Fewer ticks mean fewer gates (less noise) but more tick error; the best count balances them.
Writes plots/noise_budget.png.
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
from engine.echo.noisy import Noise, noisy_echo  # noqa: E402
from engine.geometry import build_geometry  # noqa: E402
from engine.spec import load_spec  # noqa: E402

E2 = [1e-3, 3e-3, 1e-2]
TICKS = [1, 2, 3, 4, 6, 8]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default=str(ROOT / "specs" / "toluene.yaml"))
    ap.add_argument("--times", type=float, nargs="+", default=[0.67, 1.33], help="echo times in ms")
    ap.add_argument("--dataset", default="d5")
    a = ap.parse_args()

    spec = load_spec(a.spec)
    p, spins = spec["params"], spec["molecule"]["spins"]
    D = build_couplings(build_geometry(spec["molecule"], p), spec["environment"], p, spins)
    ds = next(d for d in spec["protocol"]["datasets"] if d["name"] == a.dataset)
    fig, axes = plt.subplots(1, len(a.times), figsize=(5 * len(a.times), 4), squeeze=False)

    for ax, t_ms in zip(axes[0], a.times):
        proto = {**spec["protocol"], "datasets": [ds], "times_ms": [t_ms]}
        F = ex.simulate_echo(D, proto, spins)[ds["name"]][0]
        signal = 1 - F
        print(f"\n{spec['name']} {ds['name']} at {t_ms} ms: ideal F = {F:.4f}, signal (1 - F) = {signal:.4f}")
        print(f"  {'e2':>6} {'ticks':>5} {'2q gates':>8} {'noisy':>7} {'no-poke':>7} {'ratio':>7} {'error':>7} {'error/signal':>12}")
        for e2 in E2:
            noise = Noise(e1=e2 / 10, e2=e2, readout=0.005)
            errs = []
            for n in TICKS:
                pr = {**proto, "trotter_order": 2, "trotter_dt_ms": t_ms / n + 1e-12}
                gates = tc.echo_circuit(D, pr, spins, ds["phi"], t_ms * 1e-3)
                n2 = sum(1 for g in gates if len(g.qubits) == 2)
                f = noisy_echo(D, pr, spins, ds["phi"], t_ms * 1e-3, noise)
                f0 = noisy_echo(D, pr, spins, ds["phi"], t_ms * 1e-3, noise, poke=False)
                err = abs(f / f0 - F)
                errs.append(err)
                print(f"  {e2:6.3f} {n:5d} {n2:8,d} {f:7.4f} {f0:7.4f} {f / f0:7.4f} {err:7.4f} {err / signal:12.2f}")
            best = TICKS[int(np.argmin(errs))]
            print(f"  -> e2 {e2}: best {best} ticks, error {min(errs):.4f} = {min(errs) / signal:.0%} of the signal")
            ax.semilogy(TICKS, errs, "o-", label=f"{e2:.1%} per 2q gate")
        ax.axhline(signal, color="#c05621", ls="--", lw=1, label="size of the signal")
        ax.set_xlabel("ticks")
        ax.set_ylabel("error after dividing by no-poke run")
        ax.set_title(f"{spec['name']} {ds['name']}, echo at {t_ms} ms")
        ax.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    (ROOT / "plots").mkdir(exist_ok=True)
    fig.savefig(ROOT / "plots" / "noise_budget.png", dpi=150)
    print("\nwrote plots/noise_budget.png")


if __name__ == "__main__":
    main()
