"""Both echo builds under our own noise model, at several error rates, before spending device runs.

    python scripts/local_noise_check.py [--spec specs/acetylene_hw.yaml]

engine/echo/noisy.py adds a depolarising error after every gate and a readout flip, and evaluates
the echo exactly (no shot noise). Trotter mode is the time-step circuit as built, nothing cancelled,
like IonQ native gates. Block mode is the exact echo matrix compiled to rx, ry, rz and rzz, so it
pays only for its few two-qubit gates; its no-poke control has no gates and sees readout error only.
For each error rate: the corrected curve (poke / no-poke) and the distance fitted from it.
Writes plots/local_noise_<spec>.png.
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
from engine.echo import noisy  # noqa: E402
from engine.echo import tardis_exact as ex  # noqa: E402
from engine.echo.qiskit_export import echo_block  # noqa: E402
from engine.echo.tardis_circuit import _PAULI, Gate, _op, echo_circuit  # noqa: E402
from engine.fit import fit  # noqa: E402
from engine.geometry import build_geometry  # noqa: E402
from engine.spec import load_spec  # noqa: E402

RATES = [0.0, 0.001, 0.005, 0.01]           # average error per two-qubit gate
BLUE, ORANGE, GRAY = "#2b6cb0", "#c05621", "#8a8a85"


def block_gates(D, pr, spins, t_s, poke=True) -> list[Gate]:
    """The exact echo matrix compiled to rx, ry, rz, rzz, as our Gate list (qubit k = spin k)."""
    from qiskit import QuantumCircuit, transpile
    proto = pr if poke else {**pr, "poke_angle": 0.0}
    N = len(spins)
    qc = QuantumCircuit(N)
    qc.append(echo_block(D, proto, spins, 0.0, t_s), list(range(N - 1, -1, -1)))
    out = transpile(qc, basis_gates=["rx", "ry", "rz", "rzz"], optimization_level=3, seed_transpiler=0)
    return [Gate(i.operation.name, tuple(out.find_bit(q).index for q in i.qubits), float(i.operation.params[0]))
            for i in out.data]


def echo_value(gates, spins, pr, noise) -> float:
    """noisy.noisy_echo's formula for a given gate list."""
    N = len(spins)
    names = [s["name"] for s in spins]
    S = _op(_PAULI[pr.get("probe_op", "x")] * 2, names.index(pr["probe"]), N)
    out = noisy.run(gates, S / 2**N, N, noise)
    return float((1 - 2 * noise.readout) * np.trace(S @ out).real)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default=str(ROOT / "specs" / "acetylene_hw.yaml"))
    a = ap.parse_args()
    spec = load_spec(a.spec)
    p, spins, pr = spec["params"], spec["molecule"]["spins"], spec["protocol"]
    D = build_couplings(build_geometry(spec["molecule"], p), spec["environment"], p, spins)
    t = np.asarray(pr["times_ms"], dtype=float)
    name = pr["datasets"][0]["name"]
    exact = ex.simulate_echo(D, pr, spins)[name]
    truth = p[spec["fit"]["params"][0]]

    gate_sets = {"block": ([block_gates(D, pr, spins, tt * 1e-3) for tt in t],
                           [block_gates(D, pr, spins, tt * 1e-3, poke=False) for tt in t]),
                 "trotter": ([echo_circuit(D, pr, spins, 0.0, tt * 1e-3) for tt in t],
                             [echo_circuit(D, {**pr, "poke_angle": 0.0}, spins, 0.0, tt * 1e-3) for tt in t])}
    for mode, (gp, gn) in gate_sets.items():
        n2 = [sum(len(g.qubits) == 2 for g in gs) for gs in gp]
        clean = [echo_value(gs, spins, pr, noisy.Noise()) for gs in gp]
        assert np.allclose(clean, exact, atol=2e-3 if mode == "trotter" else 1e-6), (mode, clean, exact)
        print(f"{mode:8s}: two-qubit gates at {list(t)} ms: {n2}; noise-free echo matches the exact one")

    print(f"\n{'error/2q gate':>13} {'mode':8} {'poked':>28} {'control':>28} {'corrected':>28} {'fitted':>8}")
    fig, axes = plt.subplots(1, len(RATES), figsize=(16, 4.2), sharey=True)
    for ax, e2 in zip(axes, RATES):
        noise = noisy.Noise(e1=e2 / 10, e2=e2, readout=0.01 if e2 else 0.0)
        tt = np.linspace(0, t.max() * 1.1, 100)
        ax.plot(tt, ex.simulate_echo(D, {**pr, "times_ms": tt}, spins)[name], color=GRAY, lw=2)
        for mode, col in (("block", BLUE), ("trotter", ORANGE)):
            gp, gn = gate_sets[mode]
            raw = np.array([echo_value(gs, spins, pr, noise) for gs in gp])
            ref = np.array([echo_value(gs, spins, pr, noise) for gs in gn])
            corr = raw / ref
            d = fit(spec, data={name: (t, corr)}).best[spec["fit"]["params"][0]]
            print(f"{e2:>13.3f} {mode:8} {str(np.round(raw, 3)):>28} {str(np.round(ref, 3)):>28} "
                  f"{str(np.round(corr, 3)):>28} {d:>8.3f}")
            ax.plot(t, raw, "x", color=col, ms=8, mew=2)
            ax.plot(t, corr, "o", color=col, ms=8, mfc="none", mew=2, label=f"{mode}: {d:.3f} Å")
        ax.set_title(f"{e2 * 100:g}% error per two-qubit gate" if e2 else "no noise", fontsize=12, loc="left")
        ax.set_xlabel("echo time (ms)")
        ax.set_ylim(0, 1.05)
        ax.legend(frameon=False, fontsize=9, loc="lower left", title=f"fitted (true {truth} Å)", title_fontsize=9)
    axes[0].set_ylabel("echo signal at the carbon")
    fig.suptitle(f"{spec['name']} under our local noise model: × raw, ○ divided by the no-poke control; "
                 "grey = exact", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    out = ROOT / "plots" / f"local_noise_{spec['name']}.png"
    fig.savefig(out, dpi=140)
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
