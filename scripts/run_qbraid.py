"""Run the 3-spin hardware toy on a qBraid device, both ways, and fit the distance from it.

    python scripts/run_qbraid.py submit  --device local                   # dry run: exact + shot noise
    python scripts/run_qbraid.py submit  --device <qbraid device id> --yes
    python scripts/run_qbraid.py collect --device <qbraid device id>      # safe to re-run while queued
    python scripts/run_qbraid.py fit     --device <id>                    # fit d_hh, plot plots/qbraid_<id>.png
    python scripts/run_qbraid.py devices                                  # list what your account can use

Before a real device: `qbraid configure` (your API key; it is never read or stored by this repo).

Circuits. For each echo time and each mode, every starting state runs once with the poke and once
without: 8 starts x 4 times x 2 = 64 circuits per mode, 128 in all.
- trotter: the Trotter-step circuit, the method that would scale (about 100 CNOTs at 2 ms)
- block:   the exact echo as one 3-qubit unitary, compiled by Qiskit (6 to 10 CNOTs)
Both are compiled here to plain gates (cx, rz, sx, x) before submission, so every device gets the
same circuits. The no-poke run would return 1 on a perfect device; dividing by it removes noise that
hits both runs alike (slide 6).

Files: data/qbraid_<device>_jobs.json (what was submitted; resumable), data/qbraid_<device>_counts.json
(raw counts), data/toy3_hw_device_<device>_<mode>.csv (dataset,t_ms,signal,raw,nopoke).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from engine.couplings import build_couplings  # noqa: E402
from engine.echo import qiskit_export as qx  # noqa: E402
from engine.geometry import build_geometry  # noqa: E402
from engine.spec import load_spec  # noqa: E402

MODES = ("block", "trotter")
DISPLAY = {"toy3_hw": "3-spin toy", "acetylene_hw": "Acetylene (3 spins)"}   # plot titles
BASIS = ["cx", "rz", "sx", "x"]


def setup(spec_path):
    spec = load_spec(spec_path)
    p, spins = spec["params"], spec["molecule"]["spins"]
    D = build_couplings(build_geometry(spec["molecule"], p), spec["environment"], p, spins)
    return spec, D, spins


def build(spec, D, spins, modes=MODES, times=None):
    """[(key, circuit)] with key = {mode, t_ms, poke, sign, i}; circuits compiled to BASIS."""
    from qiskit import transpile
    pr = spec["protocol"]
    phi = pr["datasets"][0].get("phi", 0.0)
    out = []
    for mode in modes:
        for t in (times or pr["times_ms"]):
            for poke in (True, False):
                for i, (sign, qc) in enumerate(qx.all_starts(D, pr, spins, phi, t * 1e-3, poke=poke, mode=mode)):
                    nat = transpile(qc, basis_gates=BASIS, optimization_level=3, seed_transpiler=0)
                    nat.name = f"{mode}_t{t}_{'poke' if poke else 'nopoke'}_{i}"
                    out.append(({"mode": mode, "t_ms": t, "poke": poke, "sign": sign, "i": i}, nat))
    return out


def paths(device, noise=None, spec_name="toy3_hw", native=False):
    """File names per run. The first molecule, toy3_hw, keeps its original names; any other spec
    is prefixed with its name, so runs of different molecules never share a job file."""
    tag = ("" if spec_name == "toy3_hw" else f"{spec_name}_") + device.replace("/", "_").replace(":", "_") \
        + (f"_{noise}" if noise else "") + ("_native" if native else "")
    return ROOT / "data" / f"qbraid_{tag}_jobs.json", ROOT / "data" / f"qbraid_{tag}_counts.json", tag


def summary(circs, shots):
    for mode in MODES:
        cx = [qc.count_ops().get("cx", 0) for k, qc in circs if k["mode"] == mode and k["poke"]]
        if cx:
            print(f"  {mode:8s}: {sum(k['mode'] == mode for k, _ in circs)} circuits, CNOTs per poked circuit {min(cx)}-{max(cx)}")
    unique = len({program(qc) for _, qc in circs})
    print(f"  total: {len(circs)} circuits, {unique} distinct (identical ones run once) x {shots} shots")


def program(qc) -> str:
    """The circuit as text, for spotting identical circuits (e.g. block mode's no-poke runs, the
    same "do nothing" echo at every time)."""
    from qiskit import qasm3
    return "".join(qasm3.dumps(qc).split())


def native_qasm(qc) -> str:
    """The circuit in IonQ's native gates (gpi, gpi2, zz), which IonQ runs as written."""
    from engine.echo import ionq_native as nat
    body = qc.remove_final_measurements(inplace=False)
    return nat.to_qasm3(nat.to_native(nat.to_native_basis(body)), qc.num_qubits)


def check_native(circs) -> None:
    """Every native translation must give the carbon the same reading as its circuit."""
    from qiskit.quantum_info import Statevector
    from engine.echo import ionq_native as nat
    for k, qc in circs:
        body = qc.remove_final_measurements(inplace=False)
        psi = nat.native_unitary(nat.to_native(nat.to_native_basis(body)), qc.num_qubits)[:, 0]
        p_nat = float(np.sum(np.abs(psi.reshape((2,) * qc.num_qubits)[..., 0]) ** 2))
        p_orig = Statevector(body).probabilities([0])[0]
        if abs(p_nat - p_orig) > 1e-9:
            sys.exit(f"native translation differs for {k}: {p_nat} vs {p_orig}")
    print(f"  native gates: all {len(circs)} translations give the same carbon reading")


def local_counts(qc, shots, rng):
    from qiskit.quantum_info import Statevector
    p0 = Statevector(qc.remove_final_measurements(inplace=False)).probabilities([0])[0]
    n0 = int(rng.binomial(shots, min(max(p0, 0.0), 1.0)))
    return {"0": n0, "1": shots - n0}


# Devices whose bitstrings we checked put qubit 0 (our carbon, classical bit 0) rightmost: on runs
# where every qubit's outcome is known (no poke), each character matched its qubit's start state.
# qir-sv pads the unmeasured qubits with 0; IonQ measures every qubit. Check a new device the same
# way before adding it here.
RIGHTMOST_IS_PROBE = {"qbraid:qbraid:sim:qir-sv", "ionq:ionq:sim:simulator"}


def probe_counts(counts, device="local"):
    """Counts of the carbon's single measured bit, {'0': n0, '1': n1}."""
    if all(len(k) == 1 for k in counts):
        return {k: int(v) for k, v in counts.items()}
    if device not in RIGHTMOST_IS_PROBE:
        raise ValueError(f"{device} returned bitstrings {list(counts)[:4]}: which character is the carbon "
                         "has not been checked for this device (see RIGHTMOST_IS_PROBE)")
    out: dict[str, int] = {}
    for k, v in counts.items():
        out[k[-1]] = out.get(k[-1], 0) + int(v)
    return out


def cmd_submit(a):
    spec, D, spins = setup(a.spec)
    circs = build(spec, D, spins, a.modes, a.times)
    jobs_path, counts_path, tag = paths(a.device, a.noise_model, spec["name"], a.native)
    print(f"{spec['name']} on {a.device}" + (f", noise model {a.noise_model}" if a.noise_model else "")
          + (", IonQ native gates" if a.native else "") + ":")
    summary(circs, a.shots)
    if a.native:
        check_native(circs)
    if a.device == "local":
        rng = np.random.default_rng(a.seed)
        counts = [{"key": k, "counts": local_counts(qc, a.shots, rng)} for k, qc in circs]
        counts_path.write_text(json.dumps(counts, indent=1))
        print(f"wrote {counts_path.relative_to(ROOT)}")
        return
    # One circuit per call, each id saved at once: a quota or network error loses nothing, and
    # re-running submit sends only the circuits that have no job yet.
    sub = json.loads(jobs_path.read_text()) if jobs_path.exists() else \
        {"device": a.device, "noise_model": a.noise_model, "shots": a.shots, "jobs": []}
    if sub["shots"] != a.shots:
        sys.exit(f"{jobs_path.relative_to(ROOT)} was submitted with {sub['shots']} shots; use --shots {sub['shots']}")
    done = {json.dumps(r["key"], sort_keys=True) for r in sub["jobs"]}
    by_program = {r["program"]: r["job"] for r in sub["jobs"] if "program" in r}
    todo, reuse = [], 0
    for k, qc in circs:
        if json.dumps(k, sort_keys=True) in done:
            continue
        prog = native_qasm(qc) if a.native else program(qc)
        if prog in by_program:                      # an identical circuit already has a job
            sub["jobs"].append({"key": k, "job": by_program[prog], "program": prog})
            reuse += 1
        else:
            todo.append((k, qc, prog))
    jobs_path.write_text(json.dumps(sub, indent=1)) if reuse else None
    new = len({prog for _, _, prog in todo})
    print(f"  already submitted: {len(done)}; reused for identical circuits: {reuse}; new jobs to send: {new}")
    if not todo:
        return
    if not a.yes:
        sys.exit("not submitted: this may spend qBraid credits. Re-run with --yes to submit.")
    from qbraid.runtime import QbraidProvider
    device = QbraidProvider().get_device(a.device)
    extra = {"runtime_options": {"noise_model": a.noise_model}} if a.noise_model else {}
    sent = 0
    for k, qc, prog in todo:
        if prog not in by_program:
            try:
                by_program[prog] = device.run(prog if a.native else qc, shots=a.shots, **extra).id
            except Exception as e:                              # e.g. a daily quota: keep what went through
                print(f"stopped after {sent} new jobs: {e}")
                break
            sent += 1
        sub["jobs"].append({"key": k, "job": by_program[prog], "program": prog})
        jobs_path.write_text(json.dumps(sub, indent=1))
    print(f"sent {sent} new jobs; the file now covers {len(sub['jobs'])} circuits; ids in {jobs_path.relative_to(ROOT)}. "
          "Run `collect` to fetch results.")


def cmd_collect(a):
    jobs_path, counts_path, _ = paths(a.device, a.noise_model, load_spec(a.spec)["name"], a.native)
    sub = json.loads(jobs_path.read_text())
    done = {json.dumps(c["key"], sort_keys=True): c for c in json.loads(counts_path.read_text())} if counts_path.exists() else {}
    from qbraid.runtime import QbraidProvider
    provider = QbraidProvider()
    from qbraid.runtime import load_job
    waiting = 0
    for r in sub["jobs"]:
        key = json.dumps(r["key"], sort_keys=True)
        if key in done:
            continue
        job = load_job(r["job"], provider="qbraid")
        if not job.is_terminal_state():
            waiting += 1
            continue
        raw = job.result().data.get_counts()
        done[key] = {"key": r["key"], "counts": probe_counts(raw, sub["device"]), "raw": raw}
    counts_path.write_text(json.dumps(list(done.values()), indent=1))
    print(f"{len(done)} of {len(sub['jobs'])} results saved to {counts_path.relative_to(ROOT)}; {waiting} still queued or running")


def check_bit_order(rows) -> None:
    """Block mode's no-poke circuits have no two-qubit gates, so every qubit should read back its
    start state. The most common bitstring must then be Hb, Ha, carbon from left to right; anything
    else means the carbon is not the rightmost character on this device, and the fit stops."""
    seen = 0
    for r in rows:
        k, raw = r["key"], r.get("raw")
        if k["mode"] != "block" or k["poke"] or not raw or all(len(b) == 1 for b in raw):
            continue
        i = k["i"] % 4
        want = f"{i & 1}{(i >> 1) & 1}{0 if k['sign'] > 0 else 1}"
        got = max(raw, key=raw.get)
        if got != want:
            sys.exit(f"bit order check failed for start {k}: most common {got}, expected {want}")
        seen += 1
    if seen:
        print(f"  bit order: all {seen} no-poke block results read back their start state, carbon rightmost")


def curves(device, noise=None, spec_name="toy3_hw", native=False):
    """{mode: (t, corrected, raw, nopoke)} from saved counts."""
    _, counts_path, _ = paths(device, noise, spec_name, native)
    rows = json.loads(counts_path.read_text())
    check_bit_order(rows)
    out = {}
    for mode in MODES:
        ts = sorted({r["key"]["t_ms"] for r in rows if r["key"]["mode"] == mode})
        raw, nop, complete = [], [], bool(ts)
        for t in ts:
            for poke, acc in ((True, raw), (False, nop)):
                sel = [(r["key"]["sign"], r["counts"]) for r in rows
                       if r["key"]["mode"] == mode and r["key"]["t_ms"] == t and r["key"]["poke"] == poke]
                if len(sel) != 8:
                    print(f"  {mode}: t={t} ms {'poke' if poke else 'no-poke'} has {len(sel)} of 8 results; skipping this mode")
                    complete = False
                    break
                acc.append(qx.score(sel))
            if not complete:
                break
        if complete:
            raw, nop = np.array(raw), np.array(nop)
            out[mode] = (np.array(ts), raw / nop, raw, nop)
    return out


def cmd_fit(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from engine.echo import tardis_exact as ex
    from engine.fit import fit
    spec, D, spins = setup(a.spec)
    _, _, tag = paths(a.device, a.noise_model, spec["name"], a.native)
    cs = curves(a.device, a.noise_model, spec["name"], a.native)
    name = spec["protocol"]["datasets"][0]["name"]
    truth = spec["params"][spec["fit"]["params"][0]]
    tt = np.linspace(0, max(spec["protocol"]["times_ms"]) * 1.1, 120)
    exact = ex.simulate_echo(D, {**spec["protocol"], "times_ms": tt}, spins)[name]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(tt, exact, color="#8a8a85", lw=2, label="exact simulator")
    for mode, col in (("block", "#2b6cb0"), ("trotter", "#c05621")):
        if mode not in cs:
            continue
        t, corr, raw, nop = cs[mode]
        path = ROOT / "data" / (f"toy3_hw_device_{tag}_{mode}.csv" if spec["name"] == "toy3_hw"
                                else f"{spec['name']}_device_{tag.removeprefix(spec['name'] + '_')}_{mode}.csv")
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["dataset", "t_ms", "signal", "raw", "nopoke"])
            w.writerows([name, ti, f"{c:.5f}", f"{r:.5f}", f"{n:.5f}"] for ti, c, r, n in zip(t, corr, raw, nop))
        res = fit(spec, data={name: (t, corr)})
        p = res.param_names[0]
        print(f"{mode:8s}: corrected {np.round(corr, 3)}  raw {np.round(raw, 3)}  no-poke {np.round(nop, 3)}")
        print(f"          {p} = {res.best[p]:.3f} +- {res.stderr[p]:.3f} (hidden value {truth})   -> {path.relative_to(ROOT)}")
        ax.plot(t, raw, "x", color=col, ms=9, mew=2, label=f"{mode}: raw")
        ax.plot(t, corr, "o", color=col, ms=9, mfc="none", mew=2,
                label=f"{mode}: ÷ no-poke → {p} = {res.best[p]:.3f} ± {res.stderr[p]:.3f} Å")
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("echo time (ms)")
    ax.set_ylabel("echo signal at the carbon")
    ax.set_title(f"{DISPLAY.get(spec['name'], spec['name'])} on {a.device}" + (f" ({a.noise_model} noise)" if a.noise_model else "")
                 + f": hidden distance {truth} Å", loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    out = ROOT / "plots" / f"qbraid_{tag}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"wrote {out.relative_to(ROOT)}")


def cmd_devices(a):
    from qbraid.runtime import QbraidProvider
    for d in QbraidProvider().get_devices():
        print(f"  {d.id:40s} {d.status().name if hasattr(d.status(), 'name') else d.status()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["submit", "collect", "fit", "devices"])
    ap.add_argument("--device", default="local")
    ap.add_argument("--spec", default=str(ROOT / "specs" / "toy3_hw.yaml"))
    ap.add_argument("--shots", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--yes", action="store_true", help="confirm submission to a real (possibly paid) device")
    ap.add_argument("--noise-model", help="simulator noise model, e.g. forte-1 on ionq:ionq:sim:simulator")
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES, help="which echo builds to submit")
    ap.add_argument("--times", nargs="+", type=float, help="echo times in ms (default: all in the spec)")
    ap.add_argument("--native", action="store_true", help="send circuits in IonQ native gates (gpi, gpi2, zz)")
    a = ap.parse_args()
    {"submit": cmd_submit, "collect": cmd_collect, "fit": cmd_fit, "devices": cmd_devices}[a.cmd](a)


if __name__ == "__main__":
    main()
