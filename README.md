# damaru-otoc

Reads a molecule's shape from quantum echo data. Given the echo curves an NMR experiment measures on toluene, the engine finds the distance between its ortho and meta hydrogens (z_om) and two numbers describing how the solvent lines the molecule up. It reproduces the toluene analysis of the Google and Berkeley OTOC paper ([arXiv 2510.19550](https://arxiv.org/html/2510.19550v1)) for the qBraid hackathon, Challenge 1.

**Status, Dec 1 2026.** The fit recovers z_om = 2.46 Å from synthetic data. The paper's measured curves are not digitised yet, and about 20 physics values are still assumptions (see below). The echo also runs as a quantum circuit, checked against the exact simulator and translated to Qiskit for a qBraid device; no hardware run has happened yet.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/pytest -q                            # about 2 minutes; the toluene fit is the slow test
.venv/bin/python scripts/run_toluene.py        # fit, then plots/ (synthetic data until real curves exist)
```

Python 3.13 (`.tool-versions`).

## How it works

One spec file per experiment holds every input. Four stages turn a guessed shape into predicted curves, and a fitter adjusts the guess until the predictions match the data:

| Stage | File | What it does |
| --- | --- | --- |
| 1. Geometry | `engine/geometry.py` | Places the 9 spins in 3D; z_om moves only the four ortho and meta hydrogens |
| 2. Couplings | `engine/couplings.py` | How hard each pair of spins pushes on each other, a 9 × 9 table |
| 3. Echo | `engine/echo/` | Runs the echo (forward, poke the methyl hydrogens, reverse, read the carbon) and returns one curve per dataset |
| 4. Fit | `engine/fit.py` | Scans z_om on a coarse grid, then refines all unknowns with least squares |

**Assumptions live in the spec, not the code.** Every value the physics review has not confirmed is listed under `assumptions:` in `specs/toluene.yaml` and printed on every run. Changing one is a one-line edit. The loader rejects unknown keys and any setting the engine does not implement, so a typo or an unbuilt option fails loudly instead of being ignored.

## Echo plug-ins

Set `protocol.echo_type` in the spec:

- **`tardis_exact`** (default): the full 512 × 512 matrix solved exactly with numpy. About 1 second for all five toluene curves.
- **`tardis_circuit`**: the same echo as rotation gates, run on a statevector simulator. Time is cut into ticks (Trotter steps); with the symmetric split, 160 ticks per 4 ms keep every toluene point within 0.001 of the exact plug-in. Set the tick with `trotter_dt_ms`.

`engine/echo/noisy.py` adds hardware noise to the circuit: each gate scrambles the qubits it touched with a chosen probability, and each readout can flip. `engine/echo/qiskit_export.py` turns the circuit into Qiskit circuits, one per starting state, with the readout a device needs.

## Scripts

| Script | What it answers |
| --- | --- |
| `scripts/run_toluene.py` | The fit on toluene, with loss and predicted-vs-data plots |
| `scripts/make_synthetic.py` | Writes test curves from chosen values; refuses to overwrite a file without "synthetic" in its name |
| `scripts/trotter_check.py` | How many ticks the circuit needs, and how many shots per point (about 3 minutes) |
| `scripts/noise_budget.py` | What a noisy device would report for toluene's early echo times (about 11 minutes) |

## Specs

- `specs/toluene.yaml`: the real target.
- `specs/toy3.yaml`: a 3-spin toy (one carbon, two hydrogens) with placeholder physics, for fast tests.
- `specs/toy3_hw.yaml`: the toy with its hydrogens 3.5 Å apart, sized for a real device. Its four echo times need 2 to 8 ticks, at most 128 two-qubit gates per circuit, and the echo falls to about 0.6.

## Findings so far

- On the hardware toy, a perfect device's curve recovers the hidden distance as 3.492 Å (true value 3.5).
- Toluene is not practical on today's hardware. At its first echo time the poke lowers the signal by 3%, and at 0.1% error per two-qubit gate the leftover device error is about a quarter of that dip. Toluene therefore runs on free emulators only; the toy runs on hardware.
- Our simulated echo falls to about 0.65 by 4 ms, where the paper's falls to 0.2 to 0.4, so at least one assumption is off. The team doc ranks the likely causes.

## Data

`data/*_synthetic.csv` are generated test curves. The paper's measured curves will go in `data/toluene_curves.csv`, with columns `dataset,t_ms,signal`; once that file exists, the skipped test checks the fit returns 2.47 ± 0.01 Å.
