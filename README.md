# damaru-otoc

Reads a molecule's shape from quantum echo (OTOC) data, and runs the echo as a quantum circuit on qBraid. Built for the qBraid hackathon, Challenge 1, on the toluene experiment from the Google and Berkeley OTOC paper ([arXiv 2510.19550](https://arxiv.org/html/2510.19550v1)).

| Result | Ours | Reference |
| --- | --- | --- |
| Toluene's ortho–meta hydrogen distance (z_om), fitted to the paper's 45 measured echo points | 2.48 ± 0.02 Å | Paper's fit: 2.47 ± 0.01 Å |
| Acetylene's hydrogen–hydrogen distance, scalable (Trotter) circuit on IonQ's Forte-1 noise model via qBraid | 3.360 ± 0.008 Å | True value: 3.329 Å |
| The same, compact matrix circuit | 3.314 ± 0.011 Å | True value: 3.329 Å |

All quantum runs so far are on simulators; acetylene on a real IonQ device is next.

![The fit on the paper's measured curves: one clear minimum at z_om = 2.48 Å, and the fitted curves through the measured points](plots/slides/slide4_fit.png)

## Run it

Tested on Python 3.13 and 3.15.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

### 1. Tests (about 3 minutes)

```bash
.venv/bin/pytest -q
```

Ends with `66 passed`. They check that:

- **the physics is right**: without the poke, the echo returns to exactly 1; doubling distances cuts couplings to an eighth (`test_toy.py`, `test_toluene.py`)
- **the fit finds known answers**: it recovers a hidden distance from generated curves, and lands within 0.01 Å of the paper's 2.47 on its measured data (`test_toluene.py`, `test_acetylene.py`)
- **the circuit matches the exact simulator**: within 0.001 on toluene, and the Qiskit and IonQ native-gate versions agree with it (`test_circuit.py`, `test_qiskit_export.py`, `test_noisy.py`)
- **bad input fails loudly**: unknown spec keys and unbuilt settings are rejected (`test_spec.py`)

### 2. The toluene fit (about 2 minutes)

```bash
.venv/bin/python scripts/run_toluene.py
```

Fits z_om to the paper's 45 measured echo points (`data/toluene_curves.csv`, from its Fig. S14), simulating all nine spins exactly at each guess.

It prints the assumptions in force, then the fitted distance with its one-standard-deviation error and the loss (the summed squared gap between predicted and measured points):

```
fit: `ftol` termination condition is satisfied. (21 model evaluations)
  z_om  = 2.4775 +- 0.0218
  loss = 1.543e-01
```

The paper's own fit is 2.47 ± 0.01 Å. The script then writes `plots/loss_vs_zom_measured.png` (one sharp minimum means the data pin z_om down) and `plots/predicted_vs_measured.png` (fitted curves over the data).

### 3. The IonQ result from saved counts (about 3 seconds, no account needed)

Refits acetylene's distance from the raw counts IonQ's simulator returned, kept in `data/`:

```bash
.venv/bin/python scripts/run_qbraid.py fit --spec specs/acetylene_hw.yaml --device ionq:ionq:sim:simulator --noise-model forte-1 --native
```

```
block   : corrected [0.96  0.851 0.577 0.26 ]  raw [0.96  0.851 0.577 0.26 ]  no-poke [1. 1. 1. 1.]
          d_hh = 3.314 +- 0.011 (hidden value 3.329)
trotter : corrected [0.873 0.641 0.305]  raw [0.45  0.232 0.077]  no-poke [0.516 0.362 0.252]
          d_hh = 3.360 +- 0.008 (hidden value 3.329)
```

`block` is the matrix circuit, `trotter` the scalable one, and `corrected` is `raw` divided by `no-poke`.

To submit fresh jobs instead, run `qbraid configure` with your own API key, then `scripts/run_qbraid.py submit` and `collect` (usage at the top of the script).

## The problem

In the paper's NMR experiment, toluene sits in a liquid crystal that partly lines the molecules up. Its nine nuclear spins (one carbon-13, eight hydrogens) evolve for a time, the three methyl hydrogens are rotated (the "poke"), and the evolution is run backward. Without the poke, the carbon's signal returns to where it started. With it, the signal falls short by an amount that depends on how strongly the spins couple, which depends on the distances between them.

So the measured echo curves carry the molecule's geometry. The paper read one distance out of them, z_om, between toluene's ortho and meta hydrogens, and this engine does the same.

## How it works

The engine guesses the shape, predicts the curves that shape would produce, and adjusts the guess until the prediction matches the data:

```mermaid
flowchart LR
    spec["specs/toluene.yaml<br/>spins, pulses, assumptions"] --> geo["1. Geometry<br/>guessed z_om → 9 spin positions"]
    geo --> cpl["2. Couplings<br/>pair strengths from distances"]
    cpl --> echo["3. Echo<br/>predicted curves"]
    echo --> fit{"4. Fit<br/>compare"}
    data["Measured curves<br/>paper's Fig. S14"] --> fit
    fit -- "adjust the guess" --> geo
    fit --> result["z_om = 2.48 ± 0.02 Å"]
```

| Stage | File | What it does |
| --- | --- | --- |
| 1. Geometry | `engine/geometry.py` | Places the 9 spins in 3D; changing z_om moves only the four ortho and meta hydrogens |
| 2. Couplings | `engine/couplings.py` | Works out how strongly each pair of spins couples, from their distance and the alignment |
| 3. Echo | `engine/echo/` | Runs forward, poke, backward, and reads the carbon: one curve per dataset (the experiment repeats the echo at five settings of an extra magnetic field) |
| 4. Fit | `engine/fit.py` | Tries 13 values of z_om to find the right region, then refines it with least squares |

Stage 3 comes in two interchangeable forms, chosen with `protocol.echo_type` in the spec. The exact simulator builds the full 512 × 512 matrix for nine spins and solves it with numpy, in about 1 second for all five curves. The circuit form (`engine/echo/tardis_circuit.py`) writes the same echo as rotation gates over small time steps (Trotter steps); with 273 steps it stays within 0.001 of the exact answer at every toluene point. `engine/echo/qiskit_export.py` turns it into Qiskit circuits that qBraid can submit.

## One spec file per molecule

Each experiment is one YAML file (`specs/toluene.yaml`, `specs/acetylene_hw.yaml`): the spins and bond lengths, the pulse settings, the data file, and the fit's starting values and limits. Changing the physics means editing this file, not the code. The loader rejects unknown keys and any setting the engine has not built, so a typo fails loudly. Inputs the source paper does not settle are listed in the file under `assumptions:`, and every run prints them before it fits.

`docs/paper-values.md` traces each toluene value to its source in the paper's supplement.

## On quantum hardware

Toluene's echo needs about 70 thousand two-qubit gates, too many for today's devices, so the hardware test uses acetylene (H–C≡C–H with one carbon-13): a real molecule with 3 spins and a hydrogen–hydrogen distance of 3.329 Å. It ran through qBraid on IonQ's simulator with the noise model of its Forte-1 machine, in IonQ's native gates, at 10,000 shots per circuit.

Two circuits were run. The Trotter circuit (56 to 104 two-qubit gates) is the one that scales to larger molecules. The matrix circuit packs the whole echo into one 3-qubit operation (8 two-qubit gates), but building it needs the classical simulation first. Each echo point is also run without the poke, which on a perfect device returns exactly 1; dividing by that run removes noise that hits both alike.

![Acetylene on IonQ's Forte-1 noise model: Trotter's raw points fall far below the exact curve and dividing by the no-poke run brings them back; the matrix circuit sits just under it](plots/qbraid_acetylene_hw_ionq_ionq_sim_simulator_forte-1_native.png)

At 2 ms the Trotter circuit's raw signal fell to 0.077, against an exact 0.268; dividing by its no-poke run brought it back to 0.305, and the fit lands 0.031 Å from the true distance. [docs/hardware-notes.md](docs/hardware-notes.md) has the full run, the earlier 3-spin toy, the native-gate fix and our local noise check.

## What larger molecules would cost

`scripts/cost_vs_size.py` counts what one echo costs as molecules grow. The Trotter circuit grows with the number of spin pairs: toluene needs about 70 thousand two-qubit gates per echo, and 50 spins about 2.6 million. An exact classical simulation holds 2^N numbers, so its memory doubles with every spin: 8 KB for toluene, 18 PB for 50 spins. Every size here is far past the roughly 100 gates at which IonQ's noise model already loses most of the signal, so molecules this large need error-corrected hardware.

![Two-qubit gates per echo grow with the square of the number of spins; classical memory doubles with every spin](plots/slides/slide7_cost_vs_size.png)

## Limits

- **Four toluene inputs are our assumptions**, listed in `specs/toluene.yaml`:
  - The backward run is treated as an exact reverse of the forward run, as in the paper's simplified model.
  - Standard bond lengths stand in for the paper's coordinates; our couplings still match the paper's within 2%.
  - The paper fitted one carbon–hydrogen J value (559 Hz) partly to correct its own carbon position, so it may sit about 80 Hz off for our geometry.
  - The pulse cycle time is not given, but the fields are, so it cancels.
- **The model misses the late-time data, as the paper's simplified model does.** Our fit misses the measured points by 0.059 on average and the paper's simplified model by 0.062; the paper's fuller simulations, which follow every pulse, get 0.021. Letting the alignment parameters S_xx and S_yy float would absorb some of this misfit, pulling them 15–80% from the paper's measured values and z_om to 2.52 Å, so the fit holds them at the measured values.
- **Acetylene's alignment, poke and J couplings are our choices**, and a device run is a quantum simulation of those spins, not a measurement of a sample.
- **The gate counts past toluene are estimates** that keep toluene's 273 time steps; stronger couplings would need more.
- **No real quantum computer has run any of this yet.**

## Other scripts and files

| Script | What it answers |
| --- | --- |
| `scripts/demo.sh` | A five-minute live demo of the three results, paced by pressing Enter; no internet or qBraid account needed |
| `scripts/extract_paper_s14.py` | Reads the measured points and the paper's model curves from its vector figure |
| `scripts/check_dq_model.py` | Checks our echo against the paper's simplified model, with no fitting (within 0.015 at all 50 points) |
| `scripts/run_qbraid.py` | Runs a 3-spin molecule (`--spec`) on a qBraid device or locally, optionally in IonQ native gates (`--native`), and fits the distance |
| `scripts/local_noise_check.py` | Both echo builds under our own noise model at 0 to 1% gate error (about a minute) |
| `scripts/cost_vs_size.py` | Gates per echo against classical memory, for 9 to 100 spins (about 20 seconds) |
| `scripts/make_slide_plots.py` | Slide figures (about 10 minutes) |
| `scripts/make_synthetic.py` | Writes test curves from chosen values; refuses to overwrite a file without "synthetic" in its name |
| `scripts/trotter_check.py` | How many time steps the circuit needs, and how many shots per point (about 3 minutes) |
| `scripts/noise_budget.py` | What a noisy device would report for toluene's early echo times (about 11 minutes) |

`specs/toy3.yaml` and `specs/toy3_hw.yaml` are invented 3-spin molecules used for fast tests and the first hardware runs. `data/toluene_curves.csv` holds the paper's measured curves, `data/*_synthetic*.csv` are generated ones, `data/qbraid_*`, `data/toy3_hw_device_*` and `data/acetylene_hw_device_*` hold each run's job IDs, raw counts and curves, and `plots/` holds the latest output of each script.
