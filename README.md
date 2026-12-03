# damaru-otoc

Reads the shape of a toluene molecule from quantum echo data. It reproduces the toluene analysis in the Google and Berkeley OTOC paper ([arXiv 2510.19550](https://arxiv.org/html/2510.19550v1)) for the qBraid hackathon, Challenge 1.

**Status, 2 Dec 2026.** From the paper's measured echo curves, the fit finds z_om = 2.48 ± 0.02 Å; the paper's own fit found 2.47 ± 0.01 Å. The paper settled most of our physics inputs, and 4 assumptions remain. The echo also runs as a quantum circuit on qBraid's cloud simulators, in 3-spin versions: an invented toy has run, including on IonQ's simulator with the noise of its Forte-1 machine, and acetylene, a real 3-spin molecule, has run there too and came back within 0.031 Å of its true hydrogen–hydrogen distance. No real quantum computer has run either yet.

## The problem

In the paper's NMR experiment, toluene sits in a liquid crystal (EBBA) that partly lines the molecules up. Its nine nuclear spins (one carbon-13, eight hydrogens) evolve for a time, the three methyl hydrogens are rotated (the "poke"), and the evolution is run backward. Without the poke, the carbon's signal returns to where it started. With it, the signal falls short, and by how much depends on how strongly the spins couple to each other, which depends on the distances between them.

So the measured echo curves carry the molecule's geometry. The paper read one distance out of them: z_om, between toluene's ortho and meta hydrogens. This engine does the same. Two more numbers, the order parameters S_xx and S_yy, say how strongly the liquid crystal aligns the molecule; the fit holds them at the values the paper measured in a separate experiment.

## How it works

The engine works backward from the curves. It guesses the shape, predicts the curves that shape would produce, and adjusts the guess until the prediction matches the data. Three stages make the prediction and a fourth does the fitting:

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
| 4. Fit | `engine/fit.py` | Tries 13 values of z_om to find the right region, then refines it with least squares (and S_xx, S_yy too if the spec lists them) |

## The spec sheet and its assumptions

All four stages read their inputs from one file per experiment, `specs/toluene.yaml`: the spins and bond lengths, the pulse settings of the echo, the data file, and the fit's starting values and limits. It is the team's physics spec sheet written as data, so answering a physics question means editing this file, not the code. The loader rejects unknown keys and any setting the engine has not built, so a typo fails loudly instead of being silently ignored.

The paper's supplement gives almost every value the model needs, and `docs/paper-values.md` traces each one to its source. Four inputs remain our assumptions, listed under `assumptions:` and marked **Missing** (the paper does not give it) or **Check** (a reading not yet confirmed):

- The backward run is treated as an exact reverse of the forward run, as in the paper's simplified model; the paper's fuller models fit the late-time data better.
- Standard bond lengths stand in for the paper's coordinates; our couplings still match the paper's within 2%.
- The paper fitted one carbon–hydrogen J value (559 Hz) partly to correct its own carbon position, so it may sit about 80 Hz off for our geometry.
- The pulse cycle time is not given, but the fields are, so it cancels out.

Every run prints this list before it fits, so a result never appears without the assumptions behind it.

## Run it

Needs Python 3.13 (`.tool-versions`).

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/pytest -q                            # about 3 minutes; the two fits are the slow tests
.venv/bin/python scripts/run_toluene.py        # the same fit again, then two plots
```

The tests end with `66 passed`. One of them fits the paper's measured curves and checks the result is 2.47 ± 0.01 Å.

`run_toluene.py` first prints the 4 assumptions in force. It then prints the fitted z_om with its one-standard-deviation error and the loss (the summed squared gap between predicted and measured points):

```
fit: `ftol` termination condition is satisfied. (21 model evaluations)
  z_om  = 2.4775 +- 0.0218
  loss = 1.543e-01
```

If the spec also fits S_xx and S_yy, it adds a table of how alike the unknowns' effects on the curves are, where 1 means the data cannot tell two of them apart. Last, it writes two plots to `plots/`:

- `loss_vs_zom_measured.png`: the loss against a guessed z_om. One sharp minimum means the curves pin z_om down.
- `predicted_vs_measured.png`: the fitted curves drawn over the data points, one colour per dataset.

The fit takes about 2 minutes because it runs the full nine-spin simulation about 70 times. If other heavy Python jobs are running on the same machine, it can take several times longer.

## From simulator to quantum hardware

The fit uses an exact simulator: it builds the full 512 × 512 matrix for nine spins and solves it with numpy, about 1 second for all five toluene curves. To run the same echo on a quantum computer, `tardis_circuit` rewrites it as rotation gates on a statevector simulator, cutting time into small steps (Trotter steps). With 273 steps for the longest echo (3.4 ms), every toluene point stays within 0.001 of the exact answer. Choose between them with `protocol.echo_type` in the spec.

Two more pieces get the circuit ready for a device. `engine/echo/noisy.py` adds hardware errors (each gate scrambles its qubits with a chosen probability, and each readout can flip), and `engine/echo/qiskit_export.py` turns the circuit into Qiskit circuits that qBraid can submit.

Toluene is too big for today's hardware, so `specs/toy3_hw.yaml` defines a 3-spin toy (one carbon, two hydrogens 3.5 Å apart) sized for a real device: at most 128 two-qubit gates per circuit, with the echo still falling to about 0.6.

### The toy on qBraid

`scripts/run_qbraid.py` sends the toy's echo to a qBraid device, collects the results and fits the hidden distance from them. Each point on the echo curve takes 16 circuits: the toy's 8 starting states, each run once with the poke and once without. A perfect device returns exactly 1 without the poke, so dividing the poked result by that run removes noise that hits both alike. The script builds the echo two ways:

- **Time-step (Trotter) circuit** (`--modes trotter`): the device itself steps the spins through time; this is the version that would scale to larger molecules (32 to 104 two-qubit gates here).
- **Matrix circuit** (`--modes block`, labelled "block" in the plots): the exact echo as one 3-qubit matrix, which compiles to 6 to 10 two-qubit gates. Building that matrix needs the classical simulation first, so this only works for small molecules.

The toy's runs, all on free simulators at 1,000 shots per circuit:

| Device | Matrix | Trotter |
| --- | --- | --- |
| Local, no noise | 3.496 ± 0.003 Å | 3.485 ± 0.005 Å |
| qBraid `qir-sv`, no noise | 3.502 ± 0.017 Å | waiting on the daily quota |
| IonQ simulator, Forte-1 noise | 3.520 ± 0.019 Å (3 of the 4 times) | 3.92 ± 0.48 Å |

![Echo curves from IonQ's noise model: the matrix circuit sits on the exact curve, Trotter falls below it](plots/qbraid_ionq_ionq_sim_simulator_forte-1.png)

The short matrix circuits recover the distance under realistic noise and the long Trotter circuits do not. Part of the Trotter failure is the noise correction itself: IonQ's compiler cancelled the forward and backward halves of every no-poke run, so those runs returned 1.000 and never saw the gate noise. Circuits written in IonQ's native gates run as built (`engine/echo/ionq_native.py`). In a two-job test at 2.0 ms, the no-poke run then fell to 0.27 as it should, and the corrected echo came to 0.89 ± 0.15 against an exact 0.77.

Each free simulator allows 100 jobs a day, reset at 00:00 UTC. The script submits one job at a time and saves each job's ID at once, so a run cut short by the quota resumes where it stopped.

### Acetylene: a real 3-spin molecule

The toy's triangle is invented, so `specs/acetylene_hw.yaml` swaps in a real molecule of the same size: acetylene, H–C≡C–H, with one carbon-13. The other carbon has no nuclear spin, so there are again 3 spins: the carbon-13 we read and two hydrogens 3.33 Å apart. It uses standard bond lengths and the paper's echo settings, so three inputs are our own choices: how strongly a liquid crystal would align it, the poke (a 90° turn of the far hydrogen), and two J couplings taken from the literature. As with the toy, a run is a quantum simulation of these spins, not a measurement of a sample; a device passes if it gives back the 3.329 Å put in.

Its echo dips to 0.27 by 2 ms, where the toy's never fell below 0.61, and the Trotter circuit stays within 0.0015 of the exact answer with at most 128 two-qubit gates. A local dry run in IonQ's native gates, at 1,000 shots per circuit, gives 3.336 ± 0.007 Å from the matrix circuit and 3.336 ± 0.004 Å from Trotter.

Before any device run, `scripts/local_noise_check.py` puts both builds through our own noise model at error rates from 0 to 1% per two-qubit gate:

| Error per two-qubit gate | Matrix circuit (7 two-qubit gates) | Trotter (32 to 128), divided by its no-poke run |
| --- | --- | --- |
| none | 3.329 Å | 3.330 Å |
| 0.1% | 3.328 Å | 3.334 Å |
| 0.5% | 3.326 Å | 3.349 Å |
| 1% | 3.322 Å | 3.370 Å |

![Acetylene under the local noise model: raw Trotter points fall as noise grows, and dividing by the no-poke run brings them back near the exact curve](plots/local_noise_acetylene_hw.png)

The matrix circuit barely notices the noise. Trotter's raw signal collapses, but here the no-poke run keeps all its gates, so dividing by it recovers most of the signal. The bias that remains grows with the error rate, because noise shrinks the two runs by similar but not equal factors.

On 2 Dec the batch ran on IonQ's simulator with the Forte-1 noise model, in native gates at 10,000 shots per circuit. The full batch needs 104 jobs and the free quota allows 100 a day, so Trotter ran at 1.0, 1.5 and 2.0 ms only. Its 0.5 ms point sits near 1 whatever the distance, and a local refit gives the same distance with or without it.

| Build | Corrected echo at 0.5 / 1.0 / 1.5 / 2.0 ms | Fitted distance (true 3.329 Å) |
| --- | --- | --- |
| Exact simulator | 0.988 / 0.876 / 0.595 / 0.268 | 3.329 Å |
| Matrix circuit (8 two-qubit gates on IonQ) | 0.960 / 0.851 / 0.577 / 0.260 | 3.314 ± 0.011 Å |
| Trotter (56 to 104), divided by its no-poke run | not run / 0.873 / 0.641 / 0.305 | 3.360 ± 0.008 Å |

![Acetylene on IonQ's Forte-1 noise model: Trotter's raw points fall far below the exact curve and dividing by the no-poke run brings them back; the matrix circuit sits just under it](plots/qbraid_acetylene_hw_ionq_ionq_sim_simulator_forte-1_native.png)

At 2 ms Trotter's raw signal fell to 0.077 and its no-poke run to 0.252, so dividing one by the other brought the point back to 0.305, against an exact 0.268. The fit lands 0.031 Å high, close to the local model's 1% row. The matrix circuit lands 0.015 Å low for another reason: its no-poke circuit has no two-qubit gates and returned exactly 1.000 on this simulator, so dividing by it changed nothing, and the loss from its 8 two-qubit gates, about 3% at every time, stayed in the curve.

### What larger molecules would cost

`scripts/cost_vs_size.py` counts what one echo costs as molecules grow. On a quantum computer the Trotter circuit grows with the number of spin pairs: toluene needs about 70 thousand two-qubit gates per echo, and 50 spins about 2.6 million. An exact classical simulation must hold 2^N numbers, so its memory doubles with every spin: 8 KB for toluene, 18 PB for 50 spins. The gate counts past toluene are estimates that keep toluene's 273 time steps; stronger couplings would need more. Every size is far past the roughly 100 gates at which IonQ's noise model already loses most of the signal, so molecules like these need error-corrected hardware.

![Two-qubit gates per echo grow with the square of the number of spins; classical memory doubles with every spin](plots/slides/slide7_cost_vs_size.png)

## What we found

![The fit on the paper's measured curves: one clear minimum at z_om = 2.48 Å, and the fitted curves through the measured points](plots/slides/slide4_fit.png)


- **The fit agrees with the paper on its measured data.** From the paper's 45 measured points, the fit finds z_om = 2.48 ± 0.02 Å, against the paper's 2.47 ± 0.01 Å. Without any fitting, our echo also reproduces the paper's simplified model curves within 0.015 at all 50 points, and fitting those curves returns 2.455 Å.
- **The model misses the late-time data, and so does the paper's.** Our fit misses the measured points by 0.059 on average; the paper's simplified model misses by 0.062. The paper's fuller simulations, which follow every pulse and the spread in pulse strength across the sample, cut that to 0.021, about twice the measurement noise. Letting S_xx and S_yy float would absorb some of this misfit, pulling them 15–80% from their measured values and z_om to 2.52 Å, so the fit holds them fixed.
- **Toluene is not practical on today's hardware.** At the first echo time the poke lowers the signal by about 2%, and an estimate made before today's physics update put the leftover device error at about a quarter of the dip, at 0.1% error per two-qubit gate. So toluene runs on emulators, and the toy is what goes to hardware.
- **For the toy, sent in standard gates that IonQ's compiler then simplified, the short circuit recovered the distance and the scalable one did not.** The matrix circuit gives 3.520 ± 0.019 Å for the hidden 3.5 Å; the Trotter circuit, with up to 104 two-qubit gates, gives 3.92 ± 0.48 Å.
- **Our local noise model says the correction works once nothing cancels it.** For acetylene, the matrix circuit stays within 0.007 Å of the true 3.329 Å up to 1% error per two-qubit gate, and Trotter divided by its no-poke run within 0.041 Å.
- **On IonQ's noise model, both builds give back acetylene's distance.** The matrix circuit finds 3.314 ± 0.011 Å and Trotter, divided by its no-poke run, 3.360 ± 0.008 Å, against the true 3.329 Å. Trotter's raw signal at 2 ms was less than a third of the exact value, and the correction recovered it to within 0.04.

Next: acetylene on a real IonQ device, if the credits allow.

## Other scripts and files

| Script | What it answers |
| --- | --- |
| `scripts/extract_paper_s14.py` | Reads the measured points and the paper's model curves exactly from its vector figure |
| `scripts/check_dq_model.py` | Checks our echo against the paper's simplified model, with no fitting |
| `scripts/run_qbraid.py` | Runs a 3-spin molecule (`--spec`) on a qBraid device or locally, optionally in IonQ native gates (`--native`), collects the results and fits the distance |
| `scripts/local_noise_check.py` | Both echo builds under our own noise model at 0 to 1% gate error, before any device run (about a minute) |
| `scripts/cost_vs_size.py` | Gates per echo against classical memory, for 9 to 100 spins (about 20 seconds) |
| `scripts/make_slide_plots.py` | Slide figures (about 10 minutes) |
| `scripts/make_synthetic.py` | Writes test curves from chosen values; refuses to overwrite a file without "synthetic" in its name |
| `scripts/trotter_check.py` | How many time steps the circuit needs, and how many shots per point (about 3 minutes) |
| `scripts/noise_budget.py` | What a noisy device would report for toluene's early echo times (about 11 minutes) |

`specs/toy3.yaml` is a second 3-spin toy with placeholder physics, used for fast tests, and `specs/acetylene_hw.yaml` is the acetylene molecule. `data/toluene_curves.csv` holds the paper's measured curves, `data/*_synthetic*.csv` are generated ones, `data/qbraid_*`, `data/toy3_hw_device_*` and `data/acetylene_hw_device_*` hold each run's job IDs, raw counts and curves, and `plots/` holds the latest output of each script.
