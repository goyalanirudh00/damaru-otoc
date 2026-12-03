# Hardware notes: the 3-spin runs in detail

The README gives the headline acetylene results. This page keeps the rest: the invented 3-spin toy that came first, why its scalable circuit failed on IonQ's noise model, the native-gate fix, and the local noise check that came before the acetylene run.

## How a run works

`scripts/run_qbraid.py` sends a 3-spin molecule's echo to a qBraid device, collects the results and fits the hidden distance from them. Each point on the echo curve takes 16 circuits: the molecule's 8 starting states, each run once with the poke and once without. A perfect device returns exactly 1 without the poke, so dividing the poked result by that run removes noise that hits both alike. The script builds the echo two ways:

- **Time-step (Trotter) circuit** (`--modes trotter`): the device itself steps the spins through time. This is the version that would scale to larger molecules.
- **Matrix circuit** (`--modes block`, labelled "block" in the plots): the exact echo as one 3-qubit matrix, which compiles to 6 to 10 two-qubit gates. Building that matrix needs the classical simulation first, so this only works for small molecules.

Each free simulator allows 100 jobs a day, reset at 00:00 UTC. The script submits one job at a time and saves each job's ID at once, so a run cut short by the quota resumes where it stopped.

## The invented toy

`specs/toy3_hw.yaml` defines a 3-spin toy (one carbon, two hydrogens 3.5 Å apart) sized for a real device: at most 128 two-qubit gates per circuit, with the echo still falling to about 0.6. Its runs, all on free simulators at 1,000 shots per circuit:

| Device | Matrix | Trotter |
| --- | --- | --- |
| Local, no noise | 3.496 ± 0.003 Å | 3.485 ± 0.005 Å |
| qBraid `qir-sv`, no noise | 3.502 ± 0.017 Å | not run (daily quota) |
| IonQ simulator, Forte-1 noise | 3.520 ± 0.019 Å (3 of the 4 times) | 3.92 ± 0.48 Å |

![Echo curves from IonQ's noise model: the matrix circuit sits on the exact curve, Trotter falls below it](../plots/qbraid_ionq_ionq_sim_simulator_forte-1.png)

The short matrix circuits recovered the distance under realistic noise and the long Trotter circuits did not. Part of the Trotter failure was the noise correction itself: IonQ's compiler cancelled the forward and backward halves of every no-poke run, so those runs returned 1.000 and never saw the gate noise.

## The fix: IonQ native gates

Circuits written in IonQ's native gates (gpi, gpi2, zz) run as built, so `engine/echo/ionq_native.py` translates them, and `--native` checks that every translation gives the carbon the same reading as the original. In a two-job test at 2.0 ms, the no-poke run then fell to 0.27 as it should, and the corrected echo came to 0.89 ± 0.15 against an exact 0.77.

## Acetylene: the inputs we chose

`specs/acetylene_hw.yaml` swaps the toy for a real molecule of the same size: acetylene, H–C≡C–H, with one carbon-13. The other carbon has no nuclear spin, so there are again 3 spins. It uses standard bond lengths and the paper's echo settings, and three inputs are our own choices: how strongly a liquid crystal would align it, the poke (a 90° turn of the far hydrogen), and two J couplings from the literature. A run is a quantum simulation of these spins, not a measurement of a sample; a device passes if it gives back the 3.329 Å put in.

Its echo dips to 0.27 by 2 ms, where the toy's never fell below 0.61, and the Trotter circuit stays within 0.0015 of the exact answer with at most 128 two-qubit gates. A local dry run in native gates at 1,000 shots per circuit gives 3.336 ± 0.007 Å from the matrix circuit and 3.336 ± 0.004 Å from Trotter.

## Local noise check before the IonQ run

`scripts/local_noise_check.py` puts both builds through our own noise model (each gate scrambles its qubits with a chosen probability, and each readout can flip) at 0 to 1% error per two-qubit gate:

| Error per two-qubit gate | Matrix circuit (7 two-qubit gates) | Trotter (32 to 128), divided by its no-poke run |
| --- | --- | --- |
| none | 3.329 Å | 3.330 Å |
| 0.1% | 3.328 Å | 3.334 Å |
| 0.5% | 3.326 Å | 3.349 Å |
| 1% | 3.322 Å | 3.370 Å |

![Acetylene under the local noise model: raw Trotter points fall as noise grows, and dividing by the no-poke run brings them back near the exact curve](../plots/local_noise_acetylene_hw.png)

The matrix circuit barely notices the noise. Trotter's raw signal collapses, but its no-poke run keeps all its gates, so dividing by it recovers most of the signal. The bias that remains grows with the error rate, because noise shrinks the two runs by similar but not equal factors.

## Acetylene on IonQ's Forte-1 noise model, in full

Run on 2 Dec 2026 in native gates at 10,000 shots per circuit. The full batch needs 104 jobs and the free quota allows 100 a day, so Trotter ran at 1.0, 1.5 and 2.0 ms only. Its 0.5 ms point sits near 1 whatever the distance, and a local refit gives the same distance with or without it.

| Build | Corrected echo at 0.5 / 1.0 / 1.5 / 2.0 ms | Fitted distance (true 3.329 Å) |
| --- | --- | --- |
| Exact simulator | 0.988 / 0.876 / 0.595 / 0.268 | 3.329 Å |
| Matrix circuit (8 two-qubit gates on IonQ) | 0.960 / 0.851 / 0.577 / 0.260 | 3.314 ± 0.011 Å |
| Trotter (56 to 104), divided by its no-poke run | not run / 0.873 / 0.641 / 0.305 | 3.360 ± 0.008 Å |

At 2 ms Trotter's raw signal fell to 0.077 and its no-poke run to 0.252, so dividing one by the other brought the point back to 0.305, against an exact 0.268. The fit lands 0.031 Å high, close to the local model's 1% row. The matrix circuit lands 0.015 Å low for another reason: its no-poke circuit has no two-qubit gates and returned exactly 1.000 on this simulator, so dividing by it changed nothing, and the loss from its 8 two-qubit gates, about 3% at every time, stayed in the curve.

## Data files

`data/qbraid_*`, `data/toy3_hw_device_*` and `data/acetylene_hw_device_*` hold each run's job IDs, raw counts and curves.
