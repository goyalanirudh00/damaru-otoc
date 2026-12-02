# What the paper gives for each spec assumption

Checked Dec 2 2026 against arXiv 2510.19550v1 (HTML version, main text and supplement). Most of the ~20 values `specs/toluene.yaml` lists under `assumptions:` are stated in the supplement, and our geometry and coupling stages already reproduce the paper's couplings to within 2%. The spec has **not** been updated yet; that is the next step (see the end).

## Key results

- **Measured data:** all 50 points of Fig. S14 (5 field settings × 10 times, 0 to 3.4 ms) are in `data/paper_s14_digitised.csv`, read exactly from the vector figure by `scripts/extract_paper_s14.py`. The zero-field curve matches main-text Fig. 2(c).
- **Couplings validated:** with z_om = 2.46 Å and the paper's solvent alignment (our S_xx = 0.1758, S_yy = −0.0176), all 14 distinct couplings from our engine match the paper's Table 3 within 2% (for example carbon–para hydrogen −4,216 Hz against −4,139 Hz; the z_om pair −1,418 Hz against −1,412 Hz). Stages 1 and 2, including the units and prefactor, are right. The decay gap comes from the echo stage.

## Assumption by assumption

| Spec path | Our value | The paper | Source | Status |
| --- | --- | --- | --- | --- |
| `molecule.geometry` (bond lengths) | Standard 1.39 / 1.08 / 1.51 / 1.09 Å | Exact coordinates for all 9 spins | Table 2 (proton positions from its ref. 34) | Available; ours already gives couplings within 2% |
| `molecule.geometry.n_rotor` | 12 sampled methyl angles | Methyl rotates freely; couplings averaged over uniform rotation | Sec. III.2, Eqs. S10–S11 | Matches |
| `molecule.rules.0` (meaning of z_om) | Meta–ortho H–H distance, only those 4 H move | Same pair: Table 2 gives 2.463 Å; reference 2.46 ± 0.01 Å | Table 2, Fig. 2(d) | Matches |
| `environment.order_matrix` | Diagonal, two free values | Diagonal by symmetry; two independent values | Sec. III.2 | Matches |
| `environment.prefactor_scale` | 1.0 | Our couplings match Table 3 within 2% | Table 3 | Resolved: keep 1.0 |
| `params.S_xx`, `params.S_yy` | 0.15, −0.03 | S_zz = 0.1758 ± 0.0003, S_yy = −0.0176 ± 0.0005, from MQC spectra | Table 3 | Available. Their z axis is the long axis (our x), their x is normal to the ring (our z): so our S_xx = 0.1758, our S_yy = −0.0176 |
| `protocol.probe_op` | x | M = S_x, carbon read along x | Eq. S13 | Matches |
| `protocol.normalisation` | Trace, F(0) = 1 | Peak amplitudes normalised by the OTOC at t = 0 | Methods, "Processing" | Matches |
| `protocol.kappa`, `protocol.hh_sign` | 0.5, +1 | TARDIS-2 gives H/2π = Σ D_ij (I_y I_y − I_x I_x): the same size as our κ = 0.5, opposite sign | Eq. S30 | Size matches; set hh_sign −1 (the sign has not changed results in tests) |
| `protocol.w_hc` | 1.0 | Heteronuclear term scaled by 2/9: (2/9) Σ (D_Ci + J_Ci/2) I_z S_z | Eq. S30 | **Wrong by 4.5×: should be 2/9** with κ = 0.5 |
| (missing in our model) | none | J-coupling enters as D_Ci + J_Ci/2. J_C1 = 559 Hz (fitted, absorbs a coordinate error); the others are under 8 Hz | Eq. S30, Table 3 | **Add**: +279.5 Hz on the carbon–para H coupling |
| `protocol.field_spins` | All hydrogens | h I_z on all protons | Eq. S30 | Matches |
| `protocol.t_c_ms` | 0.5 ms | Not given as a number; data points are every 0.378 ms. Pulse width t_p = 10.5 µs | Fig. S14, Sec. III.4 | Not needed once fields are given in kHz |
| `protocol.datasets` (fields) | Guessed phases φ | h_H = 0, 0.099, 0.198, 0.397, 0.661 kHz, with h = 3φ/(2π t_c) **in Hz** | Fig. S14, Eq. S30 | Available. Our engine treats that formula as rad/s, so φ-based specs understate the field by 2π. The new `h_khz` dataset key (in `engine/spec.py`) converts correctly |
| `protocol.times_ms` | 6 points to 4 ms | 10 points, every 0.378 ms, 0 to 3.40 ms | Fig. S14 | Available |
| `protocol.poke_axis` | x | n = (0, 2, 1)/√5 | Eq. S33 | **Wrong**: needs a general axis (the engine allows only x, y or z) |
| `protocol.poke_angle` | π/2 on the 3 methyl H | Per spin, set by its chemical shift: V_H = exp(−i η·2l·12 t_p Σ ω_i (n·σ_i)), η = 2√5/(3π), l = 2, t_p = 10.5 µs. With Table 3 shifts this gives about −0.77 rad for methyl H (from −2,348 Hz), and small rotations of ring H: para 0.06, meta −0.22, ortho −0.33 rad | Eqs. S33–S34, Table 3 | **Wrong**: computable; derived here, so check the factor of 2 from σ = 2I |
| `protocol.c13_pulses` | Identity | The two carbon π pulses refocus the heteronuclear coupling during the second BLEW12 block | Sec. III.6 | Matches in effect |
| `protocol.reversal` | Exact (H← = −H→) | Exact only at zeroth order. The paper's best fit simulates the full TARDIS-2 pulse sequence and averages over RF inhomogeneity (Gaussian σ = 0.064, filtered by the 10-cycle pre-selection, applied twice) | Secs. III.4, III.5, III.11, Figs. S12, S14–S15 | Available but heavy. Our zeroth-order model is the paper's "double-quantum approximation", the light-grey line in Fig. S14, which misses the data somewhat at late times |
| `data.curves` | Synthetic | `data/paper_s14_digitised.csv` | Fig. S14 | Available. Not yet copied to `data/toluene_curves.csv`: that switches on the real-data test, which will fail until the spec is updated |

Experiment facts for context: 11.75 T magnet (500 MHz ¹H), 295 K, 4.2 wt% [4-¹³C]-toluene in EBBA, each dataset the average of 10 measurements; error bars in Fig. S14 are 2σ (the CSV's `sigma` column is 1σ). The paper fits with a covariance-weighted error and reports z_om = 2.47 ± 0.01 Å from all 5 datasets.

## Next steps

1. Update `specs/toluene.yaml`: Table 3 solvent values as the starting point, `w_hc: 0.2222`, `hh_sign: -1`, measured times, datasets with `h_khz`, and remove resolved entries from `assumptions:`.
2. Engine: a general poke axis (vector), per-spin poke angles from chemical shifts, and a per-pair J term on the heteronuclear coupling. Add these keys to the spec loader's allowed lists.
3. Validate: extract the light-grey double-quantum curves from Fig. S14 and check our echo stage reproduces them with the paper's values, before any fitting.
4. Copy the digitised data (without the t = 0 rows) to `data/toluene_curves.csv` and fit z_om, S_xx and S_yy. Expect some misfit at late times, as the paper's own double-quantum model shows.
