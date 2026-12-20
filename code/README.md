# Code

This folder contains all the code for the experiments in *Surrogate Accuracy Does Not Guarantee Decision Agreement: Evidence from ODE and PDE Models of Atrioventricular Timing*.

- An overview of the research is in the [main README](../README.md).
- The full description of the design and results is in the [experiment record](../documents/experiment_record.md).

The code has two parts, both used for the paper:
- **Version 05** (`p01`–`p26`): the ODE experiment.
- **Version 06** (`p30`–`p37`): the PDE model, six decision rules, decision margins and certification. Version 06 adds files but changes none of the Version 05 files.

## Requirements

- **Python and packages.** Python 3.12 with NumPy, SciPy and scikit-learn. You also need matplotlib for the figures, and pandas for the decision analysis and the scripts in `analysis/`. The exact versions used for the published results are listed in the main README and in `software_versions.json` in each results folder.
- **Processors.** The full-model simulations run in parallel. Set the number of worker processes with `FOM_WORKERS` at the top of `p25_run_experiment.py` (ODE) and `p35_run_pde_experiment.py` (PDE), and with the `--workers` option of `p36`. The published runs used 6.

```bash
pip install numpy==2.5.0 scipy==1.18.1 scikit-learn==1.9.1 matplotlib pandas
```

## How to run

From inside this folder.

### 1. The ODE experiment (Version 05)

```bash
python p25_run_experiment.py          # SMALL run: 3 repetitions, 300 evaluation patients
python p25_run_experiment.py --full   # FULL run: 10 repetitions, 1,000 evaluation patients
```

- **Run SMALL first.** It checks that everything works. The FULL run then re-uses every virtual patient already simulated, through the shared cache folder `fom_cache_v05/`.
- **Run times.** On 6 cores, the small run took 0.9 hours and the full run a further 2.1 hours.
- **Where results go.** `paper1_v05_small_results/` or `paper1_v05_full_results/` in this folder, each with a plain-language `report.txt`.

The pilot study that fixed the size of the heart-rate variation can be re-run separately (about 12 minutes on 6 cores; writes `pilot_results/`):

```bash
python p18_pilot_rate_variability.py
```

### 2. Decision rules, margins and certification for the ODE (Version 06)

```bash
python p36_ode_reanalysis.py ../results/paper1_v05_full_results --out ../results/ode_decision_analysis
```

- **No simulation and no GP fitting.** It reads the saved Version 05 results (the full-model sequences and every GP prediction) and never changes them.
- **Calibration split.** The 1,000 evaluation patients are split once, at random with a fixed seed (20261130), into 300 calibration patients (used only to compute each GP's error bound) and 700 test patients (used to test certification). The rule and margin analyses use all 1,000 patients.
- **Run time:** a few minutes.

### 3. The PDE experiment (Version 06)

```bash
python p35_run_pde_experiment.py --nodes 81          # SMALL (benchmark) run, with all verification checks
python p35_run_pde_experiment.py --nodes 81 --full   # FULL run
```

- **No earlier results needed.** The PDE experiment uses only the code; it starts its own cache (`fom_cache_v06/`).
- **`--nodes 81` is the setting used in the paper.** Results go to `paper1_v06_pde_small_results_n81/` and `paper1_v06_pde_full_results_n81/`. Without the option, the grid has 41 points (the first plan, whose benchmark failed the mesh check; see the experiment record) and results go to folders without the `_n81` suffix.
- **Always run SMALL first, with the same options as FULL.** It runs the verification checks below, chooses the diffusion coefficient, runs a complete mini-experiment (100 evaluation and 50 calibration patients, 2 repetitions, training sizes 8–32) and prints a forecast of the full run's duration. The FULL run (500 evaluation and 200 calibration patients, 5 repetitions, training sizes 8–64) reuses its patients and **stops if any verification check failed**.
- **Run times on 6 cores (81 points):** 0.43 hours for SMALL and a further 1.0 hour for FULL.

Other options of `p35`:
- `--nodes N` sets the number of grid points (21, 41, 61, 81, …, so that a grid point always sits at the end of the junction). The mesh check then compares grids of (N+1)/2, N and 2N−1 points.
- `--mesh-tolerance MS` changes the mesh-check tolerance (default 0.5 ms).
- `--diffusion D` skips the choice of D and uses the given value.

All options are recorded in `settings.json`, and the PDE cache is keyed by diffusion coefficient and grid size, so runs with different options never mix.

### 4. Sensitivity to the initial and boundary conditions (Version 06 add-on)

```bash
python p38_ic_bc_sensitivity.py --pde ../results/paper1_v06_pde_full_results_n81 --ode ../results/paper1_v05_full_results          # SMALL
python p38_ic_bc_sensitivity.py --pde ../results/paper1_v06_pde_full_results_n81 --ode ../results/paper1_v05_full_results --full   # FULL
```

- **What it does.** It re-solves randomly chosen published patients (FULL: 80 PDE and 100 ODE) with each initial and boundary condition changed by 1% and 5%. For each change it reports the change of the AV intervals and of all decisions, and it recomputes the published GPs' rate of consequential disagreement against the changed full model. Everything else is unchanged, and the published results are only read.
- **Run times on 6 cores:** about 12 minutes for SMALL (which prints a forecast) and about 2 hours for FULL, which reuses the SMALL solves through `ic_bc_sensitivity_cache/`.
- **Where results go.** `paper1_v06_ic_bc_sensitivity_small/` or `..._full/`, with `report.txt`, `sensitivity_summary.csv`, `sensitivity_by_patient.csv`, `decision_changes.csv` and `settings.json`.

**Interruptions are safe** for every script: start the same command again and completed work is reused.

**Published results.** The results reported in the paper are in [`../results`](../results). You do not need to re-run anything to check or re-analyse them.

## The PDE model in brief

- **Atrium:** unchanged, including the heart-rate variation.
- **Ventricular side:** a fiber 0 ≤ s ≤ 1 of the same modified Van der Pol tissue. Diffusion acts on the voltage-like variable, in the first-order (Liénard) form:

  ∂x/∂t = α_V (w − F(x)) + D ∂²x/∂s²,   ∂w/∂t = (−g(x) + χ(s)(x_A − x)) / α_V,   χ(s) = (K/ℓ) on 0 ≤ s ≤ ℓ = 0.1, 0 elsewhere.

- **Why this form.** With one grid point and no diffusion, this is exactly the ODE ventricle. Adding diffusion to the second-order equation instead would give a wave equation, not diffusion.
- **Junction drive.** The atrium drives the first 10% of the fiber with total strength K, as in the ODE, for any number of grid points. (A drive at one grid point would deliver a total drive that vanishes as the grid is refined.)
- **Ends:** both ends of the fiber are insulated (no flux).
- **AV interval:** from the atrial beat to activation at the **far** end. The near-end activation is also recorded, so the conduction time along the fiber can be reported.
- **Discretization:** method of lines, centred differences, 81 grid points (164 equations), the same BDF solver settings as the ODE, and an analytic sparse Jacobian.
- **Diffusion coefficient:** D = 0.3, chosen by the SMALL run from five candidates (0.01–1) using rules written into `p35` before any PDE simulation was run:
  - P1: one-to-one conduction in at least 90% of the pilot patients;
  - P2: a real choice of delay for at least 25% of them;
  - P3: a median conduction time of at least 5 ms;
  - among the values that pass, the one whose median conduction time is closest to 45 ms (close to the typical His–Purkinje conduction time).

## Verification checks of the PDE run

Written, with PASS/FAIL, to `verification_report.txt` before any experiment:

| Check | What it shows | Result (81 points) |
|---|---|---|
| 0a Jacobian | the analytic Jacobian equals a finite-difference Jacobian | relative difference 1.2 × 10⁻⁷ |
| 0b same model | with one grid point, the PDE code reproduces the ODE AV intervals (tolerance 0.01 ms) | 2 × 10⁻⁵ ms |
| 0c choice of D | the pilot table for each candidate D, and the chosen value | D = 0.3 |
| 0d mesh convergence | the AV intervals on the experiment grid are within 0.5 ms of those on a grid twice as fine | 0.14–0.33 ms |
| 0e stiffness index | stiffness of the discretized PDE compared with the ODE | 53,900 vs 15 |
| 0f forecast (SMALL only) | projected time of the FULL run | 1.2 hours |

## Decision rules and certification

- **Six rules** (`p32`): the baseline rule of the paper; pacing limits of 20% and 30%; activation limits of 170 and 180 ms; and *activation priority* (pacing weight 0: the shortest acceptable delay).
- **Decision margin** (`p32`): the largest error, in every beat, that provably cannot change a decision. It is found by bisection, using exact bounds of the pacing burden and activation delay over all sequences within that error (an *interval certificate*).
- **Certification** (`p33`), for one trained surrogate:
  1. On the calibration patients, record the surrogate's largest per-beat error.
  2. With n calibration patients and risk level α, the error bound b_α is the ⌈(n+1)(1−α)⌉-th smallest of these errors (a split-conformal bound).
  3. A new patient's decision is *certified* if it is certified at radius b_α. Certified decisions are accepted; the others are re-computed with the full model.

  **Guarantee:** the probability that a decision is certified *and* wrong is at most α, for any surrogate and any decision rule, provided new patients are drawn like the calibration patients.

## Files

| File | Role |
|---|---|
| `p01_av_model.py` | ODE equations: coupled modified Van der Pol oscillators |
| `p02_av_solver.py` | solver settings |
| `p03_av_events.py` | detection of atrial and ventricular beats |
| `p04_av_intervals.py` | definition of the AV interval |
| `p09_gp_model.py` | Gaussian-process surrogate (inputs log α_V and K; 200 outputs; 5 optimizer restarts) |
| `p14_pacing_policies.py` | the three decisions |
| `p18_pilot_rate_variability.py` | pilot study for the heart-rate variation |
| `p19_rate_variability.py` | heart-rate variation (exact time-warp of the atrial cycle) |
| `p20_fom_heart.py` | simulates one virtual patient; strict one-to-one test; cache |
| `p21_population_sampling.py` | sampling of virtual patients |
| `p22_parallel_fom.py` | parallel full-model simulations |
| `p23_case_analysis.py` | full-model versus surrogate decisions and their consequences |
| `p24_statistics.py` | Wilson, t and bootstrap intervals |
| `p25_run_experiment.py` | **entry point (ODE)**: runs the whole ODE experiment |
| `p26_figures.py` | summary figures written at the end of a run |
| `p30_pde_model.py` | PDE model: right-hand side, junction drive, analytic sparse Jacobian, events |
| `p31_pde_heart.py` | simulates one PDE patient; strict one-to-one test; cache |
| `p32_decision_rules.py` | the six rules, the interval certificate and the decision margin |
| `p33_certification.py` | split-conformal error bound and certification |
| `p34_decision_analysis.py` | rule, margin and certification analysis of one results folder |
| `p35_run_pde_experiment.py` | **entry point (PDE)**: verification checks and the PDE experiment |
| `p36_ode_reanalysis.py` | rule, margin and certification analysis of the saved ODE results |
| `p37_decision_figures.py` | diagnostic figures of the decision analysis |
| `p38_ic_bc_sensitivity.py` | sensitivity of the results to 1% and 5% changes of the initial and boundary conditions (PDE and ODE) |
| `analysis/make_figures.py` | all figures and numbers of the full ODE write-up (supplement) |
| `analysis/make_paper_figures.py` | the ODE figures and numbers of the main paper, including the stability, period and stiffness analysis |
| `analysis/make_v06_figures.py` | the PDE, decision-rule and certification figures, supplement tables and numbers |
| `analysis/make_icbc_tables.py` | the table and numbers of the initial/boundary-condition sensitivity test (`analysis/v06_tables/icbc_summary.tex`, `analysis/icbc_numbers.json`) |

The numbers in the file names show the order in which the modules were developed. Numbers that are missing belong to modules of earlier versions that are not used.

## Settings

**ODE** (top of `p25_run_experiment.py`):

| Setting | Name in the code | Published value |
|---|---|---|
| training sizes, repetitions, evaluation patients | `MODES` | full: 8, 12, 16, 24, 32, 48, 64, 128; 10 repetitions; 1,000 patients |
| parameter ranges | `DAMPING_BOUNDS`, `COUPLING_BOUNDS` | α_V in [3, 30] (log-uniform), K in [0.18, 0.32] |
| random seed | `RANDOM_SEED` | 50500 |
| candidate delays, limits and cost weights | `POLICY` | 120–200 ms in 5 ms steps; pacing ≤ 25%; activation ≤ 175 ms; weight 0.5; reference 200 ms |
| worker processes | `FOM_WORKERS` | 6 |
| cache folder | `FOM_CACHE` | `fom_cache_v05` |

**PDE** (top of `p35_run_pde_experiment.py`):

| Setting | Name in the code | Published value |
|---|---|---|
| training sizes, repetitions, evaluation and calibration patients | `MODES` | full: 8, 12, 16, 24, 32, 48, 64; 5 repetitions; 500 and 200 patients |
| parameter ranges, policy | `DAMPING_BOUNDS`, `COUPLING_BOUNDS`, `POLICY` | as for the ODE |
| random seed | `RANDOM_SEED` | 60600 |
| grid points | `NODES`, or `--nodes` | 81 |
| diffusion candidates and pilot rules | `DIFFUSION_CANDIDATES`, `PILOT_*`, `TARGET_CONDUCTION_MS` | 0.01, 0.03, 0.1, 0.3, 1; 12 pilot patients; 90%, 25%, 5 ms; 45 ms |
| tolerances of the checks | `MESH_TOLERANCE_MS`, `EQUIVALENCE_TOLERANCE_MS` | 0.5 ms; 0.01 ms |
| cache folder | `FOM_CACHE` | `fom_cache_v06` |

**Decision rules and certification:** `RULES` in `p32_decision_rules.py`; `ALPHAS` (0.05, 0.10) in `p33_certification.py`; `CALIBRATION_HEARTS` (300) and `SPLIT_SEED` (20261130) in `p36_ode_reanalysis.py`.

- **Heart-rate variation.** Its amplitude (0.5% RMS), seed and periods are set in `p19_rate_variability.py` and `p20_fom_heart.py`.
- **Solver tolerances.** These are set in `p02_av_solver.py` (shared by the ODE and the PDE).
- **Changing the model.** If you change the model or the heart-rate variation, also change `FOM_CACHE`, so that old simulations are not reused.

## Outputs

Each results folder contains:

| File | Contents |
|---|---|
| `report.txt` | plain-language summary of the main numbers |
| `settings.json`, `software_versions.json` | every setting and software version used |
| `fit_summary.csv` | one row per surrogate: accuracy, disagreement and consequence rates |
| `training_size_summary.csv` | results by training size, with 95% t-intervals |
| `accuracy_conditioned_summary.csv` | results within accuracy bands: 0–1, 1–2, 2–5, 5–10, 10–20 and > 20 ms |
| `cases_XX.csv.gz` | every patient × surrogate comparison in repetition XX, including pacing burden, activation delay and acceptability at all 17 delays for both models |
| `robust_all.csv`, `robust_XX.csv`, `robust_curves_XX.csv` | population decision, regret intervals and probability curves |
| `fom_population_summary.csv` | description of the virtual patients (full model only) |
| `gp_fits_all.csv`, `gp_fits_XX.csv` | fitted hyperparameters, optimizer warnings, and flags for values at a bound |
| `gp_predictions_XX.npz` | all surrogate predictions, for re-analysis without refitting (PDE: also for the calibration patients, with predictive standard deviations) |
| `evaluation_hearts.json`, `training_hearts_XX.json` | full-model AV sequences, parameters, run times and solver statistics for every simulated patient (PDE: also the near-end intervals) |
| `figures/` | summary figures |
| `progress.log`, `stage_timings.csv`, `repetition_XX_complete.json` | audit trail and restart checkpoints |

PDE results folders also contain `verification.json`, `verification_report.txt` and `calibration_hearts.json`, and a `decision_analysis/` folder. `p36` writes the same files for the ODE into `ode_decision_analysis/`:

| File | Contents |
|---|---|
| `heart_margins.csv` | D1 and D2 decision margins of each full-model sequence under each rule |
| `decision_rules_cases.csv.gz` | every patient × GP × rule comparison, with error, outcome and margin |
| `certification.csv` | per GP, rule and α: bound, coverage, certified share, certified-but-wrong count |
| `rules_summary.csv`, `rules_by_accuracy.csv`, `rules_by_margin.csv`, `certification_summary.csv` | summaries |
| `decision_analysis_report.txt`, `figures/` | plain-language summary and diagnostic figures |

## Reproducing the paper's figures and numbers

From inside this folder:

```bash
python analysis/make_figures.py        ../results/paper1_v05_full_results  ../results/pilot_results  .
python analysis/make_paper_figures.py  ../results/paper1_v05_full_results
python analysis/make_v06_figures.py    --code . \
       --ode         ../results/paper1_v05_full_results \
       --ode-rules   ../results/ode_decision_analysis \
       --pde         ../results/paper1_v06_pde_full_results_n81 \
       --pde-small41 ../results/paper1_v06_pde_small_results \
       --pde-small81 ../results/paper1_v06_pde_small_results_n81
```

For the sensitivity test of the initial and boundary conditions:

```bash
python analysis/make_icbc_tables.py --sensitivity ../results/paper1_v06_ic_bc_sensitivity_full \
       --cache ../results/ic_bc_sensitivity_cache --ode ../results/paper1_v05_full_results \
       --pde ../results/paper1_v06_pde_full_results_n81
```

These scripts read the saved results and run no new experiment.
- **Where the outputs go.** Figures are written to `figures/`. All quoted numbers are written to `analysis/numbers.json`, `analysis/paper_numbers.json` and `analysis/v06_numbers.json`; the supplement's PDE, rule and certification tables to `analysis/v06_tables/`.
- **Small illustrative simulations.** `make_figures.py` runs a few for its explanatory figures, and `make_paper_figures.py` for the analysis of a single oscillator (seconds to a minute). `make_v06_figures.py` runs none.

## Checks of the code and the analysis

**ODE (Version 05):**
- **Heart-rate variation.** `p19` reproduces the pilot study's rate pattern exactly.
- **Full model.** `p20` reproduces a pilot patient (α_V = 10, K = 0.2733) to within 2 × 10⁻⁹ ms.
- **Surrogate.** The GP, fitted to 8 of the pilot's full-model sequences, gave held-out errors of 0.7–16 ms with no warnings.
- **Whole pipeline.** The complete program was run end to end with a fast stand-in for the full model. This covered GP fitting, decisions, statistics, report, figures and restart after interruption.
- **Solver.** The period of the uncoupled ventricle computed with the production solver agrees with a high-accuracy Radau reference to a relative difference of at most 3.6 × 10⁻⁸, for α_V from 1 to 500.

**Version 06:**
- **PDE model.** The Jacobian and one-point checks above, and a check that the junction drive delivers the total drive K for 1, 21, 41 and 81 grid points.
- **Certification code.** A self-test of `p32` found no violation in 384 certified decisions, and the conformal bound of `p33` gave the expected coverage on test data.
- **Whole pipeline.** `p35` was run end to end, SMALL and FULL, with a fast stand-in for the PDE solver.
- **Margins (checked after the runs).** For the baseline rule, the computed decision margin equals the closed-form margin of the paper (distance of the longest beat to the nearest candidate delay, or of the mean to the activation limit) to within 10⁻⁴ ms for every ODE and PDE patient to which it applies.

## License

MIT License; see [`../LICENSE`](../LICENSE).
