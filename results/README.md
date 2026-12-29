# Results

This folder contains the complete output of the experiments (ODE and PDE), exactly as written by the code in `/code`. Nothing has been edited by hand. The design, the meaning of every result and the plain-language explanations are in [`../documents/experiment_record.md`](../documents/experiment_record.md).

| Folder | Produced by | What it is |
|---|---|---|
| `pilot_results/` | `p18_pilot_rate_variability.py` (run on 20–21 November 2026, before Version 5) | Pilot study that fixed the size of the heart-rate variation (24 virtual patients × 4 amplitudes; no surrogate). Experiment record, Section 7.3. |
| `paper1_v05_small_results/` | `p25_run_experiment.py` | ODE, Version 5 small run: 3 repetitions, 300 evaluation patients. A preliminary check; not used for the paper's numbers. Experiment record, Section 7.4. |
| `paper1_v05_full_results/` | `p25_run_experiment.py --full` | ODE, Version 5 full run: 10 repetitions, 80 GP surrogates, 1,000 evaluation patients, 80,000 comparisons. **All ODE results in the paper come from this folder.** Experiment record, Sections 7.5 and 8–10. |
| `ode_decision_analysis/` | `p36_ode_reanalysis.py` (Version 6) | ODE: six decision rules, decision margins and certification, computed from the saved Version 5 full results without new simulations (300 calibration / 700 test patients). Experiment record, Sections 11–12. |
| `paper1_v06_pde_small_results/` | `p35_run_pde_experiment.py` (41 grid points) | PDE benchmark run on the first-planned 41-point grid: 100 evaluation and 50 calibration patients, 2 repetitions. It **failed the pre-set mesh check** and is kept as the record of that check and for the 41-versus-81-point comparison. Experiment record, Section 7.7. |
| `paper1_v06_pde_small_results_n81/` | `p35_run_pde_experiment.py --nodes 81` | PDE benchmark run on 81 grid points; all verification checks passed. Experiment record, Section 7.7. |
| `paper1_v06_pde_full_results_n81/` | `p35_run_pde_experiment.py --nodes 81 --full` | PDE full run: 5 repetitions, 35 GP surrogates, 500 evaluation and 200 calibration patients, 17,500 comparisons. **All PDE results in the paper come from this folder.** Experiment record, Sections 7.8 and 13. |
| `paper1_v06_ic_bc_sensitivity_small/` | `p38_ic_bc_sensitivity.py` | Check run of the sensitivity test (8 PDE and 8 ODE patients). Experiment record, Section 7.9. |
| `paper1_v06_ic_bc_sensitivity_full/` | `p38_ic_bc_sensitivity.py --full` | Sensitivity of the results to 1% and 5% changes of the initial and boundary conditions (80 PDE and 100 ODE patients, 1,923 solves). Paper, Appendix B.3. Experiment record, Section 7.9. |
| `ic_bc_sensitivity_cache/` | `p38_ic_bc_sensitivity.py` | One JSON file per patient and change, with the full perturbed AV sequence; needed by `analysis/make_icbc_tables.py`. |

## Files in each run folder

| File | Contents |
|---|---|
| `report.txt` | plain-language summary of the main numbers |
| `settings.json`, `software_versions.json` | every setting and software version used |
| `fit_summary.csv` | one row per GP surrogate: accuracy, disagreement and consequence rates |
| `training_size_summary.csv` | results by training size, with 95% t-intervals |
| `accuracy_conditioned_summary.csv` | results within accuracy bands of per-patient error |
| `cases_XX.csv.gz` | every patient × surrogate comparison in repetition XX, including pacing burden, activation delay and acceptability at all 17 delays for both models |
| `robust_all.csv`, `robust_XX.csv`, `robust_curves_XX.csv` | population decision, regret and probability curves |
| `fom_population_summary.csv` | description of the virtual patients (full model only) |
| `gp_fits_all.csv`, `gp_fits_XX.csv` | fitted GP hyperparameters and optimizer warnings |
| `gp_predictions_XX.npz` | every GP prediction (NumPy archive; one array per training size) |
| `evaluation_hearts.json`, `training_hearts_XX.json` | full-model AV sequences, parameters, run times and solver statistics for every simulated patient |
| `figures/` | summary figures written at the end of the run |
| `progress.log`, `stage_timings.csv`, `repetition_XX_complete.json` | audit trail of the run (the last are restart checkpoints) |

The PDE run folders also contain:

| File | Contents |
|---|---|
| `verification.json`, `verification_report.txt` | every verification check with PASS/FAIL: Jacobian, one-point PDE versus ODE, the pilot for the diffusion coefficient, mesh convergence, stiffness index (and, for the small runs, the forecast of the full run) |
| `calibration_hearts.json` | full-model sequences of the calibration patients |
| `decision_analysis/` | the rule, margin and certification analysis (same files as `ode_decision_analysis/`, below) |

In the PDE folders, `evaluation_hearts.json` also holds the near-end AV intervals (the conduction time is the far-end minus the near-end interval), and `gp_predictions_XX.npz` also holds the predictions for the calibration patients and the GP's predictive standard deviations.

## Files of the sensitivity test (`paper1_v06_ic_bc_sensitivity_*`)

| File | Contents |
|---|---|
| `report.txt` | plain-language summary: per change, the largest AV changes, decision changes and the surrogates' rates against the changed model |
| `sensitivity_summary.csv` | the same, one row per model and change |
| `sensitivity_by_patient.csv` | per patient and change: one-to-one status, largest and mean AV change, D2 change under each rule |
| `decision_changes.csv` | every changed preferred delay, with the decision margin of the published output |
| `settings.json` | selected patients (seed 70700), the gradient scale G of each PDE patient, the changes, and the reproduction checks |
| `progress.log` | audit trail |

## Files of the decision analysis (`ode_decision_analysis/` and `decision_analysis/`)

| File | Contents |
|---|---|
| `heart_margins.csv` | D1 and D2 decision margins (ms) of each full-model sequence under each of the six rules |
| `decision_rules_cases.csv.gz` | every patient × GP × rule comparison: error, outcome category, and the margin of the full-model output |
| `rules_summary.csv` | consequential and other disagreement rates by rule and training size |
| `rules_by_accuracy.csv`, `rules_by_margin.csv` | rates by rule within accuracy bands and within decision-margin bands |
| `certification.csv` | per GP, rule and α: the error bound, its coverage, the certified share, and certified-but-wrong counts |
| `certification_summary.csv` | the same, summarized by rule, α and training size |
| `calibration_split.json` | (ODE only) which patients were used for calibration |
| `decision_analysis_report.txt`, `figures/`, `progress.log` | plain-language summary, diagnostic figures, audit trail |

## Reading the files

- `.csv.gz` files open directly with `pandas.read_csv`. Spreadsheet programs need them unzipped first.
- `.npz` files open with `numpy.load`.
- `.json` files open with Python's `json` module or any text editor.

## Not included

The simulation caches `fom_cache_v05/` and `fom_cache_v06/`, which the code creates while it runs, are not included. They hold the same full-model sequences that are saved in `evaluation_hearts.json`, `calibration_hearts.json` and `training_hearts_XX.json`, and the code rebuilds them automatically when an experiment is re-run.

## License

The files in this folder are released under [CC BY 4.0](../LICENSE-DATA.md).
