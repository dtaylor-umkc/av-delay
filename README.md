# Approximation Error and Decision Fidelity in Surrogate Models of Differential Equations

[![DOI](https://zenodo.org/badge/github/1503887820.svg)](https://doi.org/10.5281/zenodo.25537289)

**Author:** Demetrius Taylor, Department of Mathematics & Statistics, University of Missouri - Kansas City  
**Status:** manuscript in preparation (target: *Electronic Research Archive*, special issue on numerical methods for PDEs).
The code and results in this repository are final for the first paper (Versions 05 and 06 of the experiment); the manuscript is not yet public.  
**Contact:** dstfhc@umsystem.edu -or- dtaylor.umkc@gmail.com

---

## Contents

1. [The research in brief](#1-the-research-in-brief)
2. [Main findings](#2-main-findings)
3. [Why it matters](#3-why-it-matters)
4. [What the code does](#4-what-the-code-does)
5. [Repository layout](#5-repository-layout)
6. [Requirements](#6-requirements)
7. [How to run the experiments](#7-how-to-run-the-experiments)
8. [What the experiment produces](#8-what-the-experiment-produces)
9. [Reproducing the paper's figures and numbers](#9-reproducing-the-papers-figures-and-numbers)
10. [Changing the experiment](#10-changing-the-experiment)
11. [The experiment record](#11-the-experiment-record)
12. [Use of AI tools](#12-use-of-ai-tools)
13. [How to cite](#13-how-to-cite)
14. [License](#14-license)

---

## 1. The research in brief

**The problem.** Detailed computer models built from differential equations are slow to run. When a study needs thousands of model runs (to account for uncertainty, to calibrate a model, or to simulate a virtual population), the detailed model is usually replaced by a fast statistical approximation called a **surrogate**. Gaussian processes (GPs) are the most common choice.

Surrogates are judged by their **accuracy**: how close their predictions are to the detailed model's output. In practice, though, model outputs are often used to make **decisions**: pick a setting, assign a risk category, pass or fail a design. Decisions usually come from comparing an output with a threshold or choosing the best of a few options. A tiny error can tip such a comparison when the true value sits right at the boundary.

**The questions.**
- *If a surrogate reproduces a model's output very accurately, does it also lead to the same decisions?*
- *Does the answer change for a stiff, spatially extended PDE model, where surrogates are most needed?*
- *Can we tell, without running the detailed model, which surrogate decisions to trust?*

**The test bed.** We answer this in a setting where the detailed model, called the *full-order model* (FOM), can be run for every case, so every surrogate decision can be checked:

- **The ODE model.** Two coupled, modified Van der Pol oscillators (Grudziński–Żebrowski type) represent the upper chambers (atria) and lower chambers (ventricles) of the heart. Each *virtual patient* is defined by two parameters: the ventricular damping α_V and the coupling strength K.
- **The PDE model.** The point ventricle is replaced by a one-dimensional fiber of the same tissue with true diffusion (a reaction–diffusion equation), so the activation has to travel along the fiber. It is solved by the method of lines on 81 grid points. With one grid point and no diffusion it is exactly the ODE model.
- **The output.** For each virtual patient, the model produces a sequence of 200 **atrioventricular (AV) intervals**: the time from each atrial beat to the following ventricular beat. A small, fixed variation in heart rate (the same for every patient) makes the AV interval vary slightly from beat to beat, as in real hearts.
- **The decisions.** Three pacemaker-style decisions are computed from the 200 intervals:
  - **D1 – acceptable delays.** Which of 17 candidate pacemaker delays (120–200 ms) keep pacing at or below 25% of beats *and* the average activation time at or below 175 ms?
  - **D2 – preferred delay.** The acceptable delay with the best balance of the two goals.
  - **D3 – robust delay.** The single delay acceptable for the largest share of a population of virtual patients (1,000 for the ODE, 500 for the PDE), estimated by Monte Carlo simulation. This is the uncertainty-quantification step that surrogates are usually used to speed up.
- **The surrogates.**
  - **ODE:** GPs were trained on 8 to 128 virtual patients, in 10 independent repetitions (80 GPs). Each predicted the same 1,000 held-out patients: **80,000 comparisons**.
  - **PDE:** GPs were trained on 8 to 64 patients, in 5 repetitions (35 GPs), each predicting 500 held-out patients: **17,500 comparisons**.
- **Decision rules and certification.** Besides the main rule, five variants were analysed. Every decision's **decision margin** (how far the output can move before the decision changes) was computed, and a **certification procedure** was tested: a decision is trusted only if its margin exceeds an error bound computed from held-out *calibration* patients.

> **Note.** This is a synthetic computational study in numerical analysis. The model is not fitted to patients and the decision thresholds were chosen for the study. Nothing here is a clinical recommendation. The cardiac setting supplies a concrete decision problem whose structure is shared by many real applications.

## 2. Main findings

| | ODE | PDE (81 points) |
|---|---|---|
| Stiffness index (one test patient) | 15 | 53,900 |
| CPU time per full-model run (median) | 21.8 s | 23.4 s |
| Mean GP error (MAE) with 16 / 32 / 64 training patients | 0.92 / 0.34 / 0.050 ms | 0.90 / 0.32 / 0.066 ms |
| Harmful changes of the preferred delay, predictions with MAE < 1 ms | **1.18%** (95% CI 0.91–1.51) | **1.03%** (0.58–1.52) |
| ... when the patient is more than 1 ms from a decision boundary | 7 of 43,596 | 0 of 10,482 |
| Decisions certified at α = 0.05 (64 training patients) | 83% | 85% |
| Certified but wrong (any training size, α = 0.05) | at most 10 of 7,000 | at most 3 of 2,500 |

1. **Accuracy does not guarantee the same decisions.** Even GP predictions with error below 1 ms (under 1% of a typical AV interval) changed the preferred delay *consequentially* in about **1%** of cases, for both models.
2. **The damage from accurate surrogates is small and predictable.** Every harmful choice of an accurate surrogate was essentially one 5 ms step too short, typically adding one or two paced beats out of 200. Inaccurate surrogates could be badly wrong.
3. **The cause is a decision boundary, not a bad model.** Every decision has a *decision margin*: the distance from the output to the nearest output that would give a different decision. A surrogate can only change a decision when its error is larger than the margin. Under all six decision rules and in both models, accurate predictions were (almost) never harmful once the margin exceeded 1 ms.
4. **Stiffness raises cost, not the error rate.** The PDE is about 3,500 times stiffer than the ODE, yet the rate of harmful decisions is the same. Refining the PDE's own grid from 41 to 81 points changed the full model's decision for 3 of 100 patients, by the same boundary mechanism.
5. **Decisions can be certified.** Comparing each decision's margin with a calibrated error bound identifies the decisions that can be trusted, with a guaranteed error rate (at most α). In practice the rate was far below the guarantee.
6. **The population decision is robust.** The GPs often chose a different population delay (D3), but the cost was never more than one patient in 1,000.
7. **Dynamics and stiffness of the ODE.** A mathematical analysis explains its heart rate (period about 700 ms), why one-to-one conduction only holds for α_V up to about 30, and how stiff it is (a stiffness index of about 10–36, growing like α_V²).

## 3. Why it matters

Mechanistic models are increasingly used to support decisions, often with surrogates to make them affordable. Examples include:

- classifying drugs into cardiac-safety risk categories from simulations;
- choosing therapies with patient-specific "digital twins";
- deciding whether engineering designs are safe.

This work shows that validating a surrogate by its accuracy alone is not enough for such uses. **Individual-level** decisions can change near decision boundaries even when accuracy is excellent; **population-level** conclusions are much more robust. The study also shows what to do instead:
- report decision disagreement, split into harmless and harmful cases, by accuracy and by distance to the decision boundary;
- certify each decision against a calibrated error bound, and re-run the full model for the rest.

The same analysis applies to the error introduced by discretizing partial differential equations: the PDE's own mesh changes decisions in exactly the same way.

## 4. What the code does

Running the experiment carries out these steps, in order:

1. **Simulate virtual patients with the FOM.**
   - Draw α_V (log-uniform on [3, 30]) and K (uniform on [0.18, 0.32]).
   - Integrate the coupled oscillators with SciPy's BDF solver (rtol 1e-8, atol 1e-10, maximum step 0.04).
   - Detect the beats and record the first 200 AV intervals after a start-up period.
   - Keep the patient only if every atrial beat is followed by exactly one ventricular beat (strict one-to-one conduction).

   Results are cached on disk, so no patient is simulated twice.
2. **Train GP surrogates.**
   - Inputs and outputs: log α_V and K, mapped to all 200 AV intervals.
   - Kernel and fitting: constant × squared-exponential kernel with one length scale per input, and 5 optimizer restarts.
   - Design: nested training sets of each size, in independent repetitions.
3. **Make the three decisions** from the FOM output and from each GP's predictions, using identical rules.
4. **Compare.**
   - Classify every disagreement by its consequence under the FOM: agree, different-but-equal-cost, suboptimal, unacceptable, or missed option.
   - Measure how large each consequence is.
   - Compute the Monte Carlo probability regret for D3.
5. **Summarize with uncertainty.**
   - By training size: t-intervals over the repetitions.
   - By accuracy band: a two-way bootstrap over repetitions and patients.
   - For D3 regret: a paired bootstrap.
   - Write a plain-language report, CSV summaries and figures.

**Version 06** adds, on top of these steps:

6. **Decision rules, margins and certification** (`p32`–`p34`, `p36`). Five rule variants, the decision margin of every patient, and the certification procedure. For the ODE these are computed from the saved Version 05 predictions, without any new simulation (`p36`).
7. **The PDE experiment** (`p30`, `p31`, `p35`). Verification checks fixed in advance (Jacobian, one-point PDE = ODE, choice of the diffusion coefficient by a pilot, mesh convergence, stiffness), then the same pipeline as above on the PDE model, plus the decision-rule and certification analysis.

## 5. Repository layout

```
LICENSE                             MIT License (code)
LICENSE-DATA.md                     CC BY 4.0 (results and documents)
README.md                           this page
.gitignore
/code
    README.md                       how to run the experiments and analyze the results
    p01_av_model.py                 ODE equations (coupled modified Van der Pol oscillators)
    p02_av_solver.py                solver settings
    p03_av_events.py                beat (event) detection
    p04_av_intervals.py             AV-interval definition
    p09_gp_model.py                 Gaussian-process surrogate
    p14_pacing_policies.py          decisions D1-D3
    p18_pilot_rate_variability.py   pilot study that set the heart-rate variation
    p19_rate_variability.py         heart-rate variation (exact time-warp of the atrial cycle)
    p20_fom_heart.py                simulate one virtual patient; one-to-one test; cache
    p21_population_sampling.py      sampling of virtual patients
    p22_parallel_fom.py             parallel FOM simulations
    p23_case_analysis.py            FOM-versus-GP decision comparison and consequences
    p24_statistics.py               Wilson, t and bootstrap intervals
    p25_run_experiment.py           ENTRY POINT (ODE): runs the whole ODE experiment
    p26_figures.py                  figures written at the end of a run
    p30_pde_model.py                PDE model: diffusive fiber, discretization, sparse Jacobian
    p31_pde_heart.py                simulate one PDE patient; one-to-one test; cache
    p32_decision_rules.py           six decision rules, interval certificate, decision margin
    p33_certification.py            split-conformal error bound and certification
    p34_decision_analysis.py        rule, margin and certification analysis of one results folder
    p35_run_pde_experiment.py       ENTRY POINT (PDE): verification checks and the PDE experiment
    p36_ode_reanalysis.py           rule, margin and certification analysis of the saved ODE results
    p37_decision_figures.py         diagnostic figures of the decision analysis
    p38_ic_bc_sensitivity.py        sensitivity of the results to the initial and boundary conditions
    analysis/
        make_figures.py             all figures and numbers of the full ODE write-up (supplement)
        make_paper_figures.py       the ODE figures and numbers of the main paper
        make_v06_figures.py         the PDE, decision-rule and certification figures, tables and numbers
        make_icbc_tables.py         the table and numbers of the initial/boundary-condition sensitivity test
/results
    README.md                                what each results folder contains
    pilot_results/                           pilot study (heart-rate variation)
    paper1_v05_small_results/                ODE, Version 05 small run
    paper1_v05_full_results/                 ODE, Version 05 full run (the ODE results in the paper)
    ode_decision_analysis/                   ODE: rules, margins and certification (from the saved V05 results)
    paper1_v06_pde_small_results/            PDE benchmark run on 41 grid points (failed the mesh check; kept)
    paper1_v06_pde_small_results_n81/        PDE benchmark run on 81 grid points
    paper1_v06_pde_full_results_n81/         PDE full run on 81 grid points (the PDE results in the paper)
    paper1_v06_ic_bc_sensitivity_small/      sensitivity to the initial and boundary conditions: check run
    paper1_v06_ic_bc_sensitivity_full/       sensitivity to the initial and boundary conditions (Supplement S10.3)
    ic_bc_sensitivity_cache/                 every perturbed AV sequence of the sensitivity test
/documents
    experiment_record.md            the full record of the experiment: design, development, checks and results
```

**Not included:**
- **`fom_cache_v05/` and `fom_cache_v06/`** are the simulation caches that the code creates while it runs. They hold the same full-model sequences that are saved in `evaluation_hearts.json`, `calibration_hearts.json` and `training_hearts_XX.json`, and the code rebuilds them automatically when an experiment is re-run.
- **`__pycache__/`** is created automatically by Python.

`.gitignore` keeps these out of the repository.

## 6. Requirements

| Item | Version used for the published results |
|---|---|
| Python | 3.12.13 |
| NumPy | 2.5.0 |
| SciPy | 1.18.1 |
| scikit-learn | 1.9.1 |
| matplotlib | any recent version (figures only) |
| pandas | any recent version (analysis scripts in `code/analysis/` only) |

Install with

```bash
pip install numpy==2.5.0 scipy==1.18.1 scikit-learn==1.9.1 matplotlib pandas
```

**Hardware.**
- **Processor:** the experiments ran on a Linux server with 6 worker processes. Any multi-core machine works. Set the number of workers with `FOM_WORKERS` at the top of `p25_run_experiment.py` (ODE) and `p35_run_pde_experiment.py` (PDE).
- **Memory and disk:** a few GB of free memory is enough. The results folders total about 120 MB, plus the FOM caches.
- **Run time** (6 cores; other machines will differ):
  - **ODE:** one simulation takes 16–34 s on one core (median 22 s). The small run took 0.9 h and the full run a further 2.1 h.
  - **ODE re-analysis** (`p36`): a few minutes, no simulation.
  - **PDE (81 points):** one simulation takes about 23 s. The benchmark ("small") run took 0.43 h and the full run a further 1.0 h.

## 7. How to run the experiments

From inside `/code`.

**ODE experiment (Version 05).**

```bash
python p25_run_experiment.py          # SMALL run: 3 repetitions, 300 evaluation patients
python p25_run_experiment.py --full   # FULL run: 10 repetitions, 1,000 evaluation patients
```

- **Run SMALL first.** It checks that everything works and is reused by the full run: FULL re-uses every patient already simulated, through the shared cache folder `fom_cache_v05/`.
- **Training sizes.** The full run reported in the paper used training sizes **8, 12, 16, 24, 32, 48, 64 and 128**. The exact settings of every run are written to `settings.json` in its results folder.

**Decision rules and certification for the ODE (Version 06; no simulation).**

```bash
python p36_ode_reanalysis.py ../results/paper1_v05_full_results --out ../results/ode_decision_analysis
```

**PDE experiment (Version 06).**

```bash
python p35_run_pde_experiment.py --nodes 81          # SMALL (benchmark) run, with all verification checks
python p35_run_pde_experiment.py --nodes 81 --full   # FULL run
```

- **Always run SMALL first.** It runs every verification check, chooses the diffusion coefficient by the pilot rules, runs a complete mini-experiment and prints a forecast of the full run's duration. The full run reuses its patients through `fom_cache_v06/`, and stops if any verification check fails.
- **`--nodes 81` is the setting used in the paper.** The default (41 points) was the first plan; its benchmark run failed the pre-set mesh check, so the grid was refined to 81 points. Results with `--nodes 81` go to folders ending in `_n81`.

**For all runs:**
- **Interruptions are safe.** Run the same command again and completed work is reused.
- **Results** go to a results folder inside `/code` (for example `paper1_v06_pde_full_results_n81/`), with a plain-language `report.txt`.
- **The results reported in the paper** are already in `/results`, so you do not need to re-run anything to check or re-analyse them.

The pilot study, which chose the size of the heart-rate variation, can be re-run with `python p18_pilot_rate_variability.py`. It takes about 12 minutes on 6 cores and writes `pilot_results/`.

## 8. What the experiments produce

| File | Contents |
|---|---|
| `report.txt` | plain-language summary of the main numbers |
| `settings.json`, `software_versions.json` | every setting and software version used |
| `fit_summary.csv` | one row per GP: accuracy, disagreement rates, consequence rates |
| `training_size_summary.csv` | results by training size, with 95% t-intervals |
| `accuracy_conditioned_summary.csv` | results within accuracy bands (MAE 0–1, 1–2, 2–5, 5–10, 10–20, > 20 ms) |
| `cases_XX.csv.gz` | every patient × GP comparison (repetition XX), including P, A and acceptability at all 17 delays for both models |
| `robust_all.csv`, `robust_curves_XX.csv` | population decision (D3), regret intervals and probability curves |
| `fom_population_summary.csv` | description of the virtual patients (FOM only) |
| `gp_fits_all.csv` | fitted GP hyperparameters and optimizer warnings |
| `gp_predictions_XX.npz` | every GP prediction, so analyses can be redone without refitting |
| `evaluation_hearts.json`, `training_hearts_XX.json` | all FOM sequences, parameters, run times and solver statistics |
| `figures/` | summary figures |
| `progress.log`, `stage_timings.csv` | audit trail |

The PDE runs also write:

| File | Contents |
|---|---|
| `verification.json`, `verification_report.txt` | every verification check, with PASS/FAIL, the pilot table for the diffusion coefficient, the mesh study and the stiffness index |
| `calibration_hearts.json` | the calibration patients used for certification |
| `decision_analysis/` | rule, margin and certification analysis (also written by `p36` for the ODE) |

The decision analysis (`decision_analysis/` or `ode_decision_analysis/`) contains:

| File | Contents |
|---|---|
| `heart_margins.csv` | decision margins (D1 and D2) of every patient under every rule |
| `decision_rules_cases.csv.gz` | every patient × GP × rule comparison, with error, outcome and margin |
| `rules_summary.csv`, `rules_by_accuracy.csv`, `rules_by_margin.csv` | consequential rates by rule and training size, accuracy band and margin band |
| `certification.csv`, `certification_summary.csv` | error bound, coverage, certified share and certified-but-wrong counts, per GP and summarized |
| `decision_analysis_report.txt`, `figures/` | plain-language summary and diagnostic figures |

## 9. Reproducing the paper's figures and numbers

Every number in the manuscript is computed from the saved results, not typed by hand:

```bash
cd code
python analysis/make_figures.py        ../results/paper1_v05_full_results  ../results/pilot_results  .
python analysis/make_paper_figures.py  ../results/paper1_v05_full_results
python analysis/make_v06_figures.py    --code . \
       --ode         ../results/paper1_v05_full_results \
       --ode-rules   ../results/ode_decision_analysis \
       --pde         ../results/paper1_v06_pde_full_results_n81 \
       --pde-small41 ../results/paper1_v06_pde_small_results \
       --pde-small81 ../results/paper1_v06_pde_small_results_n81
```

The sensitivity test of the initial and boundary conditions has its own table script:

```bash
python analysis/make_icbc_tables.py --sensitivity ../results/paper1_v06_ic_bc_sensitivity_full \
       --cache ../results/ic_bc_sensitivity_cache --ode ../results/paper1_v05_full_results \
       --pde ../results/paper1_v06_pde_full_results_n81
```

- **What they write:** PDF figures to `code/figures/`; all quoted numbers to `analysis/numbers.json`, `analysis/paper_numbers.json` and `analysis/v06_numbers.json`; and the supplement's PDE, rule and certification tables to `analysis/v06_tables/`.
- **What they compute:** they run no new experiment. `make_figures.py` runs three small illustrative simulations for the explanatory figures, and `make_paper_figures.py` short single-oscillator simulations for the stability, period and stiffness analysis (seconds to a minute). `make_v06_figures.py` only reads saved output; it compares the decisions of the 41- and 81-point PDE models on the 100 patients the two benchmark runs share.

These commands use the results stored in `/results`. To use the output of your own runs instead, replace the paths.

## 10. Changing the experiment

All experimental choices are declared in one place:

| What | Where |
|---|---|
| Training sizes, repetitions, number of evaluation patients | `MODES` in `p25_run_experiment.py` |
| Ranges of α_V and K, random seed, number of workers | top of `p25_run_experiment.py` |
| Candidate delays, the 25% and 175 ms limits, cost weights | `POLICY` in `p25_run_experiment.py` |
| Heart-rate variation (amplitude, seed, periods) | `p19_rate_variability.py` and the FOM settings in `p20_fom_heart.py` |
| GP kernel and optimizer restarts | `p09_gp_model.py` |
| Solver tolerances and step size | `p02_av_solver.py` |
| PDE: diffusion candidates and pilot rules, grid size, mesh tolerance, PDE design | top of `p35_run_pde_experiment.py`; `--nodes`, `--mesh-tolerance`, `--diffusion` |
| Decision-rule variants | `RULES` in `p32_decision_rules.py` |
| Certification: risk levels α, ODE calibration split | `ALPHAS` in `p33_certification.py`; top of `p36_ode_reanalysis.py` |

If you change the model or the heart-rate variation, use a new cache folder name (`FOM_CACHE`) so that old simulations are not reused. (The PDE cache is keyed by diffusion coefficient and grid size, so runs with different `--nodes` never mix.)

## 11. The experiment record

[`documents/experiment_record.md`](documents/experiment_record.md) is the public record of the experiment. It describes:
- the model, the decisions and the surrogate in full;
- every setting and the reason for it;
- how the design developed, including an earlier version (V04) that did not work and the diagnosis that led to the final design, and the Version 06 additions (decision rules, certification and the PDE model, including the grid refinement from 41 to 81 points);
- the pilot study that fixed the heart-rate variation, using criteria set in advance;
- all results, with plain-language explanations;
- the mathematical analysis of the model's dynamics and stiffness, the decision margin and the certification guarantee.

It is condensed from the author's dated, append-only laboratory notebook, which is available on request.

## 12. Use of AI tools

The code, analyses and write-up were produced with generative AI tools under the author's direction:
- **Early stages:** ChatGPT (OpenAI) and Claude (Anthropic) drafted parts of the code and early text.
- **Final version:** all code, data analysis, figures and text were produced with Claude (Anthropic) working interactively with the author.

The author defined the research question, made all design decisions (recorded in the laboratory notebook and summarized in the experiment record), ran all simulations on the author's own computing resources, and reviewed the code, analyses and text. Every reported number is generated from the saved output by the scripts in this repository, so it can be checked independently.

## 13. How to cite

If you use this code or data, please cite the archived release:

> Demetrius Taylor and Majid Bani-Yaghoub (2026). *Approximation Error and Decision Fidelity in Surrogate Models of Differential Equations* (Version v1.0.0) [Computer software]. Zenodo. [https://doi.org/10.5281/zenodo.25537289](https://doi.org/10.5281/zenodo.25537289)

```bibtex
@misc{paper1code,
  author       = {Taylor, Demetrius and Bani-Yaghoub, Majid},
  title        = {Approximation Error and Decision Fidelity in Surrogate Models of Differential Equations},
  year         = {2026},
  version      = {v1.0.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25537290},
  url          = {https://github.com/dtaylor-umkc/av-delay}
}
```

A citation for the paper will be added here once it is published.

## 14. License

- **Code** (everything in `/code`): [MIT License](LICENSE). Anyone may use, modify and redistribute the code, provided the copyright notice is kept.
- **Results and documents** (everything in `/results` and `/documents`, and this README): [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE-DATA.md). Anyone may reuse them, provided the work is cited (see [How to cite](#13-how-to-cite)).
