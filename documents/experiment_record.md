# Experiment Record

### Surrogate accuracy and decision agreement in ODE and PDE models of atrioventricular timing

This document is the public record of the computational experiments behind the paper *Surrogate Accuracy Does Not Guarantee Decision Agreement: Evidence from ODE and PDE Models of Atrioventricular Timing*. There are two parts:
- **Version 05:** the ODE experiment.
- **Version 06:** six decision rules, decision margins, a certification procedure, and a PDE version of the model.

It describes:
- the final design and the reason for each choice;
- how the design developed, including an earlier version that did not work;
- the checks that were made;
- the results, with plain-language explanations.

It is condensed from the author's dated laboratory notebook (November–December 2026). Every number below is produced from the saved output by the scripts in `/code` (see [Section 15](#15-reproducing-the-results)).

**Contents**

1. [Purpose](#1-purpose)
2. [The model](#2-the-model)
3. [From simulation to AV intervals](#3-from-simulation-to-av-intervals)
4. [The three decisions](#4-the-three-decisions)
5. [The surrogate](#5-the-surrogate)
6. [Experimental design](#6-experimental-design)
7. [How the design developed](#7-how-the-design-developed)
8. [Results for the ODE model](#8-results-for-the-ode-model)
9. [Why accurate surrogates change decisions](#9-why-accurate-surrogates-change-decisions)
10. [Dynamics and stiffness of the model](#10-dynamics-and-stiffness-of-the-model)
11. [Decision rules and decision margins](#11-decision-rules-and-decision-margins)
12. [Certifying decisions](#12-certifying-decisions)
13. [Results for the PDE model](#13-results-for-the-pde-model)
14. [Limitations](#14-limitations)
15. [Reproducing the results](#15-reproducing-the-results)
16. [Timeline](#16-timeline)

---

## 1. Purpose

Fast statistical **surrogates**, most often Gaussian processes (GPs), are used in place of expensive differential-equation models whenever many model runs are needed. Surrogates are validated by their numerical accuracy, but their outputs are often used to make decisions. Decisions are usually discontinuous functions of the output: a value is compared with a threshold, or the best of a few options is chosen.

The experiment asks three questions:
1. **If a surrogate predicts a model's output very accurately, does it also produce the same decisions?**
2. **Does the answer change for a stiff, spatially extended PDE model**, where surrogates are most needed?
3. **Can one tell, without running the full model, which surrogate decisions to trust?**

It answers them in settings where the full model can be evaluated for every case, so every decision the surrogate makes can be checked.

The setting is synthetic. The model is not fitted to patients and the decision thresholds were chosen for the study. Nothing here is a clinical recommendation.

---

## 2. The model

### 2.1 Equations

The full-order model (FOM) is a pair of coupled, modified Van der Pol oscillators (Grudziński–Żebrowski type). One represents the atria and one the ventricles:

$$
\ddot x_A + \alpha_A (x_A - v_1)(x_A - v_2)\,\dot x_A + \frac{x_A(x_A+d)(x_A+e)}{de} = 0,
$$

$$
\ddot x_V + \alpha_V (x_V - v_1)(x_V - v_2)\,\dot x_V + \frac{x_V(x_V+d)(x_V+e)}{de} = K\,(x_A - x_V).
$$

| Parameter | Value | Meaning |
|---|---|---|
| $\alpha_A$ | 2 | atrial damping (fixed) |
| $v_1, v_2$ | −0.2, 0.2 | where the damping changes sign |
| $d, e$ | 1, 3 | shape of the restoring force |
| $\alpha_V$ | varies, 3–30 | ventricular damping (defines a virtual patient) |
| $K$ | varies, 0.18–0.32 | coupling strength from atrium to ventricle (defines a virtual patient) |
| time scale | 1 unit = 100 ms | |
| initial state | $(x_A, \dot x_A, x_V, \dot x_V) = (0.1, 0.1, -0.1, 0.1)$ | |

The coupling is one-way: the atrium drives the ventricle but is not affected by it. For the numerical solver, each second-order equation is written as two first-order equations, $\dot x = y$ and $\dot y = \ldots$. This is the same model in a different form.

### 2.2 Small variation of the heart rate

A real heart rate is never perfectly constant. With a perfectly constant atrial rate, every beat of a virtual patient has exactly the same AV interval, and the decisions in Section 4 become trivial (Section 7.2). The atrial rate is therefore varied slightly. Both atrial first-order equations are multiplied by

$$
r(t) = 1 + a\,\sigma(t), \qquad \sigma(t) = \sqrt{2/5}\,\sum_{j=1}^{5} \sin(\omega_j t + \varphi_j), \qquad a = 0.005 .
$$

- **What it does.** This is an exact *time-warp*: the atrial oscillation keeps its shape but runs slightly faster or slower from moment to moment. The typical (root-mean-square) variation is 0.5%, the extremes are about ±1.1%, and the heart rate ranges from 84.8 to 86.7 beats per minute.
- **How the constants were chosen.** The five periods $2\pi/\omega_j$ (between 20 and 150 time units, i.e. 2–15 s) and the five phases were drawn **once** with a fixed seed (20261120). They are then fixed constants of the model.
- **Why the model stays deterministic.** The same pattern is used for every virtual patient. Because the coupling is one-way, every patient sees exactly the same atrial beat times, so the FOM remains a deterministic function of $(\alpha_V, K)$. The surrogate needs no extra input for the variation.
- **How the amplitude was chosen.** By a pilot study with criteria fixed in advance (Section 7.3).

### 2.3 The PDE model (Version 06)

**Why a PDE, and why true diffusion.** In the ODE model the ventricle is a single point, so the AV interval contains no conduction time. In the heart, activation spreads through the His–Purkinje system and the ventricular muscle at a finite speed. The standard continuum description of that spread is a reaction–diffusion (cable or monodomain) equation, in which neighbouring tissue is coupled by diffusion of the membrane potential.
- A fixed delay added to the ODE's output, or an ad hoc chain of oscillators, would leave the numerical character of the problem unchanged.
- True diffusion, a Laplacian acting on the state, brings the two features that make PDE models expensive and surrogates attractive: a travelling activation front whose conduction time depends on the patient, and the strong stiffness of the discretized system.

**Equations.** The atrium is unchanged, including the heart-rate variation. The ventricle becomes a fiber $0 \le s \le 1$ of the same tissue, written in the first-order (Liénard) variables $x$ and $w = \dot x/\alpha_V + F(x)$, with $F(x) = x^3/3 - v^2 x$:

$$
\partial_t x = \alpha_V\,\bigl(w - F(x)\bigr) + D\,\partial_{ss} x, \qquad
\partial_t w = \frac{1}{\alpha_V}\Bigl(-g(x) + \chi(s)\,(x_A - x)\Bigr), \qquad
\chi(s) = \frac{K}{\ell}\,\mathbf 1_{[0,\ell]}(s),\ \ \ell = 0.1,
$$

with insulated (no-flux) ends.

| Design choice | Reason |
|---|---|
| Diffusion added to the first-order (Liénard) form | This is how the FitzHugh–Nagumo cable equation descends from the Van der Pol oscillator. Adding it to the second-order equation would give a wave equation instead. |
| The ODE is contained exactly | With one grid point (which receives the whole drive) and no diffusion, the equations reduce exactly to the ODE ventricle. |
| Junction drive on the first 10% of the fiber, total strength $K$ | The same total drive as the ODE on every grid. A drive at one grid point would deliver a total drive that vanishes as the grid is refined (Section 7.6). |
| AV interval measured at the far end ($s = 1$) | It includes the conduction time along the fiber. The near-end activation is also recorded; the difference is the conduction time. |
| Diffusion coefficient $D = 0.3$ | Chosen by a pilot with rules fixed in advance (Section 7.7). |

**Discretization.** Method of lines on $M = 81$ equally spaced points (164 equations), centred second differences with mirror points at the ends, and drive coefficients weighted by each point's share of the junction. The system is integrated with the ODE's BDF settings and an analytic sparse Jacobian.

---

## 3. From simulation to AV intervals

| Step | Definition |
|---|---|
| Solver | SciPy `solve_ivp`, BDF method, rtol $10^{-8}$, atol $10^{-10}$, maximum step 0.04, end time 1,700 units |
| Beats | upward zero crossings of $x_A$ (atrial beat) and $x_V$ (ventricular beat) |
| Start-up | everything before $t = 80$ is discarded |
| AV interval | for each atrial cycle (one atrial beat to the next), the time from the atrial beat to the ventricular beat inside that cycle, × 100 ms |
| Sequence | the first 200 atrial cycles after start-up |
| Acceptance | **strict one-to-one conduction**: every one of the 200 cycles must contain exactly one ventricular beat; otherwise the patient is rejected |

**Why strict one-to-one conduction.** If a cycle has no ventricular beat, or two, the recorded number is no longer a conduction delay, and the $i$-th output no longer means the same thing in different patients. Section 7.2 explains how this was discovered.

**Solver verification.**
- **The check.** The period of the uncoupled ventricle ($K = 0$) was computed with the production BDF settings and with a high-accuracy Radau reference (rtol $10^{-12}$, atol $10^{-14}$), for $\alpha_V$ from 1 to 500.
- **Agreement.** The two agree to a relative difference of at most $3.6 \times 10^{-8}$, so the solver does not fail silently anywhere in this range.
- **Periods and solver work:**

| $\alpha_V$ | 1 | 2 | 5 | 10 | 20 | 50 | 100 | 200 | 500 |
|---|---|---|---|---|---|---|---|---|---|
| Period (ms) | 699.3 | 699.7 | 703.1 | 714.0 | 746.2 | 879.8 | 1,185.0 | 1,879.6 | 4,092.4 |
| Solver evaluations per period | 493 | | | | | | | | 5,597 |

The solver work per period grows steadily with $\alpha_V$ between these two values.

**PDE.** The same definitions apply, with the ventricular beat taken as an upward zero crossing of $x$ at the far end of the fiber. The PDE's own verification (Jacobian, agreement with the ODE, mesh convergence, stiffness) is described in Section 7.7.

---

## 4. The three decisions

The decisions mimic how a dual-chamber pacemaker's AV delay is chosen. After each atrial beat the pacemaker waits a programmed delay $d$:
- if the patient's own ventricular beat arrives first, nothing happens;
- otherwise the pacemaker paces the ventricle.

Seventeen candidate delays are considered, $d = 120, 125, \ldots, 200$ ms. For a patient with AV intervals $AV_1, \ldots, AV_{200}$:

- **Pacing burden** $P(d)$: the fraction of beats with $AV_i > d$, i.e. beats that would be paced.
- **Mean activation delay** $A(d)$: the average of $\min(AV_i, d)$, i.e. how long the ventricles wait on average.

The two goals conflict. Unnecessary pacing is undesirable, which favours long delays; long waiting is undesirable, which favours short delays.

| Decision | Definition |
|---|---|
| **D1 – acceptable delays** | delays with $P(d) \le 25\%$ **and** $A(d) \le 175$ ms |
| **D2 – preferred delay** | the acceptable delay with the lowest cost $J(d) = 0.5\,P(d) + 0.5\,A(d)/200$; ties go to the shorter delay; "none" if no delay is acceptable |
| **D3 – robust delay** | over a population of 1,000 virtual patients, the delay acceptable for the largest share (a Monte Carlo estimate of the probability of acceptability); ties go to the lower mean cost, then the shorter delay |

- **What the weights mean.** With these weights, one percentage point of pacing costs the same as 2 ms of activation delay.
- **What the limits are.** The 25% and 175 ms limits and the equal weights are synthetic choices that capture the trade-off. They were fixed before the final experiment and were not changed after seeing any results.

**Worked example** (evaluation patient 736: $\alpha_V = 3.58$, $K = 0.265$; AV intervals 124.3–149.3 ms, mean 139.9 ms):

| Delay (ms) | $P$ | $A$ (ms) | Acceptable | $J$ |
|---|---|---|---|---|
| 120 | 100% | 120.0 | no | 0.800 |
| 135 | 79.5% | 134.6 | no | 0.734 |
| 140 | 50.5% | 137.8 | no | 0.597 |
| 145 | 21.5% | 139.6 | yes | 0.456 |
| **150** | **0%** | **139.9** | **yes** | **0.350 ← preferred** |
| 155–200 | 0% | 139.9 | yes | 0.350 (tie; shorter wins) |

- **D1** for this patient: 145–200 ms.
- **D2**: 150 ms, the first delay above the patient's longest beat (Section 9.1).

---

## 5. The surrogate

| Item | Setting |
|---|---|
| Implementation | scikit-learn `GaussianProcessRegressor` |
| Inputs | $\log\alpha_V$ and $K$, standardized using the training patients only |
| Outputs | all 200 AV intervals at once, standardized output by output, with one shared set of kernel hyperparameters |
| Kernel | constant × squared-exponential (RBF), one length scale per input, bounds $[10^{-3}, 10^{3}]$ |
| Nugget | $10^{-8}$ (the FOM is deterministic, so the GP interpolates its training data) |
| Fitting | maximum marginal likelihood (L-BFGS-B), default start plus **5 random restarts**, best kept |
| Used for decisions | the posterior mean only |

**Why restarts.** In a development test, a single optimization with 32 training patients stopped at a useless solution: length scales at the lower bound, a GP that reproduces its training points but predicts the average elsewhere, and an error of 31.6 ms. Five restarts found the proper fit, with an error of 0.01 ms. Without restarts, some "inaccurate" surrogates would be optimizer failures rather than genuinely data-limited fits.

---

## 6. Experimental design

| Item | Setting |
|---|---|
| Virtual patients | $\log\alpha_V \sim U[\log 3, \log 30]$, $K \sim U[0.18, 0.32]$, independent random draws, master seed 50500 |
| Evaluation set | 1,000 patients, shared by all surrogates (also the Monte Carlo sample for D3) |
| Training sizes | 8, 12, 16, 24, 32, 48, 64, 128 patients, **nested** within a repetition |
| Repetitions | 10, each with its own independent training sample |
| Surrogates | 8 sizes × 10 repetitions = **80 GPs** |
| Comparisons | 80 GPs × 1,000 patients = **80,000** |

**Outcome of a D2 comparison.** Each comparison is judged by what the FOM says would happen if the GP's choice were used:

| Outcome | Meaning | Consequential? |
|---|---|---|
| agree | same delay, or neither model finds an acceptable delay | no |
| different, equal cost | different delay, same FOM cost | no |
| suboptimal | GP's delay acceptable to the FOM but costs more | **yes** |
| unacceptable | GP's delay breaks a FOM limit (including a GP choice for a patient with no acceptable delay) | **yes** |
| missed option | the FOM has an acceptable delay, the GP finds none | **yes** |

For D3, the **probability regret** is the FOM's probability at its own choice minus the FOM's probability at the GP's choice.

**Fixed before the main run:**
- the outcome categories above;
- the accuracy bands for per-patient MAE (0–1, 1–2, 2–5, 5–10, 10–20 and > 20 ms);
- the per-fit summaries;
- the robust-decision comparison;
- all thresholds.

**Statistics.** Comparisons share surrogates and patients, so they are not independent.
- **By training size:** the 10 repetitions are the units, with 95% $t$-intervals.
- **By accuracy band:** a two-way bootstrap (2,000 replicates) resamples repetitions and patients independently (Owen, 2007).
- **D3 regret:** a paired bootstrap over patients; regret whose interval contains zero is treated as indistinguishable from none.
- **Proportions:** Wilson intervals.

**Added after the main run.** The analyses in Section 9 were added after the full run to explain the results. They use only the saved output; no new simulation was run. The same holds for the Version 06 analyses of the ODE (decision rules, margins and certification, Sections 11–12).

**PDE design (Version 06).** Fixed before the PDE run:

| Item | Setting |
|---|---|
| Virtual patients | same ranges as the ODE, master seed 60600 |
| Evaluation set | 500 patients (also the Monte Carlo sample for D3) |
| Calibration set | 200 further patients, used only for certification |
| Training sizes | 8, 12, 16, 24, 32, 48, 64, nested; 5 repetitions |
| Surrogates | 35 GPs, identical in form to the ODE's |
| Comparisons | 35 × 500 = **17,500** |
| Analyses | the ODE's categories, bands and statistics, plus the decision rules, margins and certification of Sections 11–12 |

**Calibration for the ODE.** The 1,000 saved evaluation patients were split once, at random (seed 20261130), into 300 calibration and 700 test patients. The rule and margin analyses use all 1,000.

---

## 7. How the design developed

The final design (Version 05) is the result of several earlier versions. The record of what failed is kept because it explains the design choices.

### 7.1 Versions 1–3 (3–19 November 2026)

The model, solver, event detection, AV-interval extraction, sampling, GP and decision modules were built one at a time, each checked by running it on the author's computer.
- **First run.** A first end-to-end run (8 training and 4 evaluation configurations, one GP) showed that the pipeline worked and that GP errors could change a pacing choice. The one disagreement it found came from a prediction with a 120 ms error at a single beat, so it said nothing about *accurate* surrogates.
- **Version 3.** Version 3 introduced the current two-objective decision rules (Section 4). The full-scale design then planned (thousands of patients, 100 repetitions) was too expensive for the available computing budget of about 48 hours, so a smaller design was adopted.

### 7.2 Version 4 and its diagnosis (20 November 2026)

Version 4 sampled $\alpha_V$ at nine levels from 1 to 500. It skipped atrial cycles without a ventricular beat instead of rejecting the patient, and used a constant atrial rate. Its small run gave GP errors of 100–125 ms. A diagnosis using only the saved output found three problems:

1. **Outputs that were not conduction delays.**
   - For $\alpha_V \ge 100$, the uncoupled ventricle is much slower than the atrium (periods of 1,185–4,092 ms against 700 ms), so the ventricle does not follow the atrium one-to-one.
   - The recorded "AV intervals" were then ventricular phases from whichever cycles happened to contain a beat, spread over 0–700 ms.
   - The GP could not represent this: its length scale collapsed to the lower bound in every fit.
   - The same GP form, trained only on patients with genuine one-to-one conduction, had an error of 0.4 ms.
2. **Degenerate decisions.**
   - With a constant atrial rate, every beat of a patient has the same AV interval $c$. Then $P(d)$ is 0 or 1, the 25% limit never matters, and every acceptable delay has the same cost, so the preferred delay is just the tie-break.
   - An accurate GP produced essentially no disagreements under these conditions, so the question could not be tested.
3. **Possible optimizer failure** (Section 5).

**Changes made for Version 5:**
- strict one-to-one conduction;
- $\alpha_V$ restricted to [3, 30];
- the heart-rate variation;
- optimizer restarts;
- recording of all GP warnings and fitted hyperparameters.

All changes were decided from FOM-only diagnostics, before any Version 5 GP was trained, and none was chosen to increase or decrease GP disagreement.

### 7.3 Pilot study for the heart-rate variation (20 November 2026)

Four amplitudes (0.5%, 1%, 2%, 4% RMS) were applied to 24 patients ($\alpha_V \in \{1, 2, 5, 10, 20, 50\}$ × four values of $K$), giving 96 FOM runs and no GP. An amplitude passed if:

- **C1:** at least 90% of patients keep one-to-one conduction;
- **C2:** the median spread of a patient's AV intervals (5th–95th percentile) is at least 10 ms;
- **C3:** at least half of the relevant patients face a real choice of delay rather than a tie-break;
- **C4:** the heart rate stays within 60–100 beats per minute.

The pre-set rule was to take the **smallest** passing amplitude, so that the model is changed as little as possible.

| Amplitude | One-to-one kept | Median AV spread | Real choice (relevant patients) | Heart rate | Verdict |
|---|---|---|---|---|---|
| 0.5% | 95.8% | 10.2 ms | 71% of 7 | 84.8–86.7 bpm | **pass (selected)** |
| 1% | 95.8% | 20.3 ms | 100% of 9 | 83.8–87.6 bpm | pass |
| 2% | 91.7% | 41.0 ms | 100% of 10 | 81.8–89.5 bpm | pass |
| 4% | 66.7% | 78.6 ms | 100% of 5 | 77.9–93.3 bpm | fail (C1) |

The pilot also showed which patients face a genuine trade-off:
- $\alpha_V = 1$, 2 and 50 gave mean AV intervals above 175 ms (no acceptable delay);
- $\alpha_V = 5$–10 with strong coupling gave intervals entirely below 120 ms (every delay acceptable);
- genuine trade-offs occurred mainly for $\alpha_V$ between 5 and 20.

This led to the population range $3 \le \alpha_V \le 30$.

### 7.4 Version 5 small run (21 November 2026)

3 repetitions, training sizes 8–128, 300 evaluation patients, 0.9 hours on 6 cores.
- No patient failed the one-to-one test.
- All GP fits were healthy.
- The results already showed the main pattern of Section 8.

The training sizes for the full run were then changed from (8, 16, 32, 64, 128, 256) to (8, 12, 16, 24, 32, 48, 64, 128), for two reasons:
- 256 patients added no information, because the error was already 0.01 ms at 128;
- the intermediate sizes add resolution where the error is 0.1–10 ms.

### 7.5 Version 5 full run (21 November 2026)

The full run (Section 6) took 2.1 hours on 6 cores, reusing the small run's patients through a cache.
- None of the 1,008 evaluation candidates or the 1,440 training candidates failed the one-to-one test.
- The experiment was then frozen. No code, setting or threshold was changed afterwards.

### 7.6 Version 06: what was added and why (30 November 2026)

A review of the manuscript asked for four things:
1. a shorter title;
2. a decision rule more general than "round up the longest beat";
3. a practical certification procedure using a held-out calibration set;
4. a PDE version of the model.

Items 2–4 were implemented together. The Version 05 code and results were not changed.

| Decision | Reason |
|---|---|
| **No ODE re-simulation.** The rules, margins and certification for the ODE are computed from the saved Version 05 predictions (`p36`). | Everything needed (the full-model sequences and every GP prediction) was already saved. |
| **A rule with a genuinely different margin.** Lowering the pacing weight was tried first on the saved ODE outputs. | Every weight down to 0.05 still reduced to "round up the longest beat". The **activation-priority** rule (weight 0: the shortest acceptable delay) depends on a different beat and was adopted. |
| **The junction drive** replaced a drive at the first grid point. | Found during code testing, before any PDE run: a one-point drive delivers a total drive proportional to the grid spacing, so on fine grids the fiber would almost never follow the atrium and results would depend on the grid. |
| **Diffusion coefficient chosen by pilot rules fixed in advance.** | So that the choice could not be tuned towards any result (Section 7.7). |
| **Benchmark ("small") run before the full run**, with verification checks; the full run stops if any check fails. | To validate the code and the model before spending the full budget. |

### 7.7 PDE benchmark runs and verification (30 November 2026)

**First benchmark: 41 grid points.** Every check passed except mesh convergence.

| Check (fixed in advance) | Result |
|---|---|
| Analytic Jacobian vs finite differences (tolerance $10^{-5}$) | $1.2 \times 10^{-7}$: **pass** |
| One-point PDE code vs ODE code, 2 patients (tolerance 0.01 ms) | $1.7 \times 10^{-5}$ and $2.0 \times 10^{-5}$ ms: **pass** |
| Choice of $D$ (pilot rules below) | $D = 0.3$ |
| Mesh: 41-point vs 81-point AV intervals, 3 patients (tolerance 0.5 ms) | 0.42, 0.64, 0.94 ms: **fail** |

**Choice of the diffusion coefficient.** Twelve pilot patients were simulated for each candidate. The rules were:
- **P1:** at least 90% conduct one-to-one;
- **P2:** at least 25% face a restricted acceptable set;
- **P3:** the median conduction time is at least 5 ms;
- among the values that pass, take the one whose median conduction time is closest to 45 ms, near the typical His–Purkinje (HV) conduction time.

| $D$ | One-to-one | Restricted | Median conduction | Median mean AV | Passes |
|---|---|---|---|---|---|
| 0.01 | 75% | 33% | 105.2 ms | 121.6 ms | no (P1) |
| 0.03 | 75% | 22% | 47.8 ms | 66.4 ms | no (P1) |
| 0.1 | 92% | 0% | 26.4 ms | 65.7 ms | no (P2) |
| **0.3** | 100% | 42% | 25.1 ms | 114.8 ms | **yes (chosen)** |
| 1 | 100% | 75% | 18.4 ms | 134.5 ms | yes |

(81-point pilot; the 41-point pilot gave the same choice.)

**The decision about the grid.** With the 41-point grid failing its pre-set tolerance, there were two options:
- relax the tolerance;
- refine the grid.

Refining was chosen, so that the criterion fixed in advance was kept. The code gained the `--nodes` and `--mesh-tolerance` options (v6.1). The 41-point run is kept in `results/paper1_v06_pde_small_results/`.

**Second benchmark: 81 grid points.** All checks passed.

| Patient ($\alpha_V$, $K$) | 41 vs 161 points | 81 vs 161 points |
|---|---|---|
| 8.52, 0.203 | 0.558 ms | **0.139 ms** |
| 7.68, 0.285 | 0.864 ms | **0.227 ms** |
| 5.83, 0.286 | 1.272 ms | **0.334 ms** |

- **Rate of convergence.** Halving the grid spacing reduces the difference by a factor of 3.8–4.0. That is an observed order of about 1.5, probably limited by the step in the junction drive.
- **Remaining error.** By Richardson's argument, the 81-point solution is within about 0.5 ms of the continuum solution.

**Stiffness** (patient $\alpha_V = 8.52$, $K = 0.203$):

| Model | Largest eigenvalue modulus | Stiffness index $S$ |
|---|---|---|
| ODE | 2.2 | 15 |
| PDE, 41 points | 1,922 | 13,485 |
| PDE, 81 points | 7,682 | 53,896 |
| PDE, 161 points | 30,722 | 215,541 |

$S$ grows four-fold with each halving of the grid spacing: the diffusion term adds eigenvalues of size about $4D/h^2$. Despite this, a PDE solve takes a median of 23.4 s, against 21.8 s for the ODE, because the implicit solver with a sparse Jacobian absorbs the stiffness.

**The grid changes decisions too.** The two benchmark runs used the same 100 evaluation patients, so the full model's own decisions on the two grids can be compared (`analysis/make_v06_figures.py`).
- **Size of the change.** Refining from 41 to 81 points changed a patient's AV intervals by a median of 0.45 ms (at most 1.9 ms).
- **Preferred delay (D2).** It changed for 3 of the 100 patients under the baseline rule (2 under activation priority).
- **Acceptable set (D1).** It changed for 2–4 patients.
- **Every D2 change was one 5 ms step,** in a patient whose decision margin was below 0.6 ms (0.05, 0.13 and 0.57 ms). This is the same boundary mechanism by which surrogates change decisions.

### 7.8 PDE full run (30 November 2026)

- **Design:** 500 evaluation patients (504 candidates), 200 calibration patients (216 candidates), and 5 repetitions of 64 training patients (72 candidates each).
- **Run time:** 1.0 hour on 6 cores, reusing the 81-point benchmark's patients.
- **One-to-one test:** all 1,080 candidates conducted one-to-one.
- **Checks:** all passed again.
- **Freeze:** no code, setting or threshold was changed after the run.

### 7.9 Sensitivity to the initial and boundary conditions (7–8 December 2026)

**Why.** The advisor asked:
1. for a justification of the initial and boundary conditions;
2. for a test of whether the results are sensitive to 1–5% changes of them.

The justification and the full results are in Supplement S10.3.

**Design** (`p38_ic_bc_sensitivity.py`, seed 70700). Randomly chosen published patients (80 PDE, 100 ODE) were re-solved with one condition changed at a time:

| Change | Definition | Model |
|---|---|---|
| Initial values scaled | all four initial values × (1 ± 1%) and × (1 ± 5%) | ODE, PDE |
| Non-uniform initial fiber state | $x(s,0) = -0.1(1 + \varepsilon\cos\pi s)$, $\varepsilon$ = 1%, 5% | PDE |
| Flux at the far end / near end | zero flux replaced by $\pm$1% or $\pm$5% of the steepest gradient $G$ of the patient's own solution | PDE |
| Atrial input region | length × (1 ± 1%) and × (1 ± 5%), total drive unchanged | PDE |

**Why a flux.** The no-flux condition sets the end gradient to zero, and a percentage of zero is zero. It was therefore replaced by a small imposed flux, scaled to the solution's own steepest gradient.

**Results** (2.0 h on 6 cores; the unperturbed models were reproduced exactly; no patient lost one-to-one conduction):
- **Ventricle's starting state:** forgotten. A non-uniform initial fiber state changes the last recorded intervals by at most 0.001 ms.
- **All initial values scaled:**
  - every patient shifts permanently by about 0.02 ms (1%) or 0.1 ms (5%), attributed to the atrium's starting phase against the fixed heart-rate pattern;
  - with 5%, 12–22% of patients (mostly $\alpha_V < 5$) differ by more than 1 ms in the first 20 recorded beats, by up to 12.7 ms (ODE) and 5.9 ms (PDE). So the 8 s discarded before recording is not quite enough for the most weakly damped patients.
- **Boundary fluxes:** the near end is negligible (≤ 0.003 ms at the end of the recording); the far end gives ≤ 0.5 ms early and ≤ 0.11 ms at the end.
- **Atrial input region:** the largest permanent effect, up to 2.3 ms at −5%. It acts like a model parameter.
- **Decisions:**
  - D1 (baseline rule) never changed.
  - D2 changed for 6 of 1,840 patient–change pairs. Each change was one 5 ms step, for a patient with a decision margin below 0.3 ms.
  - D3 never changed.
- **Surrogate rates:** the GPs' consequential rates against the changed model shift only through those few flipped patients.
- **Conclusion:** the conclusions do not depend on the initial and boundary conditions. The start-up residue is recorded as a limitation; the full model was not changed.

---

## 8. Results for the ODE model

### 8.1 The virtual patients

| Group | Share | Description |
|---|---|---|
| No acceptable delay | 12.1% | long conduction (mean AV interval above 175 ms) |
| Every delay acceptable | 20.8% | short conduction |
| Some delays acceptable | 67.1% | a genuine trade-off |

- **Population summary.** The median mean AV interval is 134 ms (5th–95th percentile 95–190 ms). A patient's AV intervals vary by a median of 18.5 ms from shortest to longest beat (median standard deviation 4.7 ms).
- **Cost.** One FOM solve takes a median of 21.8 s of CPU time (range 16–34 s), so the 1,000-patient Monte Carlo study costs 6.5 CPU-hours.
- **Use of all patients.** All 1,000 patients are used in every comparison.

### 8.2 Accuracy and decisions by training size

| Training patients | Mean MAE (ms) | D2 differs | D2 differs consequentially (95% CI) | Suboptimal | Unacceptable | Missed |
|---|---|---|---|---|---|---|
| 8 | 8.36 | 50.8% | 28.5% (20.1–36.8) | 10.3% | 17.0% | 1.20% |
| 12 | 1.95 | 24.0% | 10.7% (7.1–14.2) | 7.32% | 2.41% | 0.92% |
| 16 | 0.92 | 13.0% | 5.49% (3.70–7.28) | 4.13% | 0.59% | 0.77% |
| 24 | 0.46 | 7.45% | 3.74% (1.64–5.84) | 2.70% | 0.80% | 0.24% |
| 32 | 0.35 | 5.25% | 2.34% (1.09–3.59) | 1.60% | 0.61% | 0.13% |
| 48 | 0.11 | 1.82% | 0.68% (0.19–1.17) | 0.49% | 0.16% | 0.03% |
| 64 | 0.050 | 0.83% | 0.46% (0.25–0.67) | 0.38% | 0.03% | 0.05% |
| 128 | 0.011 | 0.05% | 0.03% (0.00–0.06) | 0.01% | 0.00% | 0.02% |

- **Accuracy improves almost a thousandfold** with training size.
- **Decisions improve more slowly.** At 16 training patients, with an average error below 1 ms, 5.5% of patients still receive a consequentially different preferred delay.
- **GP fits.** All 80 fits ended with interior hyperparameters. The one exception is an 8-patient fit whose $K$ length scale reached the upper bound, meaning it effectively ignored $K$; this is not a collapse.

### 8.3 Accuracy and decisions by each prediction's own error (central result)

| MAE (ms) | Comparisons | D2 differs | D2 differs consequentially | D1 differs |
|---|---|---|---|---|
| 0–1 | 63,108 | 3.16% [2.47, 3.94] | **1.18% [0.91, 1.51]** | 2.25% [1.85, 2.69] |
| 1–2 | 5,728 | 24.4% [21.0, 27.7] | 9.65% [7.07, 12.3] | 19.6% [17.2, 22.2] |
| 2–5 | 5,426 | 47.9% [43.0, 52.1] | 21.5% [18.0, 24.8] | 42.9% [38.3, 47.3] |
| 5–10 | 2,758 | 70.3% [65.4, 74.9] | 41.7% [33.4, 51.0] | 67.1% [61.6, 73.0] |
| 10–20 | 1,621 | 73.2% [62.5, 82.5] | 42.9% [32.9, 55.2] | 71.4% [61.2, 80.6] |
| > 20 | 1,359 | 88.7% [72.0, 96.4] | 64.7% [41.1, 86.8] | 87.6% [69.7, 95.7] |

(95% two-way bootstrap intervals.)

- **No safe threshold.** Fidelity declines steadily with error, but there is no error level below which decisions are safe. Predictions with error below 1 ms (under 1% of a typical AV interval) still changed the preferred delay consequentially about once in a hundred.
- **Many patients involved.** The 1,300 consequential cases with error below 2 ms involve 249 different patients.

### 8.4 How large the consequences are

| MAE band | What a consequential disagreement looks like |
|---|---|
| below 2 ms | all 1,163 suboptimal choices are **exactly one 5 ms step shorter** than the FOM's, adding a median of 1.0 (0–1 ms band) or 1.5 (1–2 ms band) percentage points of pacing, i.e. 2–3 beats of 200; all unacceptable choices with error below 1 ms break only the activation limit, by at most 0.65 ms (1.60 ms in the 1–2 ms band) |
| above 10 ms | almost entirely unacceptable choices, pacing typically 41.5–75 percentage points more than allowed |

### 8.5 The population decision (D3)

- **The FOM's estimate.** The FOM's probability of acceptability rises from 0.208 at 120 ms to a plateau from 180 ms on, with $p = 0.879$ (95% interval 0.857–0.898). The FOM's robust delay is 180 ms.
- **How close the GPs are.** The GP probability curves are close to the FOM's: the largest error, averaged over fits, is 12 percentage points with 8 training patients, 1.0 with 16 and 0.1 with 128.
- **How often the choice differs.** 48 of the 80 GPs chose a different robust delay (185 or 200 ms). By training size, from 8 to 128 patients, 9, 7, 8, 7, 5, 5, 5 and 2 of the 10 GPs differed.
- **What it costs.** The regret was at most 0.001 (one patient in 1,000) for every GP and never distinguishable from zero.

---

## 9. Why accurate surrogates change decisions

These results follow from the structure of the decision rules. The proofs are short and are given in the paper and its supplement. Section 11 generalizes them to any decision rule.

### 9.1 The preferred delay is set by the longest beat

- **Fact 1.** For any delay at or above a patient's longest beat, no beat is paced and $A(d)$ equals the patient's mean AV interval. So the cost is the same for all such delays.
- **Fact 2.** Let $d^+$ be the shortest candidate delay at or above the longest beat. Every shorter delay paces some beats, and the activation time it saves is too small to compensate: $J(d) - J(d^+) \ge 0.3\,P(d) > 0$. So $d^+$ is the cheapest delay.
- **Consequence.** The preferred delay is $d^+$ whenever $d^+$ is acceptable, i.e. whenever the patient's mean AV interval is at most 175 ms. In plain words, the best delay is "the patient's longest beat, rounded up to the next 5 ms grid point".
- **Check.** This holds for 878 of the 879 evaluation patients with an acceptable delay. The exception has a mean AV interval above 175 ms.

### 9.2 What an error can and cannot do

- **Activation is controlled by the average error.** The predicted $A(d)$ differs from the true one by at most the mean absolute error (MAE), at every delay.
- **Pacing is not.** $P(d)$ counts beats above $d$. A beat 0.01 ms above a delay is moved below it by an error of 0.02 ms, changing $P$ by 0.5 percentage points however small the average error is.
- **When decisions are guaranteed to agree.** If the largest error is smaller than every beat's distance to every candidate delay, and the mean AV interval is not within the MAE of 175 ms, then D1 and D2 are guaranteed to agree.
- **Direction.** If an accurate surrogate *underestimates* the longest beat, it picks the delay one step shorter, which truly paces the beats above it: a worse choice. If it *overestimates*, it picks the delay one step longer, which by Fact 1 has exactly the same cost: a harmless difference.

### 9.3 The predictions hold in the data

| Prediction | Observed |
|---|---|
| Harmful choices by accurate surrogates are one step too short | all 1,163 suboptimal choices with MAE < 2 ms |
| Activation-limit breaches are smaller than the MAE | at most 0.65 ms for MAE < 1 ms; no breaches of the pacing limit |
| Shorter choices harmful, longer choices harmless | with MAE < 2 ms: 1,163 shorter choices, all consequential; 2,107 longer choices, 18 (0.85%) consequential |
| Risk depends on the distance of the longest beat to a grid point | for MAE < 1 ms: 6.96% (< 0.25 ms), 4.05% (0.25–0.5), 1.05% (0.5–1), 0.25% (1–2.5 ms) |

The 16% of patients whose longest beat lies within 0.5 ms of a grid point account for about three quarters of the accurate-but-consequential disagreements. (Measured with the general decision margin of Section 11 instead, 15% of patients have a margin below 0.5 ms and account for 84% of them.)

### 9.4 Why the population decision is robust

At long delays most patients pace nothing, so each patient's acceptability depends only on whether the mean AV interval is at most 175 ms, which does not depend on the delay. The probability curve is therefore flat there, at the share of such patients (0.879 = 1 − 0.121). A surrogate can move the location of the maximum along this plateau, but at almost no cost.

---

## 10. Dynamics and stiffness of the model

The uncoupled oscillator $\dot x = y$, $\dot y = -\alpha (x^2 - v^2) y - g(x)$, with $g(x) = x(x+1)(x+3)/3$ and $v = 0.2$, was analysed to understand the model's behaviour and the role of $\alpha$. This analysis used small single-oscillator calculations, not the experiment.

### 10.1 Equilibria and stability

| Rest point | Type | Meaning |
|---|---|---|
| $x = 0$ | unstable for every $\alpha > 0$ | the rhythm starts by itself at any damping; damping changes its shape and period but never stops it |
| $x = -1$ | saddle | separates the rhythm from the resting state |
| $x = -3$ | stable | a resting state: a large disturbance could stop the ventricle (a conduction failure, which the one-to-one test would detect) |

Near $x = 0$ the oscillator behaves exactly like the classical Van der Pol oscillator with $\mu = 0.04\,\alpha$.

### 10.2 Period in two limits

- **Small damping.** The oscillation is nearly an undamped swing whose size is fixed by an energy balance. This predicts a swing from $-0.459$ to $0.319$ and a period of **699.1 ms**, against 699.3 ms computed at $\alpha = 1$. This explains the heart rate of 85.7 beats per minute.
- **Large damping.** The oscillation becomes a relaxation oscillation with period $\approx 0.0764\,\alpha$ time units. With the classical $\alpha^{-1/3}$ correction, this is within 0.3% of the computed period at $\alpha = 200$ and 500.

How much slower the ventricle's own rhythm is than the atrium's decides whether it can follow the atrium one-to-one:

| $\alpha_V$ | 3 | 30 | 100 | 500 |
|---|---|---|---|---|
| Ventricle's own period vs. atrium | +0.1% | +12% | +69% | +485% |

This explains why all patients with $3 \le \alpha_V \le 30$ conducted one-to-one, while Version 4, with $\alpha_V$ up to 500, did not.

### 10.3 Stiffness

The stiffness index $S$ is the period multiplied by the largest Jacobian eigenvalue along the oscillation. It counts how many of the fastest local time scales fit into one beat.

| $\alpha$ | 3 | 10 | 30 | 100 | 500 |
|---|---|---|---|---|---|
| $S$ | 10.3 | 13.1 | 35.8 | 154 | 2,493 |

For large $\alpha$, $S \approx 0.0092\,\alpha^2$. The studied model ($3 \le \alpha_V \le 30$) is therefore **mildly stiff**.

The evaluation patients were split into thirds of the $\alpha_V$ range:

| $\alpha_V$ | $S$ | Median CPU time per patient | Consequential rate, MAE < 1 ms |
|---|---|---|---|
| 3–6.5 | 10–11 | 19.1 s | 1.56% |
| 6.5–14 | 11–18 | 21.6 s | 0.88% |
| 14–30 | 18–36 | 28.0 s | 1.17% |

Stiffness drives the **cost** of the full model (Spearman correlation between $\alpha_V$ and CPU time 0.98) but not the **decision fidelity** of the surrogate. Decision fidelity is governed by how close the output lies to a decision boundary.

---

## 11. Decision rules and decision margins

### 11.1 The decision margin

**Definition.** The *decision margin* of a full-model output is the largest amount by which every beat could change without changing the decision. Equivalently, it is the distance (in the largest-beat-error sense) from the output to the nearest output that the rule would treat differently: the distance to the decision boundary.

**What it implies.**
- **When a surrogate can change a decision.** Only if its largest error is larger than the margin.
- **Checking a prediction without the full model.** If a prediction's own margin exceeds a bound on the surrogate's error, the prediction's decision is the full model's decision. This needs only the prediction and the bound.
- **A formula for the baseline rule.** When the delay $d^+$ is acceptable, the margin of the preferred delay is $\min\{\text{distance of the longest beat to the nearest candidate delay},\ 175\ \text{ms} - \text{mean AV interval}\}$. "Round up the longest beat" (Section 9.1) is this special case.

**How it is computed** (`p32`):
1. **Bounds.** For a candidate radius $\varepsilon$, compute exact lower and upper bounds of $P(d)$ and $A(d)$ over all sequences whose beats lie within $\varepsilon$ of the output. Both are monotone in every beat, so the bounds come from shifting all beats down or up by $\varepsilon$. Cost differences between delays are bounded in the same way.
2. **Certificate.** The decision is *certified at radius $\varepsilon$* if these bounds leave only one possible decision.
3. **Margin.** The largest certified radius is found by bisection, to $10^{-4}$ ms.

The certificate is a sufficient condition, so the computed margin can only under-state the true one. For the baseline rule it matches the formula above to within $10^{-4}$ ms for all 878 ODE and 448 PDE evaluation patients to which the formula applies.

### 11.2 Six decision rules

| Rule | Change from the baseline |
|---|---|
| baseline | none (pacing ≤ 25%, activation ≤ 175 ms, pacing weight 0.5) |
| pacing limit 20% / 30% | pacing limit |
| activation limit 170 / 180 ms | activation limit |
| activation priority | pacing weight 0: the **shortest** acceptable delay. Its margin is set by the 51st-longest beat (where pacing crosses 25%), not the longest. It picks a different delay from the baseline for 630 of the 879 ODE patients with an acceptable delay. |

### 11.3 Results

**Consequential D2 disagreement by rule** (selected training sizes):

| Rule | ODE n = 8 | ODE n = 16 | ODE n = 64 | PDE n = 8 | PDE n = 16 | PDE n = 64 |
|---|---|---|---|---|---|---|
| baseline | 28.5% | 5.49% | 0.46% | 20.9% | 0.80% | 0.44% |
| pacing limit 20% | 28.5% | 5.49% | 0.46% | 20.9% | 0.80% | 0.44% |
| pacing limit 30% | 28.5% | 5.49% | 0.46% | 20.9% | 0.80% | 0.44% |
| activation limit 170 ms | 28.1% | 4.86% | 0.43% | 20.6% | 1.16% | 0.44% |
| activation limit 180 ms | 29.4% | 5.89% | 0.48% | 21.6% | 1.36% | 0.52% |
| activation priority | 43.5% | 9.78% | 0.80% | 27.2% | 8.56% | 0.28% |

- **Pacing limits.** They give the baseline rates because, whenever $d^+$ is acceptable, it paces nothing, so the pacing limit does not bind.

**Accurate predictions (MAE < 1 ms): consequential rate by decision margin of the full-model output**

| Rule | < 0.25 ms | 0.25–0.5 ms | 0.5–1 ms | 1–2.5 ms | > 2.5 ms |
|---|---|---|---|---|---|
| ODE, baseline | 8.54% | 4.48% | 1.16% | 0.02% | 0% |
| ODE, activation priority | 16.7% | 7.07% | 2.29% | < 0.01% | 0% |
| PDE, baseline | 10.5% | 6.72% | 0.90% | 0% | 0% |
| PDE, activation priority | 15.4% | 7.01% | 2.52% | 0% | 0% |

- **The same law for every rule and both models.** With margin ≥ 1 ms, at most 9 of more than 42,000 accurate ODE predictions per rule were consequential, and none of more than 10,000 PDE predictions.
- **What the rule changes.** The rule changes how many patients sit near a boundary, not what happens to them.

---

## 12. Certifying decisions

### 12.1 The procedure

For one trained surrogate (`p33`):
1. **Calibrate.** Run the full model for $n$ calibration patients not used in training, and record the surrogate's largest per-beat error for each.
2. **Bound.** For a risk level $\alpha$, the error bound $b_\alpha$ is the $\lceil (n+1)(1-\alpha) \rceil$-th smallest of these errors. This is a *split-conformal* bound: for a new patient drawn from the same population, the surrogate's largest error is at most $b_\alpha$ with probability at least $1-\alpha$. No assumption about the model or the surrogate is needed.
3. **Certify.** A new patient's surrogate decision is accepted if it is certified at radius $b_\alpha$ (Section 11.1). Otherwise the full model is run.

**Guarantee.** A certified decision can be wrong only if the bound fails for that patient, so the probability of a decision being certified **and** wrong is at most $\alpha$. This holds for any surrogate and any rule. It is an average over patients and calibration sets, and it assumes that new patients are drawn like the calibration patients.

### 12.2 Results (baseline rule, $\alpha = 0.05$)

"Wrong" counts every disagreement with the full model, harmful or not.

| Training patients | ODE bound | ODE coverage | ODE certified | ODE certified and wrong | PDE bound | PDE coverage | PDE certified | PDE certified and wrong |
|---|---|---|---|---|---|---|---|---|
| 8 | 41.0 ms | 95.7% | 1.6% | 0 of 7,000 | 31.0 ms | 95.7% | 10.8% | 0 of 2,500 |
| 16 | 8.62 ms | 94.7% | 17.8% | 0 of 7,000 | 7.25 ms | 95.6% | 36.9% | 0 of 2,500 |
| 32 | 3.72 ms | 94.8% | 28.3% | 1 of 7,000 | 3.27 ms | 95.2% | 50.8% | 3 of 2,500 |
| 48 | 1.19 ms | 94.6% | 68.3% | 7 of 7,000 | 2.24 ms | 96.0% | 63.9% | 2 of 2,500 |
| 64 | 0.60 ms | 94.4% | 83.0% | 10 of 7,000 | 0.74 ms | 95.7% | 85.1% | 1 of 2,500 |
| 128 | 0.14 ms | 94.5% | 96.0% | 0 of 7,000 | | | | |

(ODE: 10 GPs × 700 test patients per size; PDE: 5 GPs × 500.)

- **The guarantee held.** At $\alpha = 0.10$, coverage was 89.8–90.6% (ODE) and 89.2–91.1% (PDE). The certified-and-wrong rate never exceeded 0.19% at $\alpha = 0.05$ or 0.44% at $\alpha = 0.10$, far below $\alpha$. The activation-priority rule behaved the same way.
- **Rough surrogates are sent back, not trusted.** At $n = 8$, half of the ODE decisions are wrong, but only 1.6% are certified, and none of those is wrong.
- **Accurate surrogates are mostly certified.** At $n = 64$, 83–85% of decisions are certified, and the 15–17% sent back to the full model contain 85% (ODE) and 97% (PDE) of all wrong decisions.
- **The bound is conservative.** It is 4–13 times the mean MAE, because it bounds the worst beat of nearly the worst patient.

---

## 13. Results for the PDE model

| | ODE | PDE (81 points) |
|---|---|---|
| Evaluation patients; GPs; comparisons | 1,000; 80; 80,000 | 500; 35; 17,500 |
| Stiffness index (test patient); median CPU time per solve | 15; 21.8 s | 53,900; 23.4 s |
| Mean MAE at n = 16 / 32 / 64 | 0.92 / 0.34 / 0.050 ms | 0.90 / 0.32 / 0.066 ms |
| Mean RMSE at n = 16 / 32 / 64 | 0.99 / 0.37 / 0.058 ms | 0.94 / 0.35 / 0.070 ms |
| Consequential D2 at n = 16 / 32 / 64 | 5.5 / 2.3 / 0.46% | 0.80 / 2.1 / 0.44% |
| Consequential, MAE < 1 ms | 1.18% [0.91, 1.51] | 1.03% [0.58, 1.52] |
| ... margin < 0.25 ms | 8.5% | 10.5% |
| ... margin ≥ 1 ms | 7 of 43,596 | 0 of 10,482 |
| ... by third of the α_V range | 1.6 / 0.9 / 1.2% | 1.9 / 0.3 / 1.1% |
| Patients with margin < 0.5 ms; their share of consequential cases | 15%; 84% | 10%; 91% |
| With MAE < 2 ms: shorter choices consequential; longer choices consequential | 1,163 of 1,163; 18 of 2,107 | 231 of 231; 0 of 210 |
| D3: GPs choosing another robust delay; largest regret | 48 of 80; 0.001 | 3 of 35; 0.000 |

(Intervals: 95% two-way bootstrap over repetitions and patients.)

- **Population.**
  - Choice of delays: 49.0% of PDE patients find every delay acceptable, 40.6% face a restricted choice and 10.4% have none.
  - Mean AV interval: median 116 ms (5th–95th percentile 70.8–188.3 ms).
  - Conduction time along the fiber: median 28.6 ms (22.8–41.9 ms).
- **The PDE reproduces every ODE finding.** The GPs are as accurate, and the RMSE exceeds the MAE by less than 10%, so errors are spread over the beats.
- **Who is affected.** The 137 consequential accurate predictions involve 40 of the 500 patients. 134 of them are one step shorter than the full model's choice; the other three are two missed options and one choice 0.57 ms over the activation limit.
- **Not monotone with training size.** Between 16 and 48 training patients, the consequential rate is 0.8, 1.6, 2.1 and 1.5%, varying from 0 to 5% between repetitions. With sub-millisecond errors, the rate is set by whether the handful of patients with small margins happen to be mispredicted, which is why accuracy alone does not predict it.
- **Stiffness.** It grew about 3,500-fold from the ODE to the PDE without changing the accuracy or the rate of harmful decisions. Within the PDE there is no trend across the α_V range.

---

## 14. Limitations

- **Synthetic model and thresholds.** The model is phenomenological and the thresholds are synthetic. The reported rates depend on them; the mechanism depends only on the structure of the decisions.
- **One surrogate.** Only one surrogate family (GP with one kernel, two inputs) was studied, and only its posterior mean was used.
- **Later analyses.** For the ODE, the analyses of Sections 9, 11 and 12 were added after the main run, using the same output. For the PDE they were fixed in advance.
- **The PDE.**
  - It is one-dimensional, with one diffusion coefficient chosen by a pilot.
  - Its full model is defined on an 81-point grid whose remaining discretization error (about 0.5 ms or less) is itself of decision-relevant size.
  - Its full run has 5 repetitions, so rates by training size are imprecise.
- **Start-up.** For the most weakly damped patients ($\alpha_V < 5$), the 8 s discarded before recording do not remove the start-up completely: a 5% change of the initial values changes some of the first 20 recorded intervals by more than 1 ms (Section 7.9).
- **Certification.** The guarantee is an average over patients and calibration sets. It assumes new patients are drawn like the calibration patients, and the largest-error bound is conservative.
- **Cost.** Both full models are cheap enough to run for every patient, which is what makes the comparison possible. The practical case for surrogates is two- and three-dimensional tissue models with realistic ionic currents.

---

## 15. Reproducing the results

| What | How |
|---|---|
| Pilot study | `python p18_pilot_rate_variability.py` → `pilot_results/` |
| Small run | `python p25_run_experiment.py` → `paper1_v05_small_results/` |
| Full run | `python p25_run_experiment.py --full` → `paper1_v05_full_results/` |
| Figures and numbers (full write-up) | `python analysis/make_figures.py <full results> <pilot results> .` → `figures/`, `analysis/numbers.json` |
| Figures and numbers (main paper, including Section 10) | `python analysis/make_paper_figures.py <full results>` → `figures/`, `analysis/paper_numbers.json` |
| ODE rules, margins and certification | `python p36_ode_reanalysis.py <V05 full results> --out <folder>` → `ode_decision_analysis/` |
| PDE benchmark and full runs | `python p35_run_pde_experiment.py --nodes 81` and `... --nodes 81 --full` → `paper1_v06_pde_small_results_n81/`, `paper1_v06_pde_full_results_n81/` |
| PDE 41-point benchmark (failed mesh check) | `python p35_run_pde_experiment.py` → `paper1_v06_pde_small_results/` |
| Sensitivity to initial and boundary conditions | `python p38_ic_bc_sensitivity.py --pde ... --ode ...` (then `--full`) → `paper1_v06_ic_bc_sensitivity_*/`; table: `python analysis/make_icbc_tables.py ...` |
| Figures, tables and numbers of Version 06 | `python analysis/make_v06_figures.py --code . --ode ... --ode-rules ... --pde ... --pde-small41 ... --pde-small81 ...` → `figures/`, `analysis/v06_tables/`, `analysis/v06_numbers.json` |

- **Versions used:** Python 3.12.13, NumPy 2.5.0, SciPy 1.18.1 and scikit-learn 1.9.1.
- **Determinism:** every random element is seeded, so the results reproduce exactly with the same versions.
- **Where the outputs are:** the complete output of every run is in `/results` and is archived with the release on Zenodo.

---

## 16. Timeline

| Date (2026) | Step |
|---|---|
| 3–10 Nov | model, solver, events, AV intervals, sampling, GP and decision modules built and checked; first end-to-end run |
| 17–19 Nov | modular experiment with parallel simulation; two-objective decision rules (Version 3) |
| 20 Nov | Version 4 small run; diagnosis; pilot study; Version 5 design |
| 21 Nov | Version 5 small and full runs; experiment frozen |
| 22–29 Nov | explanatory analyses of the saved output; dynamics and stiffness analysis; manuscript |
| 30 Nov | Version 06: decision rules, margins and certification; ODE re-analysis; PDE code; 41-point benchmark (mesh check failed); 81-point benchmark and full run; experiment frozen |
| 30 Nov–1 Dec | Version 06 figures, tables and manuscript update |
| 7–8 Dec | sensitivity test of the initial and boundary conditions (advisor's request); supplement Section S10.3 |
