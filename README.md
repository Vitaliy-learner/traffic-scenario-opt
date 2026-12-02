# Staged vs. Unified Traffic Signal Optimization via Bayesian Optimization

![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)
![Simulator: SUMO](https://img.shields.io/badge/simulator-SUMO-green.svg)
![Status: Research](https://img.shields.io/badge/Status-Research-orange)

*Sequential, pattern-conditioned signal timing consistently outperforms a single fixed plan, replicated across three independently reordered 20-hour traffic scenarios.*

---

## Abstract

Fixed-time traffic signal plans are typically tuned once for an "average" traffic condition, which is a poor fit for demand that varies sharply over the course of a day (morning peak, evening peak, event traffic, background flow). This project asks a narrow, testable question: if a signal plan is allowed to change with the type of traffic pattern currently on the network, rather than staying fixed for 20 hours straight, how much of the potential CO2 reduction from optimization is actually attributable to that adaptivity, as opposed to simply running a better global optimizer for longer?

We answer this by holding the optimizer, the search budget, and the network fixed, and varying only whether the signal plan is a single vector (**unified**) or five vectors switched by pattern type (**staged**). Both are found with the same Bayesian Optimization procedure, on the same simulated network, under the same deterministic conditions. The comparison is then repeated on three independent chronological reorderings of the same demand to check that the result is not an artifact of one particular sequence of events.

## Motivation

Traffic-related CO2 emissions are highly sensitive to stop-and-go driving induced by poor signal coordination. Two common approaches exist in practice: static fixed-time plans (cheap, predictable, but blind to real-time or even time-of-day conditions), and actuated/adaptive control (responsive, but harder to deploy on infrastructure that lacks the required detector hardware). This work sits between the two: it keeps the deployment simplicity of a fixed-time plan (a small finite set of static plans, switched on a schedule) while recovering some of the benefit of adapting to traffic type.

> **Key finding.** The staged strategy is not a marginal refinement of the unified one: it reduces CO2 by an additional 0.4-0.5 percentage points beyond unified alone, and the direction of the effect replicates identically across three independent chronological orderings of the same 17-segment demand set - evidence that the gain comes from pattern-conditioning itself, not from overfitting a particular sequence.

We optimize traffic-light phase durations in a microscopic SUMO simulation to minimize total CO2 emissions, and compare two control strategies:

- **Unified** - one static phase-duration vector for the entire 20-hour horizon.
- **Staged** - five phase-duration vectors, one per traffic-pattern type (`morning`, `evening`, `grechani`, `mixed`, `random`), switched at runtime via TraCI as the demand pattern changes.

---

## Table of Contents

- [Methodology](#methodology)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Baselines](#baselines)
- [Reproducibility Notes](#reproducibility-notes)
- [Limitations](#limitations)
- [Citation](#citation)

---

## Methodology

**Network and search space.** The simulated network has 10 signalized intersections; only the even-indexed ("green") phases of each are tunable. This gives a 21-dimensional integer parameter vector, with every component constrained to the interval [20, 90] seconds in steps of 5. All other network and demand parameters are held fixed and deterministic across runs, so that any difference in outcome is attributable to the signal plan alone.

**Objective.** For a phase configuration applied over a 20-hour SUMO run, the objective is the total CO2 mass emitted, aggregated from per-vehicle `tripinfo` output:

$$ E(\theta) = \sum_{v \in V} \text{CO2}_{\text{abs}}(v \mid \theta) $$

Both strategies minimize $E$ via Bayesian Optimization (Optuna, Tree-structured Parzen Estimator), 1000 trials per search, with early stopping on relative-improvement stagnation and every simulated trial cached to avoid re-running duplicate parameter combinations.

**Unified strategy.** A single configuration is optimized against the full 20-hour trajectory:

$$ \theta^{\star}_{\text{unified}} = \arg\min_{\theta} E(\theta) $$

**Staged strategy.** The 20-hour horizon is partitioned into 17 segments belonging to 5 pattern types, $\mathcal{P} = \{\text{morning}, \text{evening}, \text{grechani}, \text{mixed}, \text{random}\}$. Each type's configuration is optimized **sequentially**, with all previously tuned types held fixed at their current best and untuned types held at a shared baseline configuration:

$$ \theta^{\star}_{p} = \arg\min_{\theta} E\big(\theta^{\star}_{1}, \dots, \theta^{\star}_{p-1}, \theta, \theta_{\text{base}}, \dots\big), \qquad p \in \mathcal{P} $$

in the fixed order `morning -> evening -> grechani -> mixed -> random`. A stage's result is only kept if it improves on the running best for that type; otherwise the type falls back to the shared baseline. During simulation, the active phase configuration is switched between types via TraCI mid-run, at the scheduled transition times, rather than being fixed for the whole simulation.

**Replication across scenarios.** The same 17-segment demand set is re-ordered into three independent chronological schedules (Scenario 1, 2, 3). Because congestion depends on how demand interacts with a fixed signal plan over time, each scenario produces its own unoptimized baseline CO2 level; every percentage reported below is computed relative to that scenario's own baseline, not a shared one.

**Significance test.** For Scenario 1, both final configurations are re-simulated once and each vehicle's CO2 is assigned to one of the 17 segments by its departure time, giving 17 paired observations (unified CO2 vs. staged CO2 in the same segment). A paired t-test and a Wilcoxon signed-rank test are used to check that the staged advantage holds up as a consistent within-run pattern, not only as a difference between two aggregate totals.

---

## Repository Structure

```
scenarios/
  scenario1/            OSM-derived network + SUMO config, Scenario 1
  scenario2/             ...                                Scenario 2
  scenario3/             ...                                Scenario 3
sumo_runner.py          Base engine: network I/O, tripinfo parsing, unified run
run_full_scenario.py    Runs a full scenario, switching phases at runtime via TraCI (SCHEDULES[1..3])
bayes_opt.py            BO search - unified strategy
bayes_opt_staged.py     BO search - one staged-pipeline stage at a time
bayes_opt_actuated.py   BO search over an adaptive (min/max duration) regime
run_baselines.py        Non-BO control runs (fixed-plan, actuated defaults)
run_adaptive_baselines.py  Adaptive control runs via TraCI (Max-Pressure, SOTL-request)
paired_segment_test.py  Paired t-test / Wilcoxon over the 17 scenario segments
hourly_and_segment_test.py  Batch re-simulation + per-segment / per-hour aggregation
make_charts.py          Figure generation
```

Intermediate artifacts (BO trial histories, best-phase JSON, per-segment/per-hour aggregates, the results write-up) are versioned separately and are not part of this repository.

## Installation

Requirements:

- Python 3.10+
- [SUMO](https://sumo.dlr.de/) with the `libsumo` Python bindings on `PYTHONPATH`
- `optuna`, `scipy`, `matplotlib`

```bash
pip install optuna scipy matplotlib
```

`libsumo` ships with a standard SUMO installation; make sure SUMO's `tools/` directory (which contains the `libsumo` package) is importable, either via `PYTHONPATH` or by running from an environment where `SUMO_HOME` is set up correctly.

Set `LIBSUMO_AS_TRACI=1` before running anything - otherwise `import libsumo as traci` silently falls back to the slower TraCI client, and simulation runs take noticeably longer:

```bash
set LIBSUMO_AS_TRACI=1
```

## Usage

```bash
python bayes_opt.py            # unified search (edit SCENARIO / SEED_NO in the file)
python bayes_opt_staged.py     # one staged-pipeline stage (edit SCENARIO / OPTIMIZE_STAGE)
python run_baselines.py both --scenario 1   # fixed-plan and actuated control runs
python run_adaptive_baselines.py both --scenario 1   # Max-Pressure and SOTL control runs
python paired_segment_test.py  # paired significance test, Scenario 1
```

`bayes_opt_staged.py` must be run once per stage, in order (`morning -> evening -> grechani -> all -> random`), changing `OPTIMIZE_STAGE` between runs; each run reads the best phases found so far from `best_phases_staged_scenario{N}.json` and only overwrites a stage's entry if the new result improves on it.

## Results

| Scenario | Baseline (mg CO2) | Unified | Staged | Diff (staged vs. unified) | Staged's relative gain over unified |
|---|---|---|---|---|---|
| 1 | 68,829,384,874 | 67,173,875,588 (-2.41%) | 66,833,148,849 (-2.90%) | -0.51% | +20.6% |
| 2 | 69,171,282,592 | 67,541,198,904 (-2.36%) | 67,264,915,111 (-2.76%) | -0.41% | +16.9% |
| 3 | 69,172,396,702 | 67,552,637,180 (-2.34%) | 67,224,847,203 (-2.82%) | -0.49% | +20.2% |

*"Diff"* is the direct CO2 change from switching unified to staged, relative to the unified total. *"Relative gain"* is how much larger staged's own percentage improvement over baseline is compared to unified's improvement over the same baseline - i.e. staged is not just slightly better, it is roughly a fifth more effective at cutting emissions than unified alone, consistently across all three scenarios.

The staged configuration is consistently better than unified across all three independently ordered scenarios (mean diff = -0.47%). Paired test on the 17 segments of Scenario 1: t(16) = -2.970, p = 0.0090; Wilcoxon W = 22.0, p = 0.0079; Cohen's dz = -0.72 (a medium-to-large paired effect size).

The staged advantage is not uniform across pattern types: in Scenario 1, 5 of the 17 segments (mostly `morning` and some `grechani` segments) show a small regression under staged (+0.04% to +0.41%), while the majority of segments - particularly `evening` and `random` - show a larger improvement (up to -1.51%). The net gain is therefore concentrated in specific pattern types rather than spread evenly.

## Baselines

Additional control conditions are included for context, though they are not the focus of this repository:

- **Fixed-plan** (`run_baselines.py fixed`) - the original OSM-derived phase durations, applied with no adaptation whatsoever, for the whole scenario.
- **Actuated** (`run_baselines.py actuated`) - the same durations used as SUMO's standard gap-based actuated control target, with `minDur=20` / `maxDur=90`, letting the controller stretch or shorten each phase based on real-time detector occupancy.
- **Max-Pressure** (`run_adaptive_baselines.py maxpressure`) - phase selection via TraCI: every 5 s after a 20 s minimum green, each signal switches to the green phase with the largest pressure (vehicles on the incoming minus the outgoing lanes of its movements) if it exceeds the pressure of the current phase; green is ended after 90 s at the latest. The original intermediate phases are kept.
- **SOTL-request** (`run_adaptive_baselines.py sotl`) - self-organizing control via TraCI: during green, a counter accumulates the vehicles within 80 m of the stop line on the red approaches; after a 20 s minimum green the signal advances to the next phase of its cycle when the counter reaches 50 veh·s, or after 90 s. SUMO's built-in `sotl_*` programs are not used because they require phase annotations that the OSM-derived network does not provide.
- **BO-tuned actuated** (`bayes_opt_actuated.py`) - a separate experiment that lets Bayesian Optimization search the actuated `minDur`/`maxDur` bounds directly (42 parameters), to see whether BO can improve on the untouched actuated defaults.

These are useful as external reference points for how far a fixed-time BO plan is from a genuinely adaptive controller, but the primary comparison this repository is built to support is unified vs. staged, both under the same fixed-duration regime.
