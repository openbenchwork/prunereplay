# PruneReplay methodology

This document records exactly what PruneReplay measured, how the replay and
selection rules are defined, and the known limitations. It describes the
v0.1.0 snapshot; all numeric results are in `reports/`.

## 1. Data

Source: Syne Tune `synetune/blackbox-repository` LCBench representation on
Hugging Face at revision `995af6f66f6036c038191cd9ee7e7ce844440922`:

`https://huggingface.co/datasets/synetune/blackbox-repository/resolve/995af6f66f6036c038191cd9ee7e7ce844440922/lcbench/<file>`

Six files are pinned by size and SHA-256 in `src/prunereplay/dataset.py`:

| File | Size (bytes) | SHA-256 |
|---|---:|---|
| `configspace.json` | 1,051 | `66d186…9654` |
| `fidelities_values.npy` | 528 | `d57242…6c307` |
| `fidelityspace.json` | 128 | `b8e08d…5ac6` |
| `hyperparameters.parquet` | 71,522 | `5df235…db1` |
| `metadata.json` | 751 | `2bbd2d…c505` |
| `objectives_evaluations.npy` | 98,000,128 | `fbbea3f237479c1ca59c6814230a34f65ce1697d25b2ba6e520fe5f6c6312f98` |

`objectives_evaluations.npy` has shape `(35 tasks, 2000 configs, 1 seed, 50
epochs, 7 objectives)`. Per `metadata.json`, columns are: `val_accuracy`,
`val_balanced_accuracy`, `val_cross_entropy`, `test_accuracy`,
`test_balanced_accuracy`, `test_cross_entropy`, `time`. `val_accuracy` is in
percentage points; `time` is cumulative elapsed training time in seconds at
each epoch.

Selected tasks (8): Australian, Fashion-MNIST, adult, credit-g, vehicle,
segment, phoneme, bank-marketing. For each task, all 2,000 curves were checked
for finite `val_accuracy` and finite, positive, non-decreasing cumulative
`time` across all 50 epochs; all were complete. Selection rule: take the first
256 complete curves in canonical configuration order (indices 0–255). This
yields 2,048 curves × 50 epochs = 102,400 observations. Raw data stays in
ignored `.runtime/lcbench_synetune/`; only summary/derived reports are checked
in.

## 2. Policy configurations

`src/prunereplay/policies.py` defines 24 policies before running the sweep:

- 1 `NopPruner` baseline;
- 8 `MedianPruner` configs varying `n_startup_trials` (5–20), `n_warmup_steps`
  (5–25), `interval_steps` (1–5) and `n_min_trials` (1–5);
- 8 `PercentilePruner` configs with percentiles 10–60 and varied startup,
  warmup, interval and minimum-trial settings;
- 7 `ThresholdPruner` configs with lower thresholds 20–60 on validation
  accuracy and varied warmup/interval settings.

All pruners are actual Optuna 5.1.0 objects (`optuna==5.1.0` pinned in
`pyproject.toml` and `uv.lock`).

## 3. Replay engine and direct Optuna oracle

`prunereplay.engine.replay_scenario` creates a fresh in-memory Optuna study
(`direction="maximize"`, deterministic `RandomSampler(seed=0)`, the policy's
pruner) and runs `study.optimize` sequentially over the ordered curves. For
each trial, epoch `e` (0-based, 0..49) reports `val_accuracy` with
`trial.report(value, e)` and immediately queries `trial.should_prune()`. On a
true decision it raises `optuna.TrialPruned()`; otherwise it returns the
recorded epoch-49 validation accuracy. This means pruning histories use
Optuna's own `TrialState` rules (in particular, `PercentilePruner`/
`MedianPruner` only consider `COMPLETE` trials when computing step statistics).

The direct oracle (`direct_oracle_replay`) deliberately uses a different API
path: `study.ask()`, `trial.report()`, `trial.should_prune()`, then
`study.tell(trial, state=PRUNED)` or `study.tell(trial, final_value)`. For S2,
400 independent scenarios (100 per pruner family, cycling configs within the
family) were generated deterministically: task cycles over the 8 tasks,
order seed uses orders 1–9, and each scenario evaluates 5–32 curves. Every
per-epoch pruning decision and structural outcome was compared:
281,947 decisions, 0 mismatches.

## 4. Metrics

For a scenario with ordered curves and stopping epoch counts `stop_i` (number
of epochs executed for trial `i`):

- **Full time**: `sum_i time[curve_i, 49]` (all trials trained 50 epochs).
- **Consumed time**: `sum_i time[curve_i, stop_i - 1]` (cumulative time at the
  last executed epoch; a trial pruned after reporting epoch `e` pays through
  epoch `e`).
- **Savings**: `1 - consumed_time / full_time`.
- **Baseline best**: maximum epoch-49 `val_accuracy` over all trials in the
  order (identical to the `NopPruner` best outcome).
- **Achieved best**: maximum epoch-49 `val_accuracy` among trials that
  completed without pruning under the policy.
- **Final validation-accuracy regret (pp)**: `max(0, baseline_best -
  achieved_best)`.

These are retrospective quantities over recorded curves: the pruned trials'
counterfactual final scores are available because the full curves were
recorded. That is exactly what makes offline replay possible, and why censored
histories without complete curves must be handled separately (Section 6).

## 5. Deterministic orders, sweep, and held-out selection

Each task has 10 trial orders. Order 0 is the canonical index order 0..255.
Orders 1–9 are permutations of 0..255 produced with Python's
`random.Random(seed).shuffle`, where `seed` is the first 8 bytes of
`SHA-256("prunereplay-order-v1|<task>|<order_id>")`. Each scenario report
includes an `order_digest` (SHA-256 of the comma-joined order).

S3 evaluates all 24 policies × 8 tasks × 10 orders = 1,920 scenarios. Each
scenario runs in an independent Optuna study, checkpointed atomically to one
JSON file under `.runtime/checkpoints/sweep/`. Re-running skips valid completed
checkpoints. `reports/sweep.json` records all 1,920 scenario summaries and a
canonical digest.

S4 fixes the selection rule in `prunereplay.analysis.validate_holdout`:

1. On **selection orders 0–4 only**, compute for every policy/task the median
   savings and median regret across the 5 orders.
2. Keep policies with median savings ≥ 15% and median regret ≤ 0.5 pp.
3. If any remain, select the one with the lowest selection median regret, with
   ties broken by higher selection median savings, then lexicographic config
   id.
4. Evaluate that selected config on **held-out orders 5–9**. The task
   qualifies iff held-out median savings ≥ 15% and held-out median regret
   ≤ 0.5 pp.

Orders 5–9 are not used for selection. `experiments/check_gate.py` recomputes
this validation from `reports/sweep.json` and verifies it matches
`reports/validation.json`.

The observed v0.1.0 result is 8/8 qualifying tasks:
Australian and Fashion-MNIST select `median_s5_w5` (held-out 74.1%/79.6%
savings, 0.000 pp regret); adult selects `pct40_s10_w10_n5` (48.5% savings,
0.380 pp regret); credit-g selects `pct25_s20_w5_i5` (66.2%, 0.000 pp);
vehicle selects `median_s5_w5` (82.1%, 0.000 pp); segment selects
`median_s5_w5` (82.0%, 0.000 pp); phoneme selects `pct10_s10_w10` (69.9%,
0.000 pp); bank-marketing selects `pct10_s10_w10` (74.7%, 0.000 pp).

## 6. Censoring and the read-only Optuna SQLite importer

The importer (`prunereplay.importer.import_optuna_sqlite`) opens an Optuna
SQLite file with SQLite's read-only URI (`mode=ro`). It reads
`studies`/`study_directions`, `trials`, `trial_values` and
`trial_intermediate_values`, ordered by trial number and step. It supports the
Optuna 5.1.0 schema (where direction is in `study_directions` and objective
values are in `trial_values`) and legacy columns if present.

Important nuance verified against Optuna 5.1.0: `trial_values` contains a row
even for `PRUNED` trials, but that value is the last intermediate value, not
the trial's counterfactual final objective. Therefore the importer sets
`final_value=None` and `censored=True` for any non-`COMPLETE` trial
(`PRUNED`/`RUNNING`/`FAIL`); only `COMPLETE` trials get finite final values.

`audit_study` flags a study as `lacks_complete_counterfactual_evidence=True`
if any trial is explicitly censored, has no final outcome, is pruned/running/
failed, is `COMPLETE` without a final value, or has a truncated history with
unknown state. Such a study gets only a `withheld_conditional_on_missing_
counterfactuals` recommendation with `unconditional=False` and `guarantee=None`.
No unconditional guarantee is ever issued for censored outcomes.

For S5, `generate_artificial_censored_studies` creates 100 deterministic
studies (8–16 trials each) from real LCBench curves; each study contains at
least one trial truncated to epochs 5–40 with no final outcome (state
`CENSORED`) plus a mix of complete trials. All 100 were flagged; 0
unconditional guarantees, 0 unqualified recommendations. `experiments/
check_gate.py` recounts this directly from the per-study details.

## 7. Reproducibility, resources, and evidence

- `experiments/build_reports.py` regenerates `reports/dataset.json`,
  `oracle.json`, `sweep.json`, `validation.json`, `censoring.json` without
  timestamps or host-specific fields; deterministic JSON serialization
  (`sort_keys=True`) and fixed seeds. `reports/findings.md` is rendered from
  those reports by `experiments/render_findings.py`. `reports/gate.json` is
  produced by `experiments/check_gate.py` from the reports.
- `experiments/check_gate.py` recomputes observed values from checked-in
  evidence rather than trusting top-level summary fields, and emits criteria
  `S1`–`S5`, kill criteria `K1`–`K4`, `all_success_passed`, `kill_triggered`,
  and `gate_passed`.
- Runtime on the development machine (4 workers, CPU): the 1,920-scenario
  sweep plus 400 oracle scenarios and report generation took about 72 s on
  first run (272 s CPU time); resuming with all checkpoints present took about
  6 s (dominated by recomputing the 400-scenario oracle). Peak memory is
  bounded by one 98 MB NumPy objective array plus per-worker Optuna studies.
- CI: an offline job runs lint/offline tests/gate freshness/package build; a
  live job restores a checksum-keyed cache of the pinned 98 MB asset (or
  downloads those six pinned URLs on a cache miss, verifying size/SHA),
  rebuilds all reports, checks `git diff --exit-code reports/`, runs live
  tests, and builds the package.

## 8. Threats to validity

- **Single recorded seed:** LCBench provides one run per configuration; replay
  cannot estimate run-to-run variance or seed sensitivity of pruning.
- **Recorded time:** savings use LCBench cumulative epoch time; pruning could
  change wall-clock overhead (e.g. contention) in a real campaign. Cumulative
  time at a stopping epoch is the best recorded proxy.
- **Discrete accuracy ties:** many LCBench configs share identical top
  validation accuracy, so median regret 0 does not mean the pruned set could
  never contain a unique best trial; baseline best minus completed best can be
  zero because another completed trial ties the winner.
- **Task/curve scope:** only 8 of 35 tasks and the first 256 canonical
  configurations per task are evaluated; results may differ for other tasks,
  subtasks, or configurations, and the fixed orders are not draws from a
  randomized campaign distribution.
- **Threshold scale:** ThresholdPruner absolute thresholds were chosen on the
  0–100 validation-accuracy scale across heterogeneous tasks; they behave
  conservatively on these tasks and are not recommended as universal values.
- **Artificial censoring:** the 100 S5 studies are synthetic truncations of
  real curves; they test the abstention logic and artifact handling, not the
  frequency of censoring in real Optuna databases.
- **Prior art:** Syne Tune already offers HPO simulation/benchmark tools and
  Optuna provides the pruners replayed here. No claim of novel pruning theory
  is made; the contribution is the constrained retrospective audit workflow
  with explicit censoring and held-out order validation.
