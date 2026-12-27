# PruneReplay

Replay real Optuna pruning policies (`MedianPruner`, `PercentilePruner`,
`ThresholdPruner`, `NopPruner`) over recorded LCBench learning curves and
Optuna SQLite studies. PruneReplay measures how much measured training time a
policy saves against the final-validation-accuracy regret it causes, recommends
policies constrained by an explicit regret budget on held-out trial orders, and
explicitly flags censored histories where counterfactual outcomes are unknown.

No model training is performed and no model weights are downloaded. The
experiment replays recorded scalar curves on CPU.

## Pre-registered gate result

`GATE.md` was copied verbatim from the batch-07 pre-registered gate before
implementation. The gate check passed and is recorded in `reports/gate.json`:

| Criterion | Observed | Threshold | Passed |
|---|---|---|---|
| S1 LCBench import | 8 tasks, 2,048 curves, 102,400 observations, 50 epochs, all complete, 6/6 SHA-256 verified | curves==2048, observations==102400, tasks==8 | yes |
| S2 direct Optuna oracle | 400 scenarios (100 per pruner), 281,947 decisions compared, 0 decision mismatches, 0 structural mismatches, Optuna 5.1.0 | decision_mismatches==0 | yes |
| S3 sweep | 1,920 complete scenarios (24 policies × 8 tasks × 10 orders), missing=0 | scenarios==1920, missing==0 | yes |
| S4 held-out savings/regret | 8/8 tasks qualify (selection on orders 0-4, validation on orders 5-9) | >=4 of 8 | yes |
| S5 censoring | 100/100 artificial censored studies flagged, 0 unconditional guarantees, 0 unqualified recommendations | flagged==100, 0 unconditional | yes |

All kill criteria (`K1`–`K4`) are untriggered. See `reports/gate.json`,
`reports/findings.md`, and `docs/methodology.md` for details.

## Snapshot findings

- Across the 1,920 scenario reports, mean savings for the 16 relative
  median/percentile configs ranged from 28.0% to 70.9% of measured cumulative
  training time. The aggressive `median_s5_w5` config saved 66.7% on average
  but incurred mean regret 0.166 pp (max 1.37 pp), showing why an
  unconstrained default is risky.
- The held-out selection rule picked a qualifying policy on all 8 tasks.
  Examples: Australian (`median_s5_w5`) held-out median savings 74.1% with
  0.000 pp regret; Fashion-MNIST 79.6% / 0.000 pp; adult
  (`pct40_s10_w10_n5`) 48.5% / 0.380 pp; bank-marketing
  (`pct10_s10_w10`) 74.7% / 0.000 pp. Selection used only orders 0–4.
- `ThresholdPruner` configs on absolute validation-accuracy thresholds saved
  14.9% on average (median 5.7%) across the 7 configs; relative
  median/percentile policies delivered most of the savings.
- Every one of the 100 artificially censored studies was flagged as lacking
  complete counterfactual evidence and received only a withheld/conditional
  recommendation. Real Optuna SQLite `PRUNED` trials are likewise treated as
  censored: Optuna stores the last intermediate value in `trial_values`, which
  is not a counterfactual final objective.

Full tables and caveats: `reports/findings.md`.

## Quick start

Requires Linux, Python >=3.12,<3.14 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
uv run pytest -m "not live"          # offline unit/integration tests
uv run ruff check .
uv run prunereplay version
uv run prunereplay policies
```

To run live replay over the real LCBench curves, download and verify the pinned
SyneTune assets (~98 MB, cached under ignored `.runtime/lcbench_synetune`):

```bash
uv run python experiments/fetch_lcbench.py
uv run prunereplay replay-lcbench --task Australian --config median_s5_w5 --order-id 0
uv run pytest -m live
```

Regenerate all checked-in reports and the gate decision deterministically:

```bash
uv run python experiments/build_reports.py --download --workers 4
uv run python experiments/check_gate.py
uv run python experiments/render_findings.py
```

The 1,920 sweep scenarios are checkpointed one JSON file at a time under
`.runtime/checkpoints/sweep` with atomic replacement, so an interrupted run
resumes without repeating finished scenarios. Reports contain no wall-clock
timestamps and are byte-for-byte reproducible.

## CLI

```text
prunereplay version
prunereplay policies [--json]
prunereplay replay-lcbench [--task TASK] [--config CONFIG] [--order-id N] [--download]
prunereplay import-study PATH [--json]     # read-only Optuna SQLite importer
prunereplay audit-study PATH [--json]      # censoring audit + recommendation
```

Example: audit a real Optuna SQLite study without modifying it:

```bash
uv run prunereplay import-study path/to/optuna.db --json
uv run prunereplay audit-study path/to/optuna.db --json
```

For a real Optuna 5.1.0 SQLite file, `PRUNED` trials are imported with
`censored=True` and no final value, so `audit-study` flags the study and
withholds any unconditional recommendation.

## Python API

```python
from pathlib import Path

from prunereplay.audit import StudyRecord, TrialRecord, audit_study
from prunereplay.dataset import load_selected_dataset
from prunereplay.engine import deterministic_order, replay_scenario
from prunereplay.policies import POLICY_BY_ID

dataset = load_selected_dataset(Path(".runtime/lcbench_synetune"))
item = dataset.data["Australian"]
order = deterministic_order("Australian", 0, item.curves.shape[0])
result = replay_scenario(
    item.curves,
    item.times,
    POLICY_BY_ID["median_s5_w5"],
    task="Australian",
    order_id=0,
    order=order,
)
print(result.to_scenario_report())

study = StudyRecord(
    study_id="demo",
    trials=(TrialRecord("t0", (1.0, 2.0, 3.0), None, state="PRUNED", censored=True),),
)
print(audit_study(study)["recommendation"])
# {'status': 'withheld_conditional_on_missing_counterfactuals', 'unconditional': False, ...}
```

## Pinned data and asset policy

The dataset is the [Syne Tune `blackbox-repository`](https://huggingface.co/datasets/synetune/blackbox-repository/tree/995af6f66f6036c038191cd9ee7e7ce844440922/lcbench)
LCBench representation at revision
`995af6f66f6036c038191cd9ee7e7ce844440922`. Six files are pinned by URL, byte
size and SHA-256 in `src/prunereplay/dataset.py`; the 98,000,128-byte
`objectives_evaluations.npy` has SHA-256
`fbbea3f237479c1ca59c6814230a34f65ce1697d25b2ba6e520fe5f6c6312f98`. Downloads
are bounded to these six URLs, written atomically, and rejected on any size or
SHA mismatch. Raw assets live only in ignored `.runtime/` and are never
committed. Upstream data retains its own license/terms.

CI has two jobs:

- **offline**: no network beyond dependency install; runs ruff, offline tests,
  regenerates `reports/gate.json` and verifies freshness with
  `git diff --exit-code reports/gate.json`.
- **live**: restores a GitHub Actions cache of `.runtime/lcbench_synetune`
  keyed by the dataset revision/checksum (bounded ~98 MB download on a cache
  miss, always SHA-verified), reruns `build_reports.py`, `check_gate.py`,
  `render_findings.py`, verifies `git diff --exit-code reports/`, runs the live
  tests and `uv build`.

## Scope, prior art, and limitations

- **Run:** import of 8 named LCBench tasks × 256 complete 50-epoch curves;
  400 independent replay/oracle scenarios; 1,920 policy/task/order scenario
  reports; held-out validation; 100 artificially censored study audits.
- **Not run:** no model training, no weight downloads, no GPU, no paid/hosted
  APIs, no live Optuna campaigns, and no coverage claim for the other 27
  LCBench tasks or the single propagated seed.
- LCBench has one recorded seed per configuration and cumulative epoch times;
  replay approximates saved training time from those recorded times and does
  not model wall-clock contention or other pruning side effects.
- Regret uses the best final validation accuracy among the same 256 curves.
  Accuracy values are discrete, so zero regret can reflect a tie with another
  surviving trial.
- `MedianPruner`/`PercentilePruner` histories only include `COMPLETE` trials in
  Optuna 5.1.0; pruned trials do not contribute to later thresholds. Replay
  uses actual Optuna trial lifecycles to preserve this behavior.
- Prior art: Syne Tune already provides HPO simulation/benchmark
  infrastructure; Optuna provides the real pruners, `MedianPruner` history and
  related discussions (Optuna #2441 on differing trial lengths, #1447 on noisy
  objectives). PruneReplay's differentiation is the Optuna-native retrospective
  policy audit, deterministic order sensitivity, held-out constrained
  recommendation, read-only SQLite study importer, and explicit censoring
  abstention — not a new pruning algorithm.

## Repository layout

```text
GATE.md                    pre-registered gate (verbatim, unweakened)
src/prunereplay/           dataset, policies, replay engine, analysis, audit, importer, CLI
experiments/               fetch_lcbench, build_reports, check_gate, render_findings
reports/                   checked-in JSON evidence, gate.json, findings.md
tests/                     offline unit/integration tests + live tests (marker: live)
docs/methodology.md        detailed methodology and definitions
```

## License

Apache-2.0 for original code and reports. See `LICENSE`. Upstream LCBench /
Syne Tune data is downloaded separately at the pinned revision and retains its
own terms.
