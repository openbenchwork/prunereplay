# PruneReplay findings (v0.1.0)

All numbers below are computed from the checked-in reports in `reports/` by `experiments/render_findings.py`. The experiment is offline replay over recorded LCBench curves; no model was trained and no weights were downloaded.

## Gate result

`reports/gate.json`: `gate_passed=true`, `all_success_passed=true`, `kill_triggered=false`.

| Criterion | Passed | Observed summary |
|---|---|---|
| S1 | true | tasks=8, curves=2048, observations=102400, complete=True, manifest_verified=True |
| S2 | true | scenarios=400, decisions=281947, decision_mismatches=0, structural_mismatches=0 |
| S3 | true | scenarios=1920, missing=0, policies=24, tasks=8 |
| S4 | true | qualifying_tasks=8/8 |
| S5 | true | studies=100, flagged=100, unconditional_guarantees=0 |

Kill criteria:

- K1 triggered=false — Any mismatch with the direct Optuna decision oracle.
- K2 triggered=false — Fewer than 4 of 8 tasks have a qualifying policy on held-out orders.
- K3 triggered=false — Incomplete LCBench dataset coverage (or unverified assets).
- K4 triggered=false — Any unconditional recommendation based on censored outcomes.

## Dataset imported (S1)

Source: SyneTune `synetune/blackbox-repository` at revision `995af6f66f6036c038191cd9ee7e7ce844440922`, all six files SHA-256 verified. Imported 8 tasks x 256 complete curves x 50 epochs = 2048 curves, 102400 observations.

| Task | Curves | Epochs | Full 50-epoch time range (s) | Best final val acc (%) |
|---|---:|---:|---:|---:|
| Australian | 256 | 50 | 36.4-509.2 | 90.85 |
| Fashion-MNIST | 256 | 50 | 190.3-3335.0 | 89.28 |
| adult | 256 | 50 | 73.6-3311.1 | 82.12 |
| credit-g | 256 | 50 | 36.9-497.2 | 73.87 |
| vehicle | 256 | 50 | 39.4-508.2 | 76.60 |
| segment | 256 | 50 | 40.7-517.2 | 86.11 |
| phoneme | 256 | 50 | 43.0-510.0 | 79.41 |
| bank-marketing | 256 | 50 | 72.0-3226.0 | 88.61 |

Selection used the first 256 complete curves in canonical LCBench configuration order per task; all 2,000 recorded curves per task were finite, positive-time and monotonically timed.

## Optuna decision oracle (S2)

400 independent sequential scenarios (281947 per-epoch pruning decisions) were replayed through the engine and compared with a separate direct Optuna 5.1.0 `Study.ask`/`Trial.report`/`should_prune`/`Study.tell` oracle: 0 decision mismatches and 0 structural mismatches (pinned Optuna 5.1.0).

| Pruner family | Scenarios | Decisions compared | Mismatches |
|---|---:|---:|---:|
| MedianPruner | 100 | 67866 | 0 |
| PercentilePruner | 100 | 65654 | 0 |
| ThresholdPruner | 100 | 70927 | 0 |
| NopPruner | 100 | 77500 | 0 |

## Sweep and held-out validation (S3, S4)

The sweep produced 1920 complete scenario reports (24 policies x 8 tasks x 10 orders; missing=0). For each task, policy selection used only orders 0-4 (median savings >= 15%, median regret <= 0.5 pp, lowest median regret wins). The selected policy was then evaluated on held-out orders 5-9.

| Task | Selected policy | Selection med. savings | Selection med. regret (pp) | Held-out med. savings | Held-out med. regret (pp) | Qualifies |
|---|---|---:|---:|---:|---:|---|
| Australian | median_s5_w5 | 74.8% | 0.000 | 74.1% | 0.000 | true |
| Fashion-MNIST | median_s5_w5 | 82.2% | 0.000 | 79.6% | 0.000 | true |
| adult | pct40_s10_w10_n5 | 42.4% | 0.000 | 48.5% | 0.380 | true |
| bank-marketing | pct10_s10_w10 | 75.3% | 0.000 | 74.7% | 0.000 | true |
| credit-g | pct25_s20_w5_i5 | 67.0% | 0.000 | 66.2% | 0.000 | true |
| phoneme | pct10_s10_w10 | 66.6% | 0.000 | 69.9% | 0.000 | true |
| segment | median_s5_w5 | 79.9% | 0.000 | 82.0% | 0.000 | true |
| vehicle | median_s5_w5 | 82.2% | 0.000 | 82.1% | 0.000 | true |

Qualifying tasks: 8/8.

### Policy-family behavior across all 1,920 scenarios

| Pruner family | Configs | Mean savings | Mean regret (pp) | Max regret (pp) |
|---|---:|---:|---:|---:|
| MedianPruner | 8 | 49.4% | 0.041 | 1.370 |
| PercentilePruner | 8 | 56.5% | 0.054 | 1.370 |
| ThresholdPruner | 7 | 14.9% | 0.000 | 0.000 |
| NopPruner | 1 | 0.0% | 0.000 | 0.000 |

Trade-off observed: the low-warmup median config `median_s5_w5` saved 66.7% of measured time on average across all tasks/orders but had mean regret 0.166 pp and max regret 1.370 pp. The validated per-task selections above stay within the pre-registered 0.5 pp held-out regret budget.

Absolute validation-accuracy thresholds transferred poorly across tasks: the 7 ThresholdPruner configs saved 14.9% on average with mean regret 0.000 pp (zero regret because none of the eventual best trials fell below the tested thresholds early), so relative/percentile policies delivered most of the savings.

## Censored studies (S5)

100 deterministic artificially censored studies were audited: 100 flagged as lacking complete counterfactual evidence, 0 unconditional guarantees and 0 unconditional recommendations for censored studies. Each study had 8-16 trials and 1-10 censored trials (mean 4.9). Censored studies receive only a withheld/conditional recommendation explaining the missing counterfactuals.

## What was and was not run

- Run: SHA-verified import of the pinned 98,000,128-byte SyneTune LCBench objective array; 400 direct Optuna 5.1.0 oracle scenarios; 1,920 replay scenarios across 24 configs, 8 tasks and 10 orders; 8-task held-out validation; 100 artificially censored study audits.
- Not run: no model training, no weight downloads, no GPU, no hosted/paid APIs, no live Optuna optimization campaigns, no claim about the other 27 LCBench tasks or the one omitted seed (propagated curves cover one seed per configuration).

## Limitations and prior-art status

- LCBench curves are recorded for one seed and 50 epochs. Replay assumes the recorded cumulative epoch times are the time a pruned policy would pay; it cannot model wall-clock changes from pruning (e.g. memory contention).
- Regret is measured against the best final validation accuracy among the same 256 curves. Discrete accuracy values create ties, so zero regret can reflect another surviving trial reaching the same top accuracy.
- Syne Tune already provides HPO simulation/benchmark infrastructure, and Optuna provides the real pruner implementations replayed here. PruneReplay's differentiation is the Optuna-native retrospective audit, order sensitivity, held-out constrained recommendation, read-only Optuna SQLite importer and explicit censoring abstention, not a new pruning algorithm.
- Artificial censoring is synthetic truncation of real curves; imported Optuna PRUNED trials are also treated as censored because their stored objective value is the last intermediate value, not a counterfactual final outcome.
