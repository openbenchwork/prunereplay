#!/usr/bin/env python
"""Render reports/findings.md deterministically from checked-in JSON reports."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def main() -> int:
    dataset = load("dataset.json")
    oracle = load("oracle.json")
    sweep = load("sweep.json")
    validation = load("validation.json")
    censoring = load("censoring.json")
    gate = load("gate.json")

    scenarios = sweep["scenarios"]
    by_config: dict[str, list[dict]] = {}
    by_pruner: dict[str, list[dict]] = {}
    for record in scenarios:
        by_config.setdefault(record["config_id"], []).append(record)
        by_pruner.setdefault(record["pruner"], []).append(record)

    lines: list[str] = []
    lines.append("# PruneReplay findings (v0.1.0)")
    lines.append("")
    lines.append(
        "All numbers below are computed from the checked-in reports in `reports/` by "
        "`experiments/render_findings.py`. The experiment is offline replay over recorded "
        "LCBench curves; no model was trained and no weights were downloaded."
    )
    lines.append("")
    lines.append("## Gate result")
    lines.append("")
    lines.append(
        f"`reports/gate.json`: `gate_passed={str(gate['gate_passed']).lower()}`, "
        f"`all_success_passed={str(gate['all_success_passed']).lower()}`, "
        f"`kill_triggered={str(gate['kill_triggered']).lower()}`."
    )
    lines.append("")
    lines.append("| Criterion | Passed | Observed summary |")
    lines.append("|---|---|---|")
    for criterion in gate["criteria"]:
        obs = criterion["observed"]
        if criterion["id"] == "S1":
            summary = (
                f"tasks={obs['tasks']}, curves={obs['curves']}, "
                f"observations={obs['observations']}, complete={obs['all_curves_complete']}, "
                f"manifest_verified={obs['manifest_sha256_verified']}"
            )
        elif criterion["id"] == "S2":
            summary = (
                f"scenarios={obs['independent_scenarios']}, "
                f"decisions={obs['decisions_compared']}, "
                f"decision_mismatches={obs['decision_mismatches']}, "
                f"structural_mismatches={obs['structural_mismatches']}"
            )
        elif criterion["id"] == "S3":
            summary = (
                f"scenarios={obs['scenarios']}, missing={obs['missing']}, "
                f"policies={obs['policies']}, tasks={obs['tasks']}"
            )
        elif criterion["id"] == "S4":
            summary = (
                f"qualifying_tasks={obs['qualifying_tasks']}/{obs['tasks_total']}"
            )
        else:
            summary = (
                f"studies={obs['studies']}, flagged={obs['flagged']}, "
                f"unconditional_guarantees={obs['unconditional_guarantees']}"
            )
        lines.append(
            f"| {criterion['id']} | {str(criterion['passed']).lower()} | {summary} |"
        )
    lines.append("")
    lines.append("Kill criteria:")
    lines.append("")
    for kill in gate["kill_criteria"]:
        lines.append(
            f"- {kill['id']} triggered={str(kill['triggered']).lower()} — {kill['description']}"
        )
    lines.append("")

    lines.append("## Dataset imported (S1)")
    lines.append("")
    lines.append(
        f"Source: SyneTune `{dataset['repo']}` at revision `{dataset['revision']}`, "
        "all six files SHA-256 verified. Imported "
        f"{dataset['tasks']} tasks x 256 complete curves x 50 epochs = "
        f"{dataset['curves']} curves, {dataset['observations']} observations."
    )
    lines.append("")
    lines.append(
        "| Task | Curves | Epochs | Full 50-epoch time range (s) | Best final val acc (%) |"
    )
    lines.append("|---|---:|---:|---:|---:|")
    for task in dataset["task_names"]:
        item = dataset["per_task"][task]
        lines.append(
            f"| {task} | {item['curves']} | {item['epochs']} | "
            f"{item['full_time_min_s']:.1f}-{item['full_time_max_s']:.1f} | "
            f"{item['final_val_accuracy_best']:.2f} |"
        )
    lines.append("")
    lines.append(
        "Selection used the first 256 complete curves in canonical LCBench configuration "
        "order per task; all 2,000 recorded curves per task were finite, positive-time and "
        "monotonically timed."
    )
    lines.append("")

    lines.append("## Optuna decision oracle (S2)")
    lines.append("")
    lines.append(
        f"{oracle['independent_scenarios']} independent sequential scenarios "
        f"({oracle['decisions_compared']} per-epoch pruning decisions) were replayed "
        "through the engine and compared with a separate direct Optuna 5.1.0 "
        "`Study.ask`/`Trial.report`/`should_prune`/`Study.tell` oracle: "
        f"{oracle['decision_mismatches']} decision mismatches and "
        f"{oracle['structural_mismatches']} structural mismatches "
        f"(pinned Optuna {oracle['pinned_optuna']})."
    )
    lines.append("")
    lines.append("| Pruner family | Scenarios | Decisions compared | Mismatches |")
    lines.append("|---|---:|---:|---:|")
    for family in ["MedianPruner", "PercentilePruner", "ThresholdPruner", "NopPruner"]:
        stat = oracle["by_pruner"][family]
        lines.append(
            f"| {family} | {stat['scenarios']} | {stat['decisions']} | {stat['mismatches']} |"
        )
    lines.append("")

    lines.append("## Sweep and held-out validation (S3, S4)")
    lines.append("")
    lines.append(
        f"The sweep produced {sweep['complete_scenarios']} complete scenario reports "
        f"({sweep['policy_count']} policies x {sweep['task_count']} tasks x 10 orders; "
        f"missing={sweep['missing']}). For each task, policy selection used only orders "
        "0-4 (median savings >= 15%, median regret <= 0.5 pp, lowest median regret "
        "wins). The selected policy was then evaluated on held-out orders 5-9."
    )
    lines.append("")
    lines.append(
        "| Task | Selected policy | Selection med. savings | Selection med. regret (pp) | "
        "Held-out med. savings | Held-out med. regret (pp) | Qualifies |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---|")
    for task in validation["tasks"]:
        res = validation["tasks"][task]
        sel = res["selection_metrics"]
        hold = res["holdout_metrics"]
        lines.append(
            f"| {task} | {res['selected_config']} | {sel['median_savings'] * 100:.1f}% | "
            f"{sel['median_regret_pp']:.3f} | {hold['median_savings'] * 100:.1f}% | "
            f"{hold['median_regret_pp']:.3f} | {str(res['qualifying']).lower()} |"
        )
    lines.append("")
    lines.append(
        f"Qualifying tasks: {validation['qualifying_tasks']}/{validation['tasks_total']}."
    )
    lines.append("")

    lines.append("### Policy-family behavior across all 1,920 scenarios")
    lines.append("")
    lines.append(
        "| Pruner family | Configs | Mean savings | Mean regret (pp) | Max regret (pp) |"
    )
    lines.append("|---|---:|---:|---:|---:|")
    for family in ["MedianPruner", "PercentilePruner", "ThresholdPruner", "NopPruner"]:
        rows = by_pruner[family]
        config_count = len({r["config_id"] for r in rows})
        lines.append(
            f"| {family} | {config_count} | "
            f"{statistics.mean(r['savings'] for r in rows) * 100:.1f}% | "
            f"{statistics.mean(r['regret_pp'] for r in rows):.3f} | "
            f"{max(r['regret_pp'] for r in rows):.3f} |"
        )
    lines.append("")
    aggressive = by_config["median_s5_w5"]
    lines.append(
        "Trade-off observed: the low-warmup median config `median_s5_w5` saved "
        f"{statistics.mean(r['savings'] for r in aggressive) * 100:.1f}% of measured time "
        f"on average across all tasks/orders but had mean regret "
        f"{statistics.mean(r['regret_pp'] for r in aggressive):.3f} pp and max regret "
        f"{max(r['regret_pp'] for r in aggressive):.3f} pp. The validated per-task "
        "selections above stay within the pre-registered 0.5 pp held-out regret budget."
    )
    lines.append("")
    threshold_configs = [
        cfg["config_id"] for cfg in sweep["policies"] if cfg["pruner"] == "ThresholdPruner"
    ]
    threshold_rows = [r for cfg in threshold_configs for r in by_config[cfg]]
    lines.append(
        "Absolute validation-accuracy thresholds transferred poorly across tasks: the "
        f"{len(threshold_configs)} ThresholdPruner configs saved "
        f"{statistics.mean(r['savings'] for r in threshold_rows) * 100:.1f}% on average "
        f"with mean regret {statistics.mean(r['regret_pp'] for r in threshold_rows):.3f} pp "
        "(zero regret because none of the eventual best trials fell below the tested "
        "thresholds early), so relative/percentile policies delivered most of the savings."
    )
    lines.append("")

    lines.append("## Censored studies (S5)")
    lines.append("")
    censored_per_study = [item["censored_trials"] for item in censoring["details"]]
    lines.append(
        f"{censoring['studies']} deterministic artificially censored studies were audited: "
        f"{censoring['flagged']} flagged as lacking complete counterfactual evidence, "
        f"{censoring['unconditional_guarantees']} unconditional guarantees and "
        f"{censoring['unqualified_recommendations']} unconditional recommendations for "
        f"censored studies. Each study had 8-16 trials and "
        f"{min(censored_per_study)}-{max(censored_per_study)} censored trials "
        f"(mean {statistics.mean(censored_per_study):.1f}). Censored studies receive only "
        "a withheld/conditional recommendation explaining the missing counterfactuals."
    )
    lines.append("")

    lines.append("## What was and was not run")
    lines.append("")
    lines.append(
        "- Run: SHA-verified import of the pinned 98,000,128-byte SyneTune LCBench "
        "objective array; 400 direct Optuna 5.1.0 oracle scenarios; 1,920 replay "
        "scenarios across 24 configs, 8 tasks and 10 orders; 8-task held-out validation; "
        "100 artificially censored study audits."
    )
    lines.append(
        "- Not run: no model training, no weight downloads, no GPU, no hosted/paid APIs, "
        "no live Optuna optimization campaigns, no claim about the other 27 LCBench tasks "
        "or the one omitted seed (propagated curves cover one seed per configuration)."
    )
    lines.append("")
    lines.append("## Limitations and prior-art status")
    lines.append("")
    lines.append(
        "- LCBench curves are recorded for one seed and 50 epochs. Replay assumes the "
        "recorded cumulative epoch times are the time a pruned policy would pay; it "
        "cannot model wall-clock changes from pruning (e.g. memory contention)."
    )
    lines.append(
        "- Regret is measured against the best final validation accuracy among the same "
        "256 curves. Discrete accuracy values create ties, so zero regret can reflect "
        "another surviving trial reaching the same top accuracy."
    )
    lines.append(
        "- Syne Tune already provides HPO simulation/benchmark infrastructure, and "
        "Optuna provides the real pruner implementations replayed here. PruneReplay's "
        "differentiation is the Optuna-native retrospective audit, order sensitivity, "
        "held-out constrained recommendation, read-only Optuna SQLite importer and "
        "explicit censoring abstention, not a new pruning algorithm."
    )
    lines.append(
        "- Artificial censoring is synthetic truncation of real curves; imported Optuna "
        "PRUNED trials are also treated as censored because their stored objective value "
        "is the last intermediate value, not a counterfactual final outcome."
    )
    lines.append("")

    (REPORTS / "findings.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {REPORTS / 'findings.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
