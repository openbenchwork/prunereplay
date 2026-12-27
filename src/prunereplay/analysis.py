"""Holdout-constrained policy selection and validation (gate S4)."""

from __future__ import annotations

import statistics
from typing import Any

from .dataset import TASKS
from .policies import POLICY_CONFIGS, PolicyConfig

SELECTION_ORDER_IDS: tuple[int, ...] = (0, 1, 2, 3, 4)
HOLDOUT_ORDER_IDS: tuple[int, ...] = (5, 6, 7, 8, 9)
MIN_SAVINGS = 0.15
MAX_REGRET_PP = 0.5


def _median(values: list[float]) -> float:
    return float(statistics.median(values))


def policy_selection_table(
    scenarios: list[dict[str, Any]],
    tasks: tuple[str, ...] = TASKS,
    configs: tuple[PolicyConfig, ...] = POLICY_CONFIGS,
) -> dict[str, dict[str, dict[str, float]]]:
    """Index per-task/per-config median savings and regret on selection orders."""
    index: dict[tuple[str, str, int], dict[str, Any]] = {}
    for record in scenarios:
        index[(record["task"], record["config_id"], int(record["order_id"]))] = record
    table: dict[str, dict[str, dict[str, float]]] = {}
    for task in tasks:
        table[task] = {}
        for cfg in configs:
            savings = []
            regrets = []
            for order_id in SELECTION_ORDER_IDS:
                record = index[(task, cfg.config_id, order_id)]
                savings.append(float(record["savings"]))
                regrets.append(float(record["regret_pp"]))
            table[task][cfg.config_id] = {
                "median_savings": round(_median(savings), 6),
                "median_regret_pp": round(_median(regrets), 6),
            }
    return table


def validate_holdout(
    scenarios: list[dict[str, Any]],
    tasks: tuple[str, ...] = TASKS,
    configs: tuple[PolicyConfig, ...] = POLICY_CONFIGS,
) -> dict[str, Any]:
    """Select per-task policy on orders 0-4 and validate on held-out orders 5-9.

    Selection rule (fixed before running the validation):
      * Consider the 24 predefined policy configurations.
      * On the 5 selection orders only, keep configs whose median savings is
        >= 15% and whose median regret is <= 0.5 percentage points.
      * If any qualify, select the config with the lowest selection median
        regret (ties: higher median savings, then lexicographic config id).
      * Evaluate the selected config on the 5 held-out orders.  A task
        qualifies only if held-out median savings >= 15% and held-out median
        regret <= 0.5 percentage points.
    """
    index: dict[tuple[str, str, int], dict[str, Any]] = {}
    for record in scenarios:
        index[(record["task"], record["config_id"], int(record["order_id"]))] = record

    task_results: dict[str, Any] = {}
    qualifying = 0
    for task in tasks:
        candidates: list[tuple[float, float, str]] = []
        for cfg in configs:
            sel_savings = [
                float(index[(task, cfg.config_id, o)]["savings"]) for o in SELECTION_ORDER_IDS
            ]
            sel_regret = [
                float(index[(task, cfg.config_id, o)]["regret_pp"]) for o in SELECTION_ORDER_IDS
            ]
            med_sav = round(_median(sel_savings), 6)
            med_reg = round(_median(sel_regret), 6)
            if med_sav >= MIN_SAVINGS and med_reg <= MAX_REGRET_PP:
                candidates.append((med_reg, -med_sav, cfg.config_id))
        candidates.sort()
        result: dict[str, Any] = {
            "eligible_configs_on_selection_orders": len(candidates),
            "selected_config": None,
            "selection_metrics": None,
            "holdout_metrics": None,
            "qualifying": False,
        }
        if candidates:
            med_reg, neg_med_sav, config_id = candidates[0]
            sel_savings = [
                float(index[(task, config_id, o)]["savings"]) for o in SELECTION_ORDER_IDS
            ]
            sel_regret = [
                float(index[(task, config_id, o)]["regret_pp"]) for o in SELECTION_ORDER_IDS
            ]
            hold_savings = [
                float(index[(task, config_id, o)]["savings"]) for o in HOLDOUT_ORDER_IDS
            ]
            hold_regret = [
                float(index[(task, config_id, o)]["regret_pp"]) for o in HOLDOUT_ORDER_IDS
            ]
            hold_sav = round(_median(hold_savings), 6)
            hold_reg = round(_median(hold_regret), 6)
            qualifies = hold_sav >= MIN_SAVINGS and hold_reg <= MAX_REGRET_PP
            if qualifies:
                qualifying += 1
            result.update(
                {
                    "selected_config": config_id,
                    "selection_metrics": {
                        "median_savings": round(_median(sel_savings), 6),
                        "median_regret_pp": round(_median(sel_regret), 6),
                        "savings_by_order": [round(v, 6) for v in sel_savings],
                        "regret_pp_by_order": [round(v, 6) for v in sel_regret],
                    },
                    "holdout_metrics": {
                        "median_savings": hold_sav,
                        "median_regret_pp": hold_reg,
                        "savings_by_order": [round(v, 6) for v in hold_savings],
                        "regret_pp_by_order": [round(v, 6) for v in hold_regret],
                    },
                    "qualifying": qualifies,
                }
            )
        task_results[task] = result

    return {
        "selection_rule": (
            "On selection orders 0-4 only, keep configs with median savings >= 15% and "
            "median regret <= 0.5 pp; pick lowest median regret (ties: higher savings, "
            "then config id). Validate selected config on held-out orders 5-9; task "
            "qualifies when held-out median savings >= 15% and median regret <= 0.5 pp."
        ),
        "selection_orders": list(SELECTION_ORDER_IDS),
        "holdout_orders": list(HOLDOUT_ORDER_IDS),
        "min_savings": MIN_SAVINGS,
        "max_regret_pp": MAX_REGRET_PP,
        "tasks_total": len(tasks),
        "qualifying_tasks": qualifying,
        "tasks": task_results,
    }
