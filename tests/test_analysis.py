from __future__ import annotations

from typing import Any

import pytest

from prunereplay.analysis import (
    HOLDOUT_ORDER_IDS,
    SELECTION_ORDER_IDS,
    policy_selection_table,
    validate_holdout,
)
from prunereplay.policies import PolicyConfig


def _scenario(
    task: str, config_id: str, order_id: int, savings: float, regret: float
) -> dict[str, Any]:
    return {
        "scenario_id": f"{config_id}|{task}|{order_id:02d}",
        "config_id": config_id,
        "task": task,
        "order_id": order_id,
        "savings": savings,
        "regret_pp": regret,
        "complete": True,
    }


def _make_scenarios(
    configs: tuple[PolicyConfig, ...],
    tasks: tuple[str, ...],
    values: dict[tuple[str, str, int], tuple[float, float]],
) -> list[dict[str, Any]]:
    rows = []
    for task in tasks:
        for cfg in configs:
            for order_id in range(10):
                savings, regret = values[(task, cfg.config_id, order_id)]
                rows.append(_scenario(task, cfg.config_id, order_id, savings, regret))
    return rows


def test_policy_selection_table_uses_only_selection_orders() -> None:
    configs = (PolicyConfig("a", "NopPruner", {}),)
    tasks = ("T",)
    values = {("T", "a", o): (0.2, 0.1) for o in range(10)}
    values[("T", "a", 7)] = (0.9, 4.0)  # Holdout outlier must not move selection median.
    scenarios = _make_scenarios(configs, tasks, values)
    table = policy_selection_table(scenarios, tasks=tasks, configs=configs)
    assert table["T"]["a"]["median_savings"] == pytest.approx(0.2)
    assert table["T"]["a"]["median_regret_pp"] == pytest.approx(0.1)
    assert SELECTION_ORDER_IDS == (0, 1, 2, 3, 4)
    assert HOLDOUT_ORDER_IDS == (5, 6, 7, 8, 9)


def test_selection_and_holdout_are_separated_and_task_qualifies() -> None:
    good = PolicyConfig("good", "MedianPruner", {})
    bad = PolicyConfig("bad", "MedianPruner", {})
    tasks = ("T1",)
    values: dict[tuple[str, str, int], tuple[float, float]] = {}
    for o in range(10):
        values[("T1", "good", o)] = (0.30, 0.20)
        values[("T1", "bad", o)] = (0.80, 0.00)
    # On selection orders, bad qualifies (0.8 savings, 0.0 regret) and wins.
    # On holdout, bad fails regret; good would have passed but was not selected.
    for o in HOLDOUT_ORDER_IDS:
        values[("T1", "bad", o)] = (0.80, 2.0)
    scenarios = _make_scenarios((good, bad), tasks, values)
    report = validate_holdout(scenarios, tasks=tasks, configs=(good, bad))
    result = report["tasks"]["T1"]
    assert result["selected_config"] == "bad"
    assert result["qualifying"] is False
    assert report["qualifying_tasks"] == 0


def test_changing_holdout_values_does_not_change_selected_config() -> None:
    a = PolicyConfig("a", "MedianPruner", {})
    b = PolicyConfig("b", "MedianPruner", {})
    tasks = ("T",)
    base: dict[tuple[str, str, int], tuple[float, float]] = {}
    for o in range(10):
        base[("T", "a", o)] = (0.25, 0.10)
        base[("T", "b", o)] = (0.50, 0.20)
    mutated = dict(base)
    for o in HOLDOUT_ORDER_IDS:
        mutated[("T", "a", o)] = (0.0, 9.0)
        mutated[("T", "b", o)] = (0.99, 0.0)
    first = validate_holdout(_make_scenarios((a, b), tasks, base), tasks=tasks, configs=(a, b))
    second = validate_holdout(_make_scenarios((a, b), tasks, mutated), tasks=tasks, configs=(a, b))
    assert first["tasks"]["T"]["selected_config"] == "a"
    assert second["tasks"]["T"]["selected_config"] == "a"
    assert first["tasks"]["T"]["holdout_metrics"] != second["tasks"]["T"]["holdout_metrics"]


def test_heldout_gate_requires_savings_threshold() -> None:
    cfg = PolicyConfig("c", "MedianPruner", {})
    tasks = ("T",)
    values = {("T", "c", o): (0.149, 0.0) for o in range(10)}
    report = validate_holdout(_make_scenarios((cfg,), tasks, values), tasks=tasks, configs=(cfg,))
    assert report["tasks"]["T"]["qualifying"] is False


def test_heldout_gate_requires_regret_threshold() -> None:
    cfg = PolicyConfig("c", "MedianPruner", {})
    tasks = ("T",)
    values = {("T", "c", o): (0.50, 0.501) for o in range(10)}
    report = validate_holdout(_make_scenarios((cfg,), tasks, values), tasks=tasks, configs=(cfg,))
    assert report["tasks"]["T"]["qualifying"] is False


def test_thresholds_are_inclusive_at_boundary() -> None:
    cfg = PolicyConfig("c", "MedianPruner", {})
    tasks = ("T",)
    values = {("T", "c", o): (0.15, 0.5) for o in range(10)}
    report = validate_holdout(_make_scenarios((cfg,), tasks, values), tasks=tasks, configs=(cfg,))
    assert report["tasks"]["T"]["qualifying"] is True
    assert report["qualifying_tasks"] == 1


def test_tie_break_prefers_higher_savings_then_config_id() -> None:
    a = PolicyConfig("a", "MedianPruner", {})
    b = PolicyConfig("b", "MedianPruner", {})
    c = PolicyConfig("c", "MedianPruner", {})
    tasks = ("T",)
    values = {}
    for o in range(10):
        values[("T", "a", o)] = (0.30, 0.1)
        values[("T", "b", o)] = (0.50, 0.1)  # same regret, higher savings wins
        values[("T", "c", o)] = (0.50, 0.1)
    report = validate_holdout(
        _make_scenarios((a, b, c), tasks, values), tasks=tasks, configs=(a, b, c)
    )
    assert report["tasks"]["T"]["selected_config"] == "b"


def test_no_eligible_config_means_no_selection() -> None:
    cfg = PolicyConfig("c", "MedianPruner", {})
    tasks = ("T",)
    values = {("T", "c", o): (0.10, 0.0) for o in range(10)}
    report = validate_holdout(_make_scenarios((cfg,), tasks, values), tasks=tasks, configs=(cfg,))
    result = report["tasks"]["T"]
    assert result["selected_config"] is None
    assert result["holdout_metrics"] is None
    assert result["qualifying"] is False
    assert report["qualifying_tasks"] == 0


def test_multiple_tasks_counted_independently() -> None:
    cfg = PolicyConfig("c", "MedianPruner", {})
    tasks = ("T1", "T2")
    values = {("T1", "c", o): (0.4, 0.1) for o in range(10)}
    values.update({("T2", "c", o): (0.4, 1.0) for o in range(10)})
    report = validate_holdout(_make_scenarios((cfg,), tasks, values), tasks=tasks, configs=(cfg,))
    assert report["tasks"]["T1"]["qualifying"] is True
    assert report["tasks"]["T2"]["qualifying"] is False
    assert report["qualifying_tasks"] == 1
    assert report["tasks_total"] == 2
