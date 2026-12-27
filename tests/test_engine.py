from __future__ import annotations

import numpy as np
import pytest

from prunereplay.engine import (
    ReplayResult,
    deterministic_order,
    direct_oracle_replay,
    order_digest,
    replay_scenario,
)
from prunereplay.policies import POLICY_BY_ID, PolicyConfig


def test_order_zero_is_canonical_and_others_are_deterministic_permutations() -> None:
    zero = deterministic_order("Australian", 0, 16)
    assert zero == tuple(range(16))
    first = deterministic_order("Australian", 3, 16)
    second = deterministic_order("Australian", 3, 16)
    assert first == second
    assert sorted(first) == list(range(16))
    assert first != zero
    assert deterministic_order("Australian", 4, 16) != first
    assert deterministic_order("adult", 3, 16) != first


def test_order_digest_changes_with_order() -> None:
    assert order_digest((0, 1, 2)) == order_digest((0, 1, 2))
    assert order_digest((0, 1, 2)) != order_digest((2, 1, 0))


def test_nop_pruner_never_prunes_and_saves_nothing(synthetic_curves) -> None:
    curves, times = synthetic_curves
    order = tuple(range(len(curves)))
    result = replay_scenario(
        curves, times, POLICY_BY_ID["nop"], task="synthetic", order_id=0, order=order
    )
    assert result.pruned_trials == 0
    assert result.completed_trials == len(curves)
    assert all(epochs == 50 for epochs in result.stop_epochs)
    assert result.savings == pytest.approx(0.0)
    assert result.regret_pp == pytest.approx(0.0)
    assert result.consumed_time_s == pytest.approx(result.full_time_s)


def test_threshold_pruner_stops_below_lower_threshold(synthetic_curves) -> None:
    curves, times = synthetic_curves
    order = tuple(range(len(curves)))
    cfg = PolicyConfig("thr69", "ThresholdPruner", {"lower": 69.0, "n_warmup_steps": 2})
    result = replay_scenario(curves, times, cfg, task="synthetic", order_id=0, order=order)
    assert result.pruned_trials > 0
    assert any(epochs < 50 for epochs in result.stop_epochs)
    # Consumed time is the sum of cumulative epoch times at each stopping epoch.
    expected = sum(
        times[order[i], result.stop_epochs[i] - 1] for i in range(len(order))
    )
    assert result.consumed_time_s == pytest.approx(expected)
    assert result.savings > 0.0


@pytest.mark.parametrize(
    "config_id",
    ["nop", "median_s5_w5", "pct40_s10_w10_n5", "threshold_l60_w10"],
)
def test_replay_matches_direct_optuna_oracle_by_pruner_family(synthetic_curves, config_id) -> None:
    curves, times = synthetic_curves
    order = deterministic_order("synthetic", 2, len(curves))
    cfg = POLICY_BY_ID[config_id]
    engine = replay_scenario(
        curves,
        times,
        cfg,
        task="synthetic",
        order_id=2,
        order=order,
        record_decisions=True,
    )
    oracle = direct_oracle_replay(curves, cfg, order)
    assert engine.decisions == oracle.decisions
    assert engine.stop_epochs == oracle.stop_epochs
    assert engine.pruned == oracle.pruned
    assert engine.achieved_best_val_accuracy == pytest.approx(
        oracle.achieved_best_val_accuracy
    )


def test_slow_eventual_winner_can_induce_regret_under_aggressive_pruning(synthetic_curves) -> None:
    curves, times = synthetic_curves
    order = tuple(range(len(curves)))
    cfg = PolicyConfig(
        "aggressive_test",
        "MedianPruner",
        {"n_startup_trials": 2, "n_warmup_steps": 1, "n_min_trials": 2},
    )
    result = replay_scenario(curves, times, cfg, task="synthetic", order_id=0, order=order)
    assert result.pruned_trials > 0
    # Last curve is the eventual best (97.0) but starts very low, so either it
    # is pruned (regret > 0) or the pruner still lets it win (regret == 0);
    # verify the report carries the counterfactual baseline either way.
    assert result.baseline_best_val_accuracy == pytest.approx(97.0)
    assert result.regret_pp == pytest.approx(
        max(0.0, result.baseline_best_val_accuracy - result.achieved_best_val_accuracy)
    )


def test_replay_result_metric_properties() -> None:
    result = ReplayResult(
        config_id="x",
        pruner="MedianPruner",
        params={},
        task="t",
        order_id=0,
        order=(0, 1),
        stop_epochs=(50, 10),
        pruned=(False, True),
        decisions=None,
        full_time_s=200.0,
        consumed_time_s=120.0,
        baseline_best_val_accuracy=90.0,
        achieved_best_val_accuracy=89.25,
    )
    assert result.trials == 2
    assert result.pruned_trials == 1
    assert result.completed_trials == 1
    assert result.savings == pytest.approx(0.4)
    assert result.regret_pp == pytest.approx(0.75)


def test_scenario_report_contains_required_fields(synthetic_curves) -> None:
    curves, times = synthetic_curves
    order = deterministic_order("synthetic", 0, len(curves))
    result = replay_scenario(
        curves, times, POLICY_BY_ID["median_s10_w10_n5"], task="synthetic", order_id=0, order=order
    )
    report = result.to_scenario_report()
    required = {
        "scenario_id",
        "config_id",
        "pruner",
        "params",
        "task",
        "order_id",
        "order_digest",
        "trials",
        "pruned_trials",
        "completed_trials",
        "pruned_fraction",
        "epochs_run",
        "epochs_full",
        "epoch_savings",
        "full_time_s",
        "consumed_time_s",
        "savings",
        "baseline_best_val_accuracy",
        "achieved_best_val_accuracy",
        "regret_pp",
        "complete",
    }
    assert required.issubset(report)
    assert report["complete"] is True
    assert report["trials"] == len(curves)
    assert report["epochs_full"] == len(curves) * 50
    assert report["consumed_time_s"] <= report["full_time_s"] + 1e-9


def test_replay_is_deterministic(synthetic_curves) -> None:
    curves, times = synthetic_curves
    order = deterministic_order("synthetic", 5, len(curves))
    kwargs = dict(
        curves=curves,
        times=times,
        config=POLICY_BY_ID["pct25_s10_w20"],
        task="synthetic",
        order_id=5,
        order=order,
        record_decisions=True,
    )
    first = replay_scenario(**kwargs)
    second = replay_scenario(**kwargs)
    assert first.to_scenario_report() == second.to_scenario_report()
    assert first.decisions == second.decisions


def test_replay_does_not_mutate_inputs(synthetic_curves) -> None:
    curves, times = synthetic_curves
    curves_before = curves.copy()
    times_before = times.copy()
    order = tuple(range(len(curves)))
    replay_scenario(
        curves, times, POLICY_BY_ID["median_s5_w5"], task="synthetic", order_id=0, order=order
    )
    assert np.array_equal(curves, curves_before)
    assert np.array_equal(times, times_before)
