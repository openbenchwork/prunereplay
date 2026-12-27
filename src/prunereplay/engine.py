"""Optuna 5.1.0 replay engine, direct oracle, and metric definitions."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import optuna

from .policies import PolicyConfig, build_pruner

NUM_ORDERS = 10
ORDER_OFFSET = 0  # index of "order 0" in the deterministic order list


def order_seed(task: str, order_id: int) -> int:
    payload = f"prunereplay-order-v1|{task}|{order_id}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def deterministic_order(task: str, order_id: int, n_curves: int = 256) -> tuple[int, ...]:
    """Order 0 is canonical curve order; orders 1..9 are seeded permutations."""
    indices = list(range(n_curves))
    if order_id == 0:
        return tuple(indices)
    random.Random(order_seed(task, order_id)).shuffle(indices)
    return tuple(indices)


def order_digest(order: tuple[int, ...]) -> str:
    payload = ",".join(str(i) for i in order).encode()
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class ReplayResult:
    """Outcome of one sequential replay scenario (one policy, task, order)."""

    config_id: str
    pruner: str
    params: dict[str, Any]
    task: str
    order_id: int
    order: tuple[int, ...]
    stop_epochs: tuple[int, ...]  # number of epochs executed per trial
    pruned: tuple[bool, ...]
    decisions: tuple[tuple[bool, ...], ...] | None
    full_time_s: float
    consumed_time_s: float
    baseline_best_val_accuracy: float
    achieved_best_val_accuracy: float

    @property
    def trials(self) -> int:
        return len(self.order)

    @property
    def pruned_trials(self) -> int:
        return sum(self.pruned)

    @property
    def completed_trials(self) -> int:
        return self.trials - self.pruned_trials

    @property
    def savings(self) -> float:
        if self.full_time_s <= 0:
            raise ValueError("full_time_s must be positive")
        return 1.0 - self.consumed_time_s / self.full_time_s

    @property
    def regret_pp(self) -> float:
        return max(0.0, self.baseline_best_val_accuracy - self.achieved_best_val_accuracy)

    def to_scenario_report(self) -> dict[str, Any]:
        return {
            "scenario_id": f"{self.config_id}|{self.task}|{self.order_id:02d}",
            "config_id": self.config_id,
            "pruner": self.pruner,
            "params": dict(self.params),
            "task": self.task,
            "order_id": self.order_id,
            "order_digest": order_digest(self.order),
            "trials": self.trials,
            "pruned_trials": self.pruned_trials,
            "completed_trials": self.completed_trials,
            "pruned_fraction": round(self.pruned_trials / self.trials, 6),
            "epochs_run": int(sum(self.stop_epochs)),
            "epochs_full": int(self.trials * 50),
            "epoch_savings": round(1.0 - sum(self.stop_epochs) / (self.trials * 50), 6),
            "full_time_s": round(self.full_time_s, 6),
            "consumed_time_s": round(self.consumed_time_s, 6),
            "savings": round(self.savings, 6),
            "baseline_best_val_accuracy": round(self.baseline_best_val_accuracy, 6),
            "achieved_best_val_accuracy": round(self.achieved_best_val_accuracy, 6),
            "regret_pp": round(self.regret_pp, 6),
            "complete": True,
        }


def replay_scenario(
    curves: np.ndarray,
    times: np.ndarray,
    config: PolicyConfig | str,
    task: str,
    order_id: int,
    order: tuple[int, ...],
    record_decisions: bool = False,
) -> ReplayResult:
    """Replay a policy sequentially with real Optuna 5.1.0 Study/Trial objects.

    ``curves`` has shape (n_curves, epochs) and ``times`` holds cumulative
    elapsed training seconds.  Each trial replays one curve epoch by epoch,
    reporting validation accuracy to ``Trial.report`` and querying
    ``Trial.should_prune``.  Counterfactual final scores from the recorded
    curves are used only for retrospective evaluation of regret.
    """
    pruner_obj = build_pruner(config)
    config_id = config.config_id if isinstance(config, PolicyConfig) else config
    config_obj = config if isinstance(config, PolicyConfig) else None
    if config_obj is None:
        from .policies import POLICY_BY_ID

        config_obj = POLICY_BY_ID[config_id]

    study = optuna.create_study(
        direction="maximize",
        pruner=pruner_obj,
        sampler=optuna.samplers.RandomSampler(seed=0),
    )

    decisions_all: list[tuple[bool, ...]] = []
    stop_epochs: list[int] = []
    pruned_flags: list[bool] = []

    def objective(trial: optuna.trial.Trial) -> float:
        index = order[trial.number]
        curve = curves[index]
        n_epochs = int(curve.shape[0])
        trial_decisions: list[bool] = []
        stopped = n_epochs
        was_pruned = False
        for epoch in range(n_epochs):
            trial.report(float(curve[epoch]), epoch)
            decision = bool(trial.should_prune())
            if record_decisions:
                trial_decisions.append(decision)
            if decision:
                stopped = epoch + 1
                was_pruned = True
                break
        stop_epochs.append(stopped)
        pruned_flags.append(was_pruned)
        if record_decisions:
            decisions_all.append(tuple(trial_decisions))
        if was_pruned:
            raise optuna.TrialPruned()
        return float(curve[-1])

    study.optimize(objective, n_trials=len(order), n_jobs=1)

    frozen = study.get_trials(deepcopy=False)
    if len(frozen) != len(order):
        raise RuntimeError("Optuna did not create exactly one trial per ordered curve")
    if len(stop_epochs) != len(order):
        raise RuntimeError("replay did not record one stop epoch per trial")
    complete_trials = [
        t for t in frozen if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None
    ]
    pruned_state = [
        t.state == optuna.trial.TrialState.PRUNED for t in frozen
    ]
    if tuple(pruned_state) != tuple(pruned_flags):
        raise RuntimeError("replay pruned flags disagree with Optuna trial states")

    full_time = float(sum(times[index, -1] for index in order))
    consumed_time = float(
        sum(
            times[order[trial_number], stop_epochs[trial_number] - 1]
            for trial_number in range(len(order))
        )
    )
    baseline_best = float(max(curves[index, -1] for index in order))
    achieved_best = (
        float(max(t.value for t in complete_trials if t.value is not None))
        if complete_trials
        else float("-inf")
    )
    return ReplayResult(
        config_id=config_id,
        pruner=config_obj.pruner,
        params=dict(config_obj.params),
        task=task,
        order_id=order_id,
        order=order,
        stop_epochs=tuple(stop_epochs),
        pruned=tuple(pruned_flags),
        decisions=tuple(decisions_all) if record_decisions else None,
        full_time_s=full_time,
        consumed_time_s=consumed_time,
        baseline_best_val_accuracy=baseline_best,
        achieved_best_val_accuracy=achieved_best,
    )


@dataclass(frozen=True)
class OracleResult:
    """Direct Trial.report()/should_prune() oracle output for one scenario."""

    decisions: tuple[tuple[bool, ...], ...]
    stop_epochs: tuple[int, ...]
    pruned: tuple[bool, ...]
    achieved_best_val_accuracy: float


def direct_oracle_replay(
    curves: np.ndarray,
    config: PolicyConfig | str,
    order: tuple[int, ...],
) -> OracleResult:
    """Independent oracle using explicit Study.ask/Trial.report/should_prune/tell.

    This deliberately avoids ``Study.optimize`` and objective callbacks so that
    agreement with the replay engine checks trial lifecycle, state transitions,
    ordering, and pruning decisions across two distinct Optuna API paths.
    """
    pruner_obj = build_pruner(config)
    study = optuna.create_study(
        direction="maximize",
        pruner=pruner_obj,
        sampler=optuna.samplers.RandomSampler(seed=0),
    )
    all_decisions: list[tuple[bool, ...]] = []
    stops: list[int] = []
    pruned_flags: list[bool] = []
    complete_values: list[float] = []
    for index in order:
        trial = study.ask()
        curve = curves[index]
        n_epochs = int(curve.shape[0])
        decisions: list[bool] = []
        stopped = n_epochs
        was_pruned = False
        for epoch in range(n_epochs):
            trial.report(float(curve[epoch]), epoch)
            decision = bool(trial.should_prune())
            decisions.append(decision)
            if decision:
                stopped = epoch + 1
                was_pruned = True
                break
        all_decisions.append(tuple(decisions))
        stops.append(stopped)
        pruned_flags.append(was_pruned)
        if was_pruned:
            study.tell(trial, state=optuna.trial.TrialState.PRUNED)
        else:
            value = float(curve[-1])
            study.tell(trial, value)
            complete_values.append(value)
    frozen = study.get_trials(deepcopy=False)
    if [t.state == optuna.trial.TrialState.PRUNED for t in frozen] != pruned_flags:
        raise RuntimeError("oracle pruned flags disagree with Optuna trial states")
    return OracleResult(
        decisions=tuple(all_decisions),
        stop_epochs=tuple(stops),
        pruned=tuple(pruned_flags),
        achieved_best_val_accuracy=(
            float(max(complete_values)) if complete_values else float("-inf")
        ),
    )
