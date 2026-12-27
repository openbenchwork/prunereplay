"""24 predefined pruning policy configurations across all four Optuna pruners."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import optuna


@dataclass(frozen=True)
class PolicyConfig:
    """A named, fully specified Optuna pruner configuration."""

    config_id: str
    pruner: str
    params: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"config_id": self.config_id, "pruner": self.pruner, "params": dict(self.params)}


def _cfg(config_id: str, pruner: str, **params: Any) -> PolicyConfig:
    return PolicyConfig(config_id=config_id, pruner=pruner, params=params)


POLICY_CONFIGS: tuple[PolicyConfig, ...] = (
    # Baseline: never prune.
    _cfg("nop", "NopPruner"),
    # MedianPruner (8).
    _cfg("median_s5_w5", "MedianPruner", n_startup_trials=5, n_warmup_steps=5),
    _cfg(
        "median_s5_w10_n3",
        "MedianPruner",
        n_startup_trials=5,
        n_warmup_steps=10,
        n_min_trials=3,
    ),
    _cfg(
        "median_s10_w10_n5",
        "MedianPruner",
        n_startup_trials=10,
        n_warmup_steps=10,
        n_min_trials=5,
    ),
    _cfg(
        "median_s10_w20_n5",
        "MedianPruner",
        n_startup_trials=10,
        n_warmup_steps=20,
        n_min_trials=5,
    ),
    _cfg(
        "median_s20_w10_n5",
        "MedianPruner",
        n_startup_trials=20,
        n_warmup_steps=10,
        n_min_trials=5,
    ),
    _cfg(
        "median_s10_w5_i2",
        "MedianPruner",
        n_startup_trials=10,
        n_warmup_steps=5,
        interval_steps=2,
    ),
    _cfg(
        "median_s15_w15_i5",
        "MedianPruner",
        n_startup_trials=15,
        n_warmup_steps=15,
        interval_steps=5,
        n_min_trials=2,
    ),
    _cfg(
        "median_s20_w25",
        "MedianPruner",
        n_startup_trials=20,
        n_warmup_steps=25,
        n_min_trials=5,
    ),
    # PercentilePruner (8).
    _cfg(
        "pct10_s10_w10",
        "PercentilePruner",
        percentile=10.0,
        n_startup_trials=10,
        n_warmup_steps=10,
    ),
    _cfg(
        "pct25_s5_w10",
        "PercentilePruner",
        percentile=25.0,
        n_startup_trials=5,
        n_warmup_steps=10,
        n_min_trials=3,
    ),
    _cfg(
        "pct25_s10_w20",
        "PercentilePruner",
        percentile=25.0,
        n_startup_trials=10,
        n_warmup_steps=20,
        n_min_trials=5,
    ),
    _cfg(
        "pct40_s10_w10_n5",
        "PercentilePruner",
        percentile=40.0,
        n_startup_trials=10,
        n_warmup_steps=10,
        n_min_trials=5,
    ),
    _cfg(
        "pct50_s10_w10_n5",
        "PercentilePruner",
        percentile=50.0,
        n_startup_trials=10,
        n_warmup_steps=10,
        n_min_trials=5,
    ),
    _cfg(
        "pct60_s10_w10",
        "PercentilePruner",
        percentile=60.0,
        n_startup_trials=10,
        n_warmup_steps=10,
    ),
    _cfg(
        "pct25_s20_w5_i5",
        "PercentilePruner",
        percentile=25.0,
        n_startup_trials=20,
        n_warmup_steps=5,
        interval_steps=5,
        n_min_trials=5,
    ),
    _cfg(
        "pct33_s5_w20_n10",
        "PercentilePruner",
        percentile=33.0,
        n_startup_trials=5,
        n_warmup_steps=20,
        n_min_trials=10,
    ),
    # ThresholdPruner (7). Validation accuracy is reported in percentage points.
    _cfg("threshold_l20_w5", "ThresholdPruner", lower=20.0, n_warmup_steps=5),
    _cfg("threshold_l35_w5", "ThresholdPruner", lower=35.0, n_warmup_steps=5),
    _cfg("threshold_l50_w10", "ThresholdPruner", lower=50.0, n_warmup_steps=10),
    _cfg("threshold_l60_w10", "ThresholdPruner", lower=60.0, n_warmup_steps=10),
    _cfg(
        "threshold_l50_w20_i2",
        "ThresholdPruner",
        lower=50.0,
        n_warmup_steps=20,
        interval_steps=2,
    ),
    _cfg(
        "threshold_l40_w10_i5",
        "ThresholdPruner",
        lower=40.0,
        n_warmup_steps=10,
        interval_steps=5,
    ),
    _cfg("threshold_l55_w15", "ThresholdPruner", lower=55.0, n_warmup_steps=15),
)

POLICY_BY_ID: dict[str, PolicyConfig] = {cfg.config_id: cfg for cfg in POLICY_CONFIGS}
PRUNER_FAMILIES: tuple[str, ...] = (
    "MedianPruner",
    "PercentilePruner",
    "ThresholdPruner",
    "NopPruner",
)


def build_pruner(config: PolicyConfig | str) -> optuna.pruners.BasePruner:
    """Instantiate a fresh Optuna 5.1.0 pruner from a policy config."""
    if isinstance(config, str):
        config = POLICY_BY_ID[config]
    if config.pruner == "NopPruner":
        return optuna.pruners.NopPruner()
    if config.pruner == "MedianPruner":
        return optuna.pruners.MedianPruner(**config.params)
    if config.pruner == "PercentilePruner":
        return optuna.pruners.PercentilePruner(**config.params)
    if config.pruner == "ThresholdPruner":
        return optuna.pruners.ThresholdPruner(**config.params)
    raise ValueError(f"unsupported pruner {config.pruner!r}")


def configs_for_family(family: str) -> tuple[PolicyConfig, ...]:
    return tuple(cfg for cfg in POLICY_CONFIGS if cfg.pruner == family)
