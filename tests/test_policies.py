from __future__ import annotations

import optuna
import pytest

from prunereplay.policies import (
    POLICY_BY_ID,
    POLICY_CONFIGS,
    PRUNER_FAMILIES,
    build_pruner,
    configs_for_family,
)


def test_exactly_24_predefined_policies_across_four_pruners() -> None:
    assert len(POLICY_CONFIGS) == 24
    assert len(POLICY_BY_ID) == 24
    assert {cfg.pruner for cfg in POLICY_CONFIGS} == set(PRUNER_FAMILIES)
    assert len({cfg.config_id for cfg in POLICY_CONFIGS}) == 24
    assert len(configs_for_family("MedianPruner")) == 8
    assert len(configs_for_family("PercentilePruner")) == 8
    assert len(configs_for_family("ThresholdPruner")) == 7
    assert len(configs_for_family("NopPruner")) == 1


def test_build_pruner_returns_real_optuna_objects() -> None:
    assert isinstance(build_pruner("nop"), optuna.pruners.NopPruner)
    assert isinstance(build_pruner("median_s5_w5"), optuna.pruners.MedianPruner)
    assert isinstance(build_pruner("pct25_s5_w10"), optuna.pruners.PercentilePruner)
    assert isinstance(build_pruner("threshold_l50_w10"), optuna.pruners.ThresholdPruner)


def test_build_pruner_accepts_config_object() -> None:
    cfg = POLICY_BY_ID["median_s10_w10_n5"]
    pruner = build_pruner(cfg)
    assert isinstance(pruner, optuna.pruners.MedianPruner)


def test_unknown_pruner_raises_value_error() -> None:
    from prunereplay.policies import PolicyConfig

    bad = PolicyConfig("bad", "NotAPruner", {})
    with pytest.raises(ValueError, match="unsupported pruner"):
        build_pruner(bad)


def test_policy_config_dicts_are_json_ready() -> None:
    for cfg in POLICY_CONFIGS:
        payload = cfg.to_dict()
        assert payload["config_id"] == cfg.config_id
        assert payload["pruner"] == cfg.pruner
        assert isinstance(payload["params"], dict)
