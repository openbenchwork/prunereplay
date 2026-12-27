"""Live tests over the pinned real LCBench assets (marked live).

These run in CI's live job after experiments/fetch_lcbench.py verifies the
SHA-256-pinned SyneTune LCBench files. They are deselected in the offline job.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from prunereplay.dataset import TASKS, default_asset_dir, load_selected_dataset
from prunereplay.engine import deterministic_order, direct_oracle_replay, replay_scenario
from prunereplay.policies import POLICY_BY_ID

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

pytestmark = pytest.mark.live


def test_live_real_lcbench_dataset_matches_s1_report() -> None:
    dataset = load_selected_dataset(default_asset_dir())
    assert dataset.tasks == TASKS
    assert dataset.num_curves == 2048
    assert dataset.num_observations == 102400
    report = json.loads((REPORTS / "dataset.json").read_text())
    for task in TASKS:
        item = dataset.data[task]
        assert item.curves.shape == (256, 50)
        assert item.times.shape == (256, 50)
        assert report["per_task"][task]["curves"] == 256
        assert report["per_task"][task]["complete"] is True


def test_live_real_curves_match_checked_in_sweep_scenario() -> None:
    dataset = load_selected_dataset(default_asset_dir())
    sweep = json.loads((REPORTS / "sweep.json").read_text())
    record = next(
        row
        for row in sweep["scenarios"]
        if row["config_id"] == "median_s10_w10_n5"
        and row["task"] == "Australian"
        and row["order_id"] == 0
    )
    item = dataset.data["Australian"]
    order = deterministic_order("Australian", 0, item.curves.shape[0])
    result = replay_scenario(
        item.curves,
        item.times,
        POLICY_BY_ID["median_s10_w10_n5"],
        task="Australian",
        order_id=0,
        order=order,
    )
    assert result.to_scenario_report() == record


def test_live_direct_optuna_oracle_on_real_curves() -> None:
    dataset = load_selected_dataset(default_asset_dir())
    item = dataset.data["adult"]
    order = deterministic_order("adult", 2, item.curves.shape[0])[:12]
    config = POLICY_BY_ID["pct25_s20_w5_i5"]
    engine = replay_scenario(
        item.curves,
        item.times,
        config,
        task="adult",
        order_id=2,
        order=order,
        record_decisions=True,
    )
    oracle = direct_oracle_replay(item.curves, config, order)
    assert engine.decisions == oracle.decisions
    assert engine.stop_epochs == oracle.stop_epochs
    assert engine.pruned == oracle.pruned


def test_live_cli_replay_lcbench_optuna_nop() -> None:
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "prunereplay.cli",
            "replay-lcbench",
            "--task",
            "segment",
            "--config",
            "nop",
            "--order-id",
            "0",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(run.stdout)
    assert payload["config_id"] == "nop"
    assert payload["task"] == "segment"
    assert payload["trials"] == 256
    assert payload["pruned_trials"] == 0
    assert payload["savings"] == 0.0
    assert payload["complete"] is True
