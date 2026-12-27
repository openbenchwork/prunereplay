from __future__ import annotations

import json
import subprocess
import sys

import pytest

from prunereplay import __version__


def test_cli_version() -> None:
    run = subprocess.run(
        [sys.executable, "-m", "prunereplay.cli", "version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert __version__ in run.stdout
    assert "optuna 5.1.0" in run.stdout


def test_cli_policies_json_lists_24_configs() -> None:
    run = subprocess.run(
        [sys.executable, "-m", "prunereplay.cli", "policies", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(run.stdout)
    assert len(payload) == 24
    assert {item["pruner"] for item in payload} == {
        "MedianPruner",
        "PercentilePruner",
        "ThresholdPruner",
        "NopPruner",
    }


def test_cli_audit_missing_path_fails_cleanly(tmp_path) -> None:
    run = subprocess.run(
        [sys.executable, "-m", "prunereplay.cli", "audit-study", str(tmp_path / "nope.db")],
        capture_output=True,
        text=True,
    )
    assert run.returncode != 0


def test_cli_parser_requires_subcommand() -> None:
    run = subprocess.run(
        [sys.executable, "-m", "prunereplay.cli"],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 2


@pytest.mark.parametrize(
    "subcommand", ["policies", "import-study", "audit-study", "replay-lcbench"]
)
def test_cli_help_succeeds(subcommand: str) -> None:
    run = subprocess.run(
        [sys.executable, "-m", "prunereplay.cli", subcommand, "--help"],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0
    assert "usage:" in run.stdout.lower()
