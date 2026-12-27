from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import optuna
import pytest

from prunereplay.importer import import_optuna_sqlite, summarize_imported_studies

optuna.logging.set_verbosity(optuna.logging.WARNING)


@pytest.fixture()
def optuna_sqlite(tmp_path: Path) -> Path:
    db_path = tmp_path / "study.db"
    study = optuna.create_study(
        study_name="replay_demo",
        storage=f"sqlite:///{db_path}",
        direction="maximize",
        pruner=optuna.pruners.MedianPruner(n_startup_trials=1, n_warmup_steps=2),
    )

    def objective(trial: optuna.Trial) -> float:
        x = trial.suggest_float("x", 0.0, 1.0)
        values = [9.0, 9.2, 9.4, 9.5, 9.6] if trial.number == 0 else [0.1, 0.1, 0.1, 0.1, 0.1]
        for step, value in enumerate(values):
            trial.report(value, step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(x)

    study.optimize(objective, n_trials=3)
    states = [trial.state for trial in study.get_trials(deepcopy=False)]
    assert optuna.trial.TrialState.COMPLETE in states
    assert optuna.trial.TrialState.PRUNED in states
    return db_path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_import_real_optuna_sqlite_read_only(optuna_sqlite: Path) -> None:
    before = _sha256(optuna_sqlite)
    studies = import_optuna_sqlite(optuna_sqlite)
    assert _sha256(optuna_sqlite) == before
    assert len(studies) == 1
    study = studies[0]
    assert study.study_id == "replay_demo"
    assert study.direction == "maximize"
    assert len(study.trials) == 3
    assert study.source == "optuna_sqlite:study.db"


def test_imported_pruned_trial_value_is_censored_not_final(optuna_sqlite: Path) -> None:
    # Verify the SQLite DB itself stores a trial_values row for pruned trials.
    conn = sqlite3.connect(f"file:{optuna_sqlite}?mode=ro", uri=True)
    try:
        states = dict(conn.execute("SELECT trial_id, state FROM trials"))
        values = dict(conn.execute("SELECT trial_id, value FROM trial_values"))
    finally:
        conn.close()
    pruned_ids = [tid for tid, state in states.items() if state == "PRUNED"]
    assert pruned_ids
    assert all(tid in values for tid in pruned_ids)

    study = import_optuna_sqlite(optuna_sqlite)[0]
    pruned = [trial for trial in study.trials if trial.state == "PRUNED"]
    complete = [trial for trial in study.trials if trial.state == "COMPLETE"]
    assert pruned
    assert complete
    assert all(trial.final_value is None for trial in pruned)
    assert all(trial.censored is True for trial in pruned)
    assert all(trial.final_value is not None for trial in complete)
    assert all(trial.censored is False for trial in complete)
    # Intermediate values are imported in step order.
    first_complete = complete[0]
    assert len(first_complete.values) == 5
    assert list(first_complete.values) == sorted(first_complete.values)


def test_import_summary_counts_censored(optuna_sqlite: Path) -> None:
    summary = summarize_imported_studies(import_optuna_sqlite(optuna_sqlite))
    assert summary["studies"] == 1
    assert summary["trials"] == 3
    assert summary["censored_trials"] == 2
    assert summary["study_names"] == ["replay_demo"]


def test_import_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        import_optuna_sqlite(tmp_path / "missing.db")


def test_import_non_optuna_sqlite_raises(tmp_path: Path) -> None:
    path = tmp_path / "other.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE foo (id INTEGER)")
    conn.commit()
    conn.close()
    with pytest.raises(ValueError, match="not an Optuna SQLite database"):
        import_optuna_sqlite(path)


def test_cli_import_and_audit_study_flag_censored(optuna_sqlite: Path) -> None:
    run = subprocess.run(
        [sys.executable, "-m", "prunereplay.cli", "import-study", str(optuna_sqlite), "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    imported = json.loads(run.stdout)
    assert imported["studies"] == 1
    assert imported["censored_trials"] == 2

    audit = subprocess.run(
        [sys.executable, "-m", "prunereplay.cli", "audit-study", str(optuna_sqlite), "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(audit.stdout)
    result = payload["audits"][0]
    assert result["flagged"] is True
    assert result["lacks_complete_counterfactual_evidence"] is True
    assert result["unconditional_guarantee"] is False
    assert result["recommendation"]["unconditional"] is False
    assert result["recommendation"]["status"] == "withheld_conditional_on_missing_counterfactuals"
