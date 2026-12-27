"""Read-only importer for Optuna SQLite studies."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from .audit import StudyRecord, TrialRecord


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {row[1] for row in rows}


def import_optuna_sqlite(path: str | Path) -> list[StudyRecord]:
    """Import studies from an Optuna SQLite database without modifying it.

    The database is opened with SQLite's read-only URI mode.  Compatible with
    the Optuna 5.1.0 schema (study_directions, trials, trial_values,
    trial_intermediate_values) and older schemas where direction/value columns
    lived on studies/trials.

    Pruned trials are marked censored: Optuna records the last intermediate
    value in ``trial_values`` for pruned trials, but that is not the trial's
    counterfactual final objective and must never be treated as one.
    """
    db_path = Path(path).expanduser().resolve()
    if not db_path.exists():
        raise FileNotFoundError(db_path)
    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        required = {"studies", "trials"}
        missing = required - tables
        if missing:
            raise ValueError(f"not an Optuna SQLite database; missing tables: {sorted(missing)}")

        study_columns = _table_columns(conn, "studies")
        trial_columns = _table_columns(conn, "trials")
        directions: dict[int, str] = {}
        if "study_directions" in tables:
            for study_id, direction in conn.execute(
                "SELECT study_id, direction FROM study_directions ORDER BY objective"
            ):
                directions.setdefault(int(study_id), str(direction))
        if "direction" in study_columns:
            for study_id, direction in conn.execute("SELECT study_id, direction FROM studies"):
                directions.setdefault(int(study_id), str(direction))

        studies: list[StudyRecord] = []
        for study_id, study_name in conn.execute(
            "SELECT study_id, study_name FROM studies ORDER BY study_id"
        ):
            study_id_int = int(study_id)
            trial_rows = conn.execute(
                "SELECT trial_id, number, state"
                + (", value" if "value" in trial_columns else "")
                + " FROM trials WHERE study_id = ? ORDER BY number, trial_id",
                (study_id_int,),
            ).fetchall()

            trial_values: dict[int, float] = {}
            if "trial_values" in tables:
                for trial_id, value in conn.execute(
                    "SELECT tv.trial_id, tv.value FROM trial_values tv "
                    "JOIN trials t ON t.trial_id = tv.trial_id "
                    "WHERE t.study_id = ? AND tv.objective = 0",
                    (study_id_int,),
                ):
                    if value is not None:
                        trial_values[int(trial_id)] = float(value)

            intermediates: dict[int, list[tuple[int, float]]] = {}
            if "trial_intermediate_values" in tables:
                for trial_id, step, value in conn.execute(
                    "SELECT iv.trial_id, iv.step, iv.intermediate_value "
                    "FROM trial_intermediate_values iv "
                    "JOIN trials t ON t.trial_id = iv.trial_id "
                    "WHERE t.study_id = ? ORDER BY iv.trial_id, iv.step",
                    (study_id_int,),
                ):
                    if value is not None:
                        intermediates.setdefault(int(trial_id), []).append(
                            (int(step), float(value))
                        )

            records: list[TrialRecord] = []
            for row in trial_rows:
                trial_id = int(row[0])
                number = int(row[1]) if row[1] is not None else trial_id
                state = str(row[2]).upper()
                legacy_value = None
                if "value" in trial_columns and len(row) > 3 and row[3] is not None:
                    legacy_value = float(row[3])
                db_value = trial_values.get(trial_id, legacy_value)
                ordered_inter = sorted(intermediates.get(trial_id, []), key=lambda item: item[0])
                values = tuple(v for _, v in ordered_inter)
                if state == "COMPLETE":
                    final_value = db_value
                    censored = final_value is None
                else:
                    # PRUNED/RUNNING/FAIL: final objective is unobserved.  The
                    # stored trial_values.value for pruned trials is only the
                    # last intermediate value.
                    final_value = None
                    censored = True
                records.append(
                    TrialRecord(
                        trial_id=f"{study_name}:{number}",
                        values=values,
                        final_value=final_value,
                        state=state,
                        censored=censored,
                    )
                )
            studies.append(
                StudyRecord(
                    study_id=str(study_name),
                    trials=tuple(records),
                    direction=directions.get(study_id_int, "maximize").lower(),
                    expected_epochs=50,
                    source=f"optuna_sqlite:{db_path.name}",
                    metadata={"study_id": study_id_int, "sqlite_path": db_path.name},
                )
            )
        return studies
    finally:
        conn.close()


def summarize_imported_studies(studies: list[StudyRecord]) -> dict[str, Any]:
    """Compact summary used by the CLI and tests."""
    return {
        "studies": len(studies),
        "trials": sum(len(study.trials) for study in studies),
        "censored_trials": sum(
            1 for study in studies for trial in study.trials if trial.censored
        ),
        "study_names": [study.study_id for study in studies],
    }
