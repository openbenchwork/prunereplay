from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def test_check_gate_is_deterministic_and_matches_checked_in_gate_json() -> None:
    existing = (REPORTS / "gate.json").read_bytes()
    run = subprocess.run(
        [sys.executable, str(ROOT / "experiments" / "check_gate.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    regenerated = (REPORTS / "gate.json").read_bytes()
    assert regenerated == existing
    summary = json.loads(run.stdout.splitlines()[0])
    assert set(summary) == {"all_success_passed", "kill_triggered", "gate_passed"}


def test_gate_json_schema_and_criteria_ids() -> None:
    gate = json.loads((REPORTS / "gate.json").read_text())
    for key in [
        "criteria",
        "kill_criteria",
        "all_success_passed",
        "kill_triggered",
        "gate_passed",
    ]:
        assert key in gate
    assert [item["id"] for item in gate["criteria"]] == ["S1", "S2", "S3", "S4", "S5"]
    assert [item["id"] for item in gate["kill_criteria"]] == ["K1", "K2", "K3", "K4"]
    for item in gate["criteria"]:
        assert {"id", "description", "threshold", "observed", "passed"}.issubset(item)
        assert isinstance(item["passed"], bool)
    for item in gate["kill_criteria"]:
        assert {"id", "description", "observed", "triggered"}.issubset(item)
        assert isinstance(item["triggered"], bool)


def test_gate_observed_values_are_derived_from_reports() -> None:
    gate = json.loads((REPORTS / "gate.json").read_text())
    dataset = json.loads((REPORTS / "dataset.json").read_text())
    oracle = json.loads((REPORTS / "oracle.json").read_text())
    sweep = json.loads((REPORTS / "sweep.json").read_text())
    validation = json.loads((REPORTS / "validation.json").read_text())
    censoring = json.loads((REPORTS / "censoring.json").read_text())
    criteria = {item["id"]: item for item in gate["criteria"]}

    s1 = criteria["S1"]["observed"]
    assert s1["curves"] == sum(v["curves"] for v in dataset["per_task"].values())
    assert s1["observations"] == sum(v["observations"] for v in dataset["per_task"].values())
    assert s1["tasks"] == len(dataset["task_names"])

    s2 = criteria["S2"]["observed"]
    assert s2["decision_mismatches"] == sum(r["mismatches"] for r in oracle["scenarios"])
    assert s2["decisions_compared"] == sum(
        r["decisions_compared"] for r in oracle["scenarios"]
    )
    assert s2["independent_scenarios"] == len(oracle["scenarios"])

    s3 = criteria["S3"]["observed"]
    assert s3["scenarios"] == len(sweep["scenarios"])
    assert s3["missing"] == sweep["missing"]

    s4 = criteria["S4"]["observed"]
    assert s4["qualifying_tasks"] == validation["qualifying_tasks"]
    assert s4["matches_checked_in_validation_report"] is True

    s5 = criteria["S5"]["observed"]
    assert s5["studies"] == len(censoring["details"]) == censoring["studies"]
    assert s5["flagged"] == sum(1 for d in censoring["details"] if d["flagged"])
    assert s5["unconditional_guarantees"] == sum(
        1 for d in censoring["details"] if d["unconditional_guarantee"]
    )


def test_gate_decision_logic_matches_reports() -> None:
    gate = json.loads((REPORTS / "gate.json").read_text())
    all_passed = all(item["passed"] for item in gate["criteria"])
    kill = any(item["triggered"] for item in gate["kill_criteria"])
    assert gate["all_success_passed"] is all_passed
    assert gate["kill_triggered"] is kill
    assert gate["gate_passed"] is (all_passed and not kill)
    assert gate["gate_passed"] is True
