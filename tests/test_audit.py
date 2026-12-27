from __future__ import annotations

import numpy as np

from prunereplay.audit import (
    StudyRecord,
    TrialRecord,
    audit_censored_studies,
    audit_study,
    generate_artificial_censored_studies,
    trial_censoring_reasons,
)
from prunereplay.dataset import NUM_EPOCHS, TASKS, SelectedDataset, TaskCurves


def _synthetic_dataset(n_tasks: int = 8) -> SelectedDataset:
    tasks = TASKS[:n_tasks]
    data = {}
    for i, task in enumerate(tasks):
        curves = np.linspace(50.0 + i, 80.0 + i, NUM_EPOCHS)[None, :].repeat(256, axis=0)
        times = np.cumsum(np.ones((256, NUM_EPOCHS)), axis=1)
        data[task] = TaskCurves(
            task=task,
            curves=curves,
            times=times,
            curve_indices=tuple(range(256)),
        )
    verification = {
        name: {"exists": True, "size_ok": True, "sha256_ok": True, "sha256": "x"}
        for name in ["configspace.json"]
    }
    return SelectedDataset(tasks=tasks, data=data, asset_verification=verification)


def test_censoring_reasons_complete_trial_has_none() -> None:
    trial = TrialRecord("t", tuple([1.0] * 50), 2.0, state="COMPLETE")
    assert trial_censoring_reasons(trial) == []


def test_censoring_reasons_pruned_trial() -> None:
    trial = TrialRecord("t", tuple([1.0] * 10), None, state="PRUNED")
    reasons = trial_censoring_reasons(trial)
    assert "no_final_outcome" in reasons
    assert "trial_state_PRUNED" in reasons


def test_censoring_reasons_complete_without_final_and_truncated_history() -> None:
    no_final = TrialRecord("t", tuple([1.0] * 50), None, state="COMPLETE")
    assert "complete_state_without_final_value" in trial_censoring_reasons(no_final)
    truncated = TrialRecord("u", tuple([1.0] * 12), 5.0, state="UNKNOWN")
    assert "truncated_intermediate_history" in trial_censoring_reasons(truncated)


def test_censoring_reasons_explicit_flag() -> None:
    trial = TrialRecord("t", tuple([1.0] * 50), 2.0, state="COMPLETE", censored=True)
    assert "explicitly_censored" in trial_censoring_reasons(trial)


def test_audit_study_flags_censored_and_withholds_unconditional_recommendation() -> None:
    study = StudyRecord(
        study_id="s1",
        trials=(
            TrialRecord("t0", tuple([1.0] * 50), 2.0, state="COMPLETE"),
            TrialRecord("t1", tuple([1.0] * 12), None, state="PRUNED"),
        ),
    )
    result = audit_study(study)
    assert result["flagged"] is True
    assert result["lacks_complete_counterfactual_evidence"] is True
    assert result["unconditional_guarantee"] is False
    assert result["recommendation"]["unconditional"] is False
    assert result["recommendation"]["conditional_only"] is True
    assert result["censored_trials"] == 1
    assert result["censored_trial_details"][0]["trial_id"] == "t1"


def test_audit_study_complete_evidence_allows_unconditional() -> None:
    study = StudyRecord(
        study_id="ok",
        trials=(TrialRecord("t0", tuple([1.0] * 50), 2.0, state="COMPLETE"),),
    )
    result = audit_study(study)
    assert result["flagged"] is False
    assert result["unconditional_guarantee"] is True
    assert result["recommendation"]["unconditional"] is True


def test_generate_100_artificial_censored_studies_deterministically() -> None:
    dataset = _synthetic_dataset()
    studies = generate_artificial_censored_studies(dataset, count=100)
    again = generate_artificial_censored_studies(dataset, count=100)
    assert len(studies) == 100
    assert [s.study_id for s in studies] == [s.study_id for s in again]
    assert [t.values for s in studies for t in s.trials] == [
        t.values for s in again for t in s.trials
    ]
    assert all(8 <= len(s.trials) <= 16 for s in studies)
    assert all(any(t.censored and t.final_value is None for t in s.trials) for s in studies)
    assert all(study.source.startswith("artificial_lcbench:") for study in studies)


def test_audit_censored_studies_reports_zero_unconditional_guarantees() -> None:
    dataset = _synthetic_dataset()
    studies = generate_artificial_censored_studies(dataset, count=100)
    report = audit_censored_studies(studies)
    assert report["studies"] == 100
    assert report["flagged"] == 100
    assert report["lacking_complete_counterfactual_evidence"] == 100
    assert report["unconditional_guarantees"] == 0
    assert report["unqualified_recommendations"] == 0
    assert report["all_flagged"] is True
    assert all(item["flagged"] for item in report["details"])
    assert all(not item["recommendation_unconditional"] for item in report["details"])
    assert all(
        item["recommendation_status"] == "withheld_conditional_on_missing_counterfactuals"
        for item in report["details"]
    )
