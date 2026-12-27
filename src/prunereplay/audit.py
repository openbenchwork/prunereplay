"""Explicit censoring handling and study auditing (gate S5)."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from .dataset import TASKS, SelectedDataset


@dataclass(frozen=True)
class TrialRecord:
    """Recorded history of one trial (observed intermediate values only)."""

    trial_id: str
    values: tuple[float, ...]
    final_value: float | None
    state: str = "UNKNOWN"
    censored: bool = False


@dataclass(frozen=True)
class StudyRecord:
    """A recorded study whose trials may have incomplete histories."""

    study_id: str
    trials: tuple[TrialRecord, ...]
    direction: str = "maximize"
    expected_epochs: int = 50
    source: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)


def trial_censoring_reasons(trial: TrialRecord, expected_epochs: int = 50) -> list[str]:
    """Return reasons a trial's counterfactual final outcome is unknown."""
    reasons: list[str] = []
    if trial.censored:
        reasons.append("explicitly_censored")
    if trial.final_value is None:
        reasons.append("no_final_outcome")
    if trial.state.upper() in {"PRUNED", "RUNNING", "FAIL", "CENSORED", "WAITING"}:
        reasons.append(f"trial_state_{trial.state.upper()}")
    if trial.state.upper() == "COMPLETE" and trial.final_value is None:
        reasons.append("complete_state_without_final_value")
    if (
        trial.final_value is not None
        and trial.state.upper() == "UNKNOWN"
        and len(trial.values) < expected_epochs
    ):
        # A final value may still exist for a partially recorded trial, but a
        # truncated intermediate history cannot support counterfactual checks.
        reasons.append("truncated_intermediate_history")
    return reasons


def audit_study(study: StudyRecord) -> dict[str, Any]:
    """Audit one study and return an explicit evidence/qualification report.

    A study is considered to lack complete counterfactual evidence when any of
    its trials has a censored/truncated/pruned history with no observed final
    outcome.  Such studies never receive an unconditional recommendation.
    """
    censored_details: list[dict[str, Any]] = []
    for trial in study.trials:
        reasons = trial_censoring_reasons(trial, study.expected_epochs)
        if reasons:
            censored_details.append(
                {
                    "trial_id": trial.trial_id,
                    "observed_steps": len(trial.values),
                    "expected_epochs": study.expected_epochs,
                    "last_observed_value": (
                        round(float(trial.values[-1]), 6) if trial.values else None
                    ),
                    "state": trial.state,
                    "reasons": reasons,
                }
            )
    lacks_evidence = bool(censored_details)
    if lacks_evidence:
        recommendation: dict[str, Any] = {
            "status": "withheld_conditional_on_missing_counterfactuals",
            "unconditional": False,
            "conditional_only": True,
            "guarantee": None,
            "reason": (
                "Study lacks complete counterfactual evidence: "
                f"{len(censored_details)} of {len(study.trials)} trial(s) are censored "
                "or truncated, so final outcomes and regret cannot be guaranteed."
            ),
        }
    else:
        recommendation = {
            "status": "complete_evidence_available",
            "unconditional": True,
            "conditional_only": False,
            "guarantee": "All trials have complete observed histories and final outcomes.",
            "reason": "Every trial has a complete recorded curve with a final outcome.",
        }
    return {
        "study_id": study.study_id,
        "source": study.source,
        "trials": len(study.trials),
        "censored_trials": len(censored_details),
        "lacks_complete_counterfactual_evidence": lacks_evidence,
        "flagged": lacks_evidence,
        "unconditional_guarantee": bool(recommendation["unconditional"]),
        "recommendation": recommendation,
        "censored_trial_details": censored_details,
    }


def generate_artificial_censored_studies(
    dataset: SelectedDataset, count: int = 100, seed: int = 0x5EED2026
) -> list[StudyRecord]:
    """Create deterministic artificial studies with truncated/censored histories.

    Each study mixes fully observed curves with at least one artificially
    censored trial (history truncated at a random epoch before 50 and final
    outcome withheld).  These mimic studies where only partial trial histories
    were retained or are still running.
    """
    studies: list[StudyRecord] = []
    for k in range(count):
        task = TASKS[k % len(TASKS)]
        item = dataset.data[task]
        rng = random.Random(seed + k)
        n_trials = 8 + (k % 9)
        picks = rng.sample(range(item.curves.shape[0]), n_trials)
        trials: list[TrialRecord] = []
        for j, pick in enumerate(picks):
            curve = item.curves[pick]
            # Guarantee at least one censored trial per study; add variation.
            censored = j == 0 or rng.random() < 0.35
            if censored:
                stop = rng.randint(5, 40)
                trials.append(
                    TrialRecord(
                        trial_id=f"{k:03d}:t{j:02d}",
                        values=tuple(float(v) for v in curve[:stop]),
                        final_value=None,
                        state="CENSORED",
                        censored=True,
                    )
                )
            else:
                trials.append(
                    TrialRecord(
                        trial_id=f"{k:03d}:t{j:02d}",
                        values=tuple(float(v) for v in curve[:50]),
                        final_value=float(curve[-1]),
                        state="COMPLETE",
                        censored=False,
                    )
                )
        studies.append(
            StudyRecord(
                study_id=f"censored-study-{k:03d}",
                trials=tuple(trials),
                direction="maximize",
                expected_epochs=50,
                source=f"artificial_lcbench:{task}",
                metadata={"task": task, "censored_curve_picks": len(picks)},
            )
        )
    return studies


def audit_censored_studies(studies: list[StudyRecord]) -> dict[str, Any]:
    """Audit artificial censored studies and count unconditional guarantees."""
    audits = [audit_study(study) for study in studies]
    flagged = sum(1 for item in audits if item["flagged"])
    lacks = sum(1 for item in audits if item["lacks_complete_counterfactual_evidence"])
    unconditional = sum(1 for item in audits if item["unconditional_guarantee"])
    unqualified = sum(
        1
        for item in audits
        if item["lacks_complete_counterfactual_evidence"]
        and item["recommendation"]["unconditional"]
    )
    return {
        "studies": len(studies),
        "flagged": flagged,
        "lacking_complete_counterfactual_evidence": lacks,
        "unconditional_guarantees": unconditional,
        "unqualified_recommendations": unqualified,
        "all_flagged": flagged == len(studies) and len(studies) > 0,
        "details": [
            {
                "study_id": item["study_id"],
                "source": item["source"],
                "trials": item["trials"],
                "censored_trials": item["censored_trials"],
                "flagged": item["flagged"],
                "lacks_complete_counterfactual_evidence": item[
                    "lacks_complete_counterfactual_evidence"
                ],
                "unconditional_guarantee": item["unconditional_guarantee"],
                "recommendation_status": item["recommendation"]["status"],
                "recommendation_unconditional": item["recommendation"]["unconditional"],
            }
            for item in audits
        ],
    }
