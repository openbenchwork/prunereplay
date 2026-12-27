#!/usr/bin/env python
"""Regenerate all checked-in prunereplay reports deterministically.

Outputs:
  reports/dataset.json     S1: LCBench import counts and manifest verification
  reports/oracle.json      S2: 400 replay-vs-direct-Optuna decisions
  reports/sweep.json       S3: 24 policies x 8 tasks x 10 orders = 1,920 reports
  reports/validation.json  S4: selection on orders 0-4, held-out orders 5-9
  reports/censoring.json   S5: 100 artificial censored studies audited

The 1,920 sweep scenarios are checkpointed individually under
``.runtime/checkpoints/sweep`` (or --checkpoint-dir) with atomic replacement,
so interrupted runs resume without recomputing completed scenarios.  No wall
clock timestamps are written, so outputs are byte-for-byte reproducible.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import optuna

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prunereplay import __version__  # noqa: E402
from prunereplay.analysis import validate_holdout  # noqa: E402
from prunereplay.audit import (  # noqa: E402
    audit_censored_studies,
    generate_artificial_censored_studies,
)
from prunereplay.dataset import (  # noqa: E402
    TASKS,
    SelectedDataset,
    build_dataset_report,
    default_asset_dir,
    ensure_assets,
    load_selected_dataset,
)
from prunereplay.engine import (  # noqa: E402
    deterministic_order,
    direct_oracle_replay,
    replay_scenario,
)
from prunereplay.policies import (  # noqa: E402
    POLICY_BY_ID,
    POLICY_CONFIGS,
    PRUNER_FAMILIES,
    configs_for_family,
)

OPTUNA_PIN = "5.1.0"
EXPECTED_ORACLE_SCENARIOS = 400
EXPECTED_SWEEP_SCENARIOS = len(POLICY_CONFIGS) * len(TASKS) * 10
EXPECTED_CENSORED_STUDIES = 100


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def canonical_digest(payload: Any) -> str:
    data = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# S1 dataset
# ---------------------------------------------------------------------------


def build_dataset(asset_dir: Path, download: bool) -> tuple[SelectedDataset, dict[str, Any]]:
    if download:
        ensure_assets(asset_dir, download=True)
    dataset = load_selected_dataset(asset_dir)
    report = build_dataset_report(dataset)
    report["pinned"] = {
        "prunereplay": __version__,
        "optuna": optuna.__version__,
        "numpy": np.__version__,
        "python": sys.version.split()[0],
    }
    report["dataset_file_sha256"] = report["manifest"]["objectives_evaluations.npy"]["sha256"]
    return dataset, report


# ---------------------------------------------------------------------------
# S2 direct Optuna oracle
# ---------------------------------------------------------------------------


def oracle_scenario_specs() -> list[dict[str, Any]]:
    """Deterministic specification of 400 independent sequential scenarios."""
    specs: list[dict[str, Any]] = []
    for family_index, family in enumerate(PRUNER_FAMILIES):
        configs = configs_for_family(family)
        for j in range(100):
            scenario_index = family_index * 100 + j
            config = configs[j % len(configs)]
            task = TASKS[scenario_index % len(TASKS)]
            order_id = 1 + (j % 9)
            full_order = deterministic_order(task, order_id, 256)
            n_trials = 5 + ((j * 7) % 28)  # 5..32 trials per independent scenario
            specs.append(
                {
                    "scenario_id": f"oracle-{scenario_index:03d}",
                    "family": family,
                    "config_id": config.config_id,
                    "task": task,
                    "order_id": order_id,
                    "n_trials": n_trials,
                    "order": full_order[:n_trials],
                }
            )
    return specs


def build_oracle(dataset: SelectedDataset) -> dict[str, Any]:
    specs = oracle_scenario_specs()
    rows: list[dict[str, Any]] = []
    total_decisions = 0
    total_mismatches = 0
    structural_mismatches = 0
    decision_hash = hashlib.sha256()
    by_pruner: dict[str, dict[str, int]] = {
        family: {"scenarios": 0, "decisions": 0, "mismatches": 0} for family in PRUNER_FAMILIES
    }
    for spec in specs:
        item = dataset.data[spec["task"]]
        config = POLICY_BY_ID[spec["config_id"]]
        order = spec["order"]
        engine = replay_scenario(
            item.curves,
            item.times,
            config,
            task=spec["task"],
            order_id=spec["order_id"],
            order=order,
            record_decisions=True,
        )
        oracle = direct_oracle_replay(item.curves, config, order)
        assert engine.decisions is not None
        scenario_decisions = 0
        scenario_mismatches = 0
        if (
            engine.stop_epochs != oracle.stop_epochs
            or engine.pruned != oracle.pruned
            or abs(engine.achieved_best_val_accuracy - oracle.achieved_best_val_accuracy) > 1e-12
        ):
            structural_mismatches += 1
            scenario_mismatches += 1
        for trial_index in range(len(order)):
            eng_dec = engine.decisions[trial_index]
            ora_dec = oracle.decisions[trial_index]
            length = max(len(eng_dec), len(ora_dec))
            for epoch in range(length):
                scenario_decisions += 1
                eng_val = eng_dec[epoch] if epoch < len(eng_dec) else None
                ora_val = ora_dec[epoch] if epoch < len(ora_dec) else None
                mismatch = eng_val != ora_val
                if mismatch:
                    scenario_mismatches += 1
                bit = "1" if (eng_val is True) else "0" if (eng_val is False) else "?"
                decision_hash.update(bit.encode())
            decision_hash.update(b",")
        total_decisions += scenario_decisions
        total_mismatches += scenario_mismatches
        family_stats = by_pruner[spec["family"]]
        family_stats["scenarios"] += 1
        family_stats["decisions"] += scenario_decisions
        family_stats["mismatches"] += scenario_mismatches
        rows.append(
            {
                "scenario_id": spec["scenario_id"],
                "family": spec["family"],
                "config_id": spec["config_id"],
                "pruner": config.pruner,
                "task": spec["task"],
                "order_id": spec["order_id"],
                "n_trials": spec["n_trials"],
                "decisions_compared": scenario_decisions,
                "stopped_trials": engine.pruned_trials,
                "mismatches": scenario_mismatches,
            }
        )
    report = {
        "oracle": "direct Optuna 5.1.0 Study.ask / Trial.report / Trial.should_prune / Study.tell",
        "engine": "prunereplay.engine.replay_scenario (Optuna 5.1.0 Study.optimize + pruner)",
        "pinned_optuna": optuna.__version__,
        "independent_scenarios": len(rows),
        "pruners_covered": list(PRUNER_FAMILIES),
        "by_pruner": by_pruner,
        "decisions_compared": total_decisions,
        "decision_mismatches": total_mismatches,
        "structural_mismatches": structural_mismatches,
        "scenario_mismatches": sum(1 for row in rows if row["mismatches"] > 0),
        "decision_digest_sha256": decision_hash.hexdigest(),
        "scenarios": rows,
    }
    return report


# ---------------------------------------------------------------------------
# S3 sweep with per-scenario checkpoints
# ---------------------------------------------------------------------------

_WORKER_DATASET: SelectedDataset | None = None


def _init_sweep_worker(dataset: SelectedDataset) -> None:
    global _WORKER_DATASET
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    _WORKER_DATASET = dataset


def sweep_scenario_id(config_id: str, task: str, order_id: int) -> str:
    return f"{config_id}|{task}|{order_id:02d}"


def checkpoint_path(checkpoint_dir: Path, config_id: str, task: str, order_id: int) -> Path:
    return checkpoint_dir / f"{config_id}__{task}__{order_id:02d}.json"


def _valid_checkpoint(
    path: Path, config_id: str, task: str, order_id: int
) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if (
        record.get("complete") is True
        and record.get("config_id") == config_id
        and record.get("task") == task
        and record.get("order_id") == order_id
        and record.get("scenario_id") == sweep_scenario_id(config_id, task, order_id)
    ):
        return record
    return None


def _run_sweep_job(job: tuple[str, str, int, str]) -> dict[str, Any]:
    config_id, task, order_id, checkpoint = job
    assert _WORKER_DATASET is not None
    item = _WORKER_DATASET.data[task]
    order = deterministic_order(task, order_id, item.curves.shape[0])
    result = replay_scenario(
        item.curves,
        item.times,
        POLICY_BY_ID[config_id],
        task=task,
        order_id=order_id,
        order=order,
        record_decisions=False,
    )
    record = result.to_scenario_report()
    path = Path(checkpoint)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return record


def build_sweep(
    dataset: SelectedDataset,
    checkpoint_dir: Path,
    workers: int,
    resume: bool = True,
) -> dict[str, Any]:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    records: dict[str, dict[str, Any]] = {}
    jobs: list[tuple[str, str, int, str]] = []
    resumed = 0
    task_index = {task: i for i, task in enumerate(TASKS)}
    config_index = {cfg.config_id: i for i, cfg in enumerate(POLICY_CONFIGS)}
    for task in TASKS:
        for cfg in POLICY_CONFIGS:
            for order_id in range(10):
                path = checkpoint_path(checkpoint_dir, cfg.config_id, task, order_id)
                existing = (
                    _valid_checkpoint(path, cfg.config_id, task, order_id) if resume else None
                )
                if existing is not None:
                    records[existing["scenario_id"]] = existing
                    resumed += 1
                else:
                    jobs.append((cfg.config_id, task, order_id, str(path)))

    if jobs:
        if workers <= 1:
            _init_sweep_worker(dataset)
            for job in jobs:
                record = _run_sweep_job(job)
                records[record["scenario_id"]] = record
        else:
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_sweep_worker,
                initargs=(dataset,),
            ) as pool:
                for record in pool.map(_run_sweep_job, jobs, chunksize=1):
                    records[record["scenario_id"]] = record

    expected_ids = {
        sweep_scenario_id(cfg.config_id, task, order_id)
        for task in TASKS
        for cfg in POLICY_CONFIGS
        for order_id in range(10)
    }
    missing_ids = sorted(expected_ids - set(records))
    ordered = sorted(
        records.values(),
        key=lambda r: (task_index[r["task"]], config_index[r["config_id"]], int(r["order_id"])),
    )
    report = {
        "pinned_optuna": optuna.__version__,
        "policies": [cfg.to_dict() for cfg in POLICY_CONFIGS],
        "policy_count": len(POLICY_CONFIGS),
        "tasks": list(TASKS),
        "task_count": len(TASKS),
        "orders": list(range(10)),
        "expected_scenarios": EXPECTED_SWEEP_SCENARIOS,
        "scenarios": ordered,
        "complete_scenarios": len(ordered),
        "missing": len(expected_ids - set(records)),
        "missing_scenario_ids": missing_ids,
        "sweep_digest_sha256": canonical_digest(ordered),
    }
    return report


# ---------------------------------------------------------------------------
# S4 validation
# ---------------------------------------------------------------------------


def build_validation(sweep_report: dict[str, Any]) -> dict[str, Any]:
    report = validate_holdout(sweep_report["scenarios"], tasks=TASKS, configs=POLICY_CONFIGS)
    report["pinned_optuna"] = optuna.__version__
    report["source_sweep_digest_sha256"] = sweep_report["sweep_digest_sha256"]
    return report


# ---------------------------------------------------------------------------
# S5 censoring
# ---------------------------------------------------------------------------


def build_censoring(dataset: SelectedDataset) -> dict[str, Any]:
    studies = generate_artificial_censored_studies(dataset, count=EXPECTED_CENSORED_STUDIES)
    report = audit_censored_studies(studies)
    report["artificial_studies_generated"] = len(studies)
    report["generation_rule"] = (
        "100 deterministic studies (8-16 trials each) over real LCBench curves; each "
        "contains at least one trial whose history is truncated at epoch 5-40 with no "
        "final outcome (state CENSORED), plus a mix of complete trials."
    )
    return report


def main() -> int:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-dir", type=Path, default=default_asset_dir())
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Default: .runtime/checkpoints/sweep",
    )
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--download", action="store_true", help="Download missing pinned assets")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoints")
    args = parser.parse_args()
    checkpoint_dir = args.checkpoint_dir or (
        Path(os.environ.get("PRUNEREPLAY_RUNTIME", ".runtime")) / "checkpoints" / "sweep"
    )

    dataset, dataset_report = build_dataset(args.asset_dir, args.download)
    write_json(args.reports_dir / "dataset.json", dataset_report)
    print(
        f"S1 dataset: tasks={dataset_report['tasks']} curves={dataset_report['curves']} "
        f"observations={dataset_report['observations']}"
    )

    oracle_report = build_oracle(dataset)
    write_json(args.reports_dir / "oracle.json", oracle_report)
    print(
        f"S2 oracle: scenarios={oracle_report['independent_scenarios']} "
        f"decisions={oracle_report['decisions_compared']} "
        f"mismatches={oracle_report['decision_mismatches']}"
    )

    sweep_report = build_sweep(
        dataset, checkpoint_dir, workers=max(1, args.workers), resume=not args.no_resume
    )
    write_json(args.reports_dir / "sweep.json", sweep_report)
    print(
        f"S3 sweep: complete={sweep_report['complete_scenarios']} "
        f"missing={sweep_report['missing']}"
    )

    validation_report = build_validation(sweep_report)
    write_json(args.reports_dir / "validation.json", validation_report)
    print(
        f"S4 validation: qualifying_tasks={validation_report['qualifying_tasks']} "
        f"/ {validation_report['tasks_total']}"
    )

    censoring_report = build_censoring(dataset)
    write_json(args.reports_dir / "censoring.json", censoring_report)
    print(
        f"S5 censoring: studies={censoring_report['studies']} "
        f"flagged={censoring_report['flagged']} "
        f"unconditional={censoring_report['unconditional_guarantees']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
