"""Command-line interface for prunereplay."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import optuna

from . import __version__
from .audit import audit_study
from .dataset import (
    TASKS,
    default_asset_dir,
    ensure_assets,
    load_selected_dataset,
)
from .engine import deterministic_order, replay_scenario
from .importer import import_optuna_sqlite, summarize_imported_studies
from .policies import POLICY_BY_ID, POLICY_CONFIGS


def _cmd_version(_args: argparse.Namespace) -> int:
    print(f"prunereplay {__version__} (optuna {optuna.__version__})")
    return 0


def _cmd_policies(args: argparse.Namespace) -> int:
    payload = [cfg.to_dict() for cfg in POLICY_CONFIGS]
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        for cfg in POLICY_CONFIGS:
            print(f"{cfg.config_id:24s} {cfg.pruner:16s} {json.dumps(cfg.params, sort_keys=True)}")
    return 0


def _cmd_import_study(args: argparse.Namespace) -> int:
    studies = import_optuna_sqlite(args.path)
    summary = summarize_imported_studies(studies)
    summary["study_details"] = [
        {
            "study_id": study.study_id,
            "direction": study.direction,
            "trials": len(study.trials),
            "censored_trials": sum(1 for trial in study.trials if trial.censored),
        }
        for study in studies
    ]
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(
            f"imported {summary['studies']} study(ies), {summary['trials']} trials, "
            f"{summary['censored_trials']} censored/pruned trials (read-only)"
        )
        for detail in summary["study_details"]:
            print(
                f"  {detail['study_id']}: direction={detail['direction']} "
                f"trials={detail['trials']} censored={detail['censored_trials']}"
            )
    return 0


def _cmd_audit_study(args: argparse.Namespace) -> int:
    studies = import_optuna_sqlite(args.path)
    results = [audit_study(study) for study in studies]
    payload = {"studies": len(results), "audits": results}
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        for item in results:
            status = "CENSORED/INCOMPLETE" if item["flagged"] else "complete evidence"
            rec = item["recommendation"]
            print(
                f"{item['study_id']}: {status}; trials={item['trials']} "
                f"censored={item['censored_trials']}; recommendation={rec['status']} "
                f"(unconditional={rec['unconditional']})"
            )
    return 0


def _cmd_replay_lcbench(args: argparse.Namespace) -> int:
    asset_dir = Path(args.asset_dir)
    if args.download:
        ensure_assets(asset_dir, download=True)
    dataset = load_selected_dataset(asset_dir)
    if args.task not in dataset.data:
        print(f"unknown task; choose from {TASKS}", file=sys.stderr)
        return 2
    if args.config not in POLICY_BY_ID:
        print(f"unknown config; choose from {sorted(POLICY_BY_ID)}", file=sys.stderr)
        return 2
    item = dataset.data[args.task]
    order = deterministic_order(args.task, args.order_id, item.curves.shape[0])
    result = replay_scenario(
        item.curves,
        item.times,
        POLICY_BY_ID[args.config],
        task=args.task,
        order_id=args.order_id,
        order=order,
    )
    print(json.dumps(result.to_scenario_report(), indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prunereplay",
        description="Replay Optuna pruning policies on recorded learning curves.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_version = sub.add_parser("version", help="Print versions")
    p_version.set_defaults(func=_cmd_version)

    p_policies = sub.add_parser("policies", help="List the 24 predefined policy configs")
    p_policies.add_argument("--json", action="store_true")
    p_policies.set_defaults(func=_cmd_policies)

    p_import = sub.add_parser("import-study", help="Read-only import of an Optuna SQLite study")
    p_import.add_argument("path", type=Path)
    p_import.add_argument("--json", action="store_true")
    p_import.set_defaults(func=_cmd_import_study)

    p_audit = sub.add_parser(
        "audit-study",
        help="Audit an Optuna SQLite study for censored histories and recommendations",
    )
    p_audit.add_argument("path", type=Path)
    p_audit.add_argument("--json", action="store_true")
    p_audit.set_defaults(func=_cmd_audit_study)

    p_replay = sub.add_parser(
        "replay-lcbench",
        help="Replay one policy/task/order on the pinned LCBench curves",
    )
    p_replay.add_argument("--asset-dir", type=Path, default=default_asset_dir())
    p_replay.add_argument("--task", default="Australian")
    p_replay.add_argument("--config", default="median_s10_w10_n5")
    p_replay.add_argument("--order-id", type=int, default=0)
    p_replay.add_argument("--download", action="store_true")
    p_replay.set_defaults(func=_cmd_replay_lcbench)
    return parser


def main(argv: list[str] | None = None) -> int:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
