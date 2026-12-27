"""Pinned SyneTune LCBench asset handling and import.

The SyneTune blackbox-repository LCBench representation is pinned to one commit
and every file is verified by SHA-256 before use.  Assets are cached in an
ignored runtime directory (``.runtime/lcbench_synetune`` by default).

The objective array has shape ``(35 tasks, 2000 configs, 1 seed, 50 epochs, 7
objectives)``.  Objective columns follow ``metadata.json``'s
``objectives_names``: val_accuracy, val_balanced_accuracy, val_cross_entropy,
test_accuracy, test_balanced_accuracy, test_cross_entropy, time.  ``time`` is
cumulative elapsed training time in seconds at each epoch.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_REVISION = "995af6f66f6036c038191cd9ee7e7ce844440922"
DATASET_REPO = "synetune/blackbox-repository"
BASE_URL = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/{REPO_REVISION}/lcbench"

TASKS: tuple[str, ...] = (
    "Australian",
    "Fashion-MNIST",
    "adult",
    "credit-g",
    "vehicle",
    "segment",
    "phoneme",
    "bank-marketing",
)

CURVES_PER_TASK = 256
NUM_EPOCHS = 50

# name -> (size_bytes, sha256)
ASSET_MANIFEST: dict[str, tuple[int, str]] = {
    "configspace.json": (
        1051,
        "66d186073a483ee5aa9110e46b7ab90bc31acc7ee2492247fd3a1a790ca59654",
    ),
    "fidelities_values.npy": (
        528,
        "d57242b769a0b7675d8ee144d2ef055612d821dccdaa05eba6387da354f6c307",
    ),
    "fidelityspace.json": (
        128,
        "b8e08d1321b42bd222b88c9f81edc06e3d46cfc582630cf0fce6ed278f4f5ac6",
    ),
    "hyperparameters.parquet": (
        71522,
        "5df235a9b0699134fc10bad0f12c120020267ac255d8f2b80b0fba379abd4db1",
    ),
    "metadata.json": (
        751,
        "2bbd2db4ffcdc9c90a26027c935b420f80865abf8779dd7638096d5b9bd3c505",
    ),
    "objectives_evaluations.npy": (
        98000128,
        "fbbea3f237479c1ca59c6814230a34f65ce1697d25b2ba6e520fe5f6c6312f98",
    ),
}


class AssetError(RuntimeError):
    """Raised when pinned LCBench assets are missing or fail verification."""


def default_asset_dir() -> Path:
    root = Path(os.environ.get("PRUNEREPLAY_RUNTIME", ".runtime"))
    return root / "lcbench_synetune"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def asset_url(name: str) -> str:
    return f"{BASE_URL}/{name}"


def verify_assets(asset_dir: Path) -> dict[str, dict[str, Any]]:
    """Verify every pinned file in *asset_dir* against size and SHA-256."""
    result: dict[str, dict[str, Any]] = {}
    for name, (size, expected_sha) in ASSET_MANIFEST.items():
        path = asset_dir / name
        if not path.exists():
            result[name] = {
                "exists": False,
                "size_ok": False,
                "sha256_ok": False,
                "sha256": None,
            }
            continue
        actual_size = path.stat().st_size
        actual_sha = sha256_file(path)
        result[name] = {
            "exists": True,
            "size_ok": actual_size == size,
            "sha256_ok": actual_sha == expected_sha,
            "sha256": actual_sha,
            "size": actual_size,
        }
    return result


def assets_verified(asset_dir: Path) -> bool:
    return all(
        item["exists"] and item["size_ok"] and item["sha256_ok"]
        for item in verify_assets(asset_dir).values()
    )


def download_assets(asset_dir: Path, timeout: float = 300.0) -> None:
    """Download pinned assets atomically, skipping files that already verify."""
    asset_dir.mkdir(parents=True, exist_ok=True)
    existing = verify_assets(asset_dir)
    for name, (size, expected_sha) in ASSET_MANIFEST.items():
        target = asset_dir / name
        if existing[name]["sha256_ok"]:
            continue
        tmp = target.with_suffix(target.suffix + ".part")
        url = asset_url(name)
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "prunereplay/0.1"})
                with urllib.request.urlopen(request, timeout=timeout) as response, tmp.open(
                    "wb"
                ) as out:
                    while True:
                        chunk = response.read(1 << 20)
                        if not chunk:
                            break
                        out.write(chunk)
                if tmp.stat().st_size != size:
                    tmp.unlink(missing_ok=True)
                    raise AssetError(f"size mismatch for {name} from {url}")
                if sha256_file(tmp) != expected_sha:
                    tmp.unlink(missing_ok=True)
                    raise AssetError(f"SHA-256 mismatch for {name} from {url}")
                os.replace(tmp, target)
                last_error = None
                break
            except (OSError, urllib.error.URLError) as exc:
                tmp.unlink(missing_ok=True)
                last_error = exc
                if attempt < 2:
                    time.sleep(2.0 * (attempt + 1))
        if last_error is not None:
            raise AssetError(f"failed to download {name} from {url}: {last_error}") from last_error


def ensure_assets(asset_dir: Path, download: bool = False) -> dict[str, dict[str, Any]]:
    """Verify assets, optionally downloading missing/corrupt pinned files."""
    verification = verify_assets(asset_dir)
    if not all(
        item["exists"] and item["size_ok"] and item["sha256_ok"]
        for item in verification.values()
    ):
        if not download:
            missing = [name for name, item in verification.items() if not item["sha256_ok"]]
            raise AssetError(
                f"pinned LCBench assets missing/unverified in {asset_dir}: {missing}. "
                "Run `uv run python experiments/fetch_lcbench.py` or pass --download."
            )
        download_assets(asset_dir)
        verification = verify_assets(asset_dir)
    if not all(
        item["exists"] and item["size_ok"] and item["sha256_ok"]
        for item in verification.values()
    ):
        raise AssetError(f"pinned LCBench assets failed verification in {asset_dir}")
    return verification


@dataclass(frozen=True)
class TaskCurves:
    """Selected complete learning curves for one LCBench task."""

    task: str
    curves: np.ndarray  # shape (curves, epochs), final validation accuracy (%)
    times: np.ndarray  # shape (curves, epochs), cumulative elapsed seconds
    curve_indices: tuple[int, ...]  # original LCBench config indices

    def __post_init__(self) -> None:
        if self.curves.shape != (CURVES_PER_TASK, NUM_EPOCHS):
            raise ValueError(f"bad curve shape for {self.task}: {self.curves.shape}")
        if self.times.shape != (CURVES_PER_TASK, NUM_EPOCHS):
            raise ValueError(f"bad time shape for {self.task}: {self.times.shape}")


@dataclass(frozen=True)
class SelectedDataset:
    """The eight named tasks with 256 complete curves each."""

    tasks: tuple[str, ...]
    data: dict[str, TaskCurves]
    asset_verification: dict[str, dict[str, Any]]

    @property
    def num_curves(self) -> int:
        return sum(item.curves.shape[0] for item in self.data.values())

    @property
    def num_observations(self) -> int:
        return sum(item.curves.size for item in self.data.values())


def _complete_mask(objectives: np.ndarray) -> np.ndarray:
    val_acc = objectives[:, 0, :, 0]
    elapsed = objectives[:, 0, :, 6]
    return (
        np.isfinite(val_acc).all(axis=1)
        & np.isfinite(elapsed).all(axis=1)
        & (elapsed > 0).all(axis=1)
        & (np.diff(elapsed, axis=1) >= 0).all(axis=1)
    )


def load_selected_dataset(asset_dir: Path) -> SelectedDataset:
    """Import the first 256 complete recorded curves from each of 8 tasks."""
    verification = ensure_assets(asset_dir, download=False)
    metadata = json.loads((asset_dir / "metadata.json").read_text())
    objective_names = metadata["objectives_names"]
    if objective_names[:1] != ["val_accuracy"] or objective_names[6] != "time":
        raise AssetError(f"unexpected objectives_names: {objective_names}")
    task_names = metadata["task_names"]
    objectives = np.load(asset_dir / "objectives_evaluations.npy", allow_pickle=False)
    if objectives.shape != (35, 2000, 1, 50, 7):
        raise AssetError(f"unexpected objectives shape: {objectives.shape}")

    selected: dict[str, TaskCurves] = {}
    for task in TASKS:
        if task not in task_names:
            raise AssetError(f"task {task!r} missing from metadata")
        task_index = task_names.index(task)
        task_objectives = objectives[task_index]
        mask = _complete_mask(task_objectives)
        complete_indices = np.flatnonzero(mask)
        if complete_indices.size < CURVES_PER_TASK:
            raise AssetError(
                f"task {task!r} has only {complete_indices.size} complete curves, "
                f"need {CURVES_PER_TASK}"
            )
        chosen = complete_indices[:CURVES_PER_TASK]
        curves = np.asarray(task_objectives[chosen, 0, :, 0], dtype=np.float64)
        times = np.asarray(task_objectives[chosen, 0, :, 6], dtype=np.float64)
        selected[task] = TaskCurves(
            task=task,
            curves=curves,
            times=times,
            curve_indices=tuple(int(i) for i in chosen),
        )
    return SelectedDataset(tasks=TASKS, data=selected, asset_verification=verification)


def build_dataset_report(dataset: SelectedDataset) -> dict[str, Any]:
    """Build the checked-in S1 evidence report from a loaded dataset."""
    per_task: dict[str, Any] = {}
    for task in dataset.tasks:
        item = dataset.data[task]
        final = item.curves[:, -1]
        full_time = item.times[:, -1]
        per_task[task] = {
            "curves": int(item.curves.shape[0]),
            "epochs": int(item.curves.shape[1]),
            "observations": int(item.curves.size),
            "complete": bool(
                np.isfinite(item.curves).all()
                and np.isfinite(item.times).all()
                and (np.diff(item.times, axis=1) >= 0).all()
            ),
            "curve_index_first": int(item.curve_indices[0]),
            "curve_index_last": int(item.curve_indices[-1]),
            "final_val_accuracy_min": round(float(final.min()), 6),
            "final_val_accuracy_max": round(float(final.max()), 6),
            "final_val_accuracy_best": round(float(final.max()), 6),
            "full_time_total_s": round(float(full_time.sum()), 6),
            "full_time_median_s": round(float(np.median(full_time)), 6),
            "full_time_min_s": round(float(full_time.min()), 6),
            "full_time_max_s": round(float(full_time.max()), 6),
        }
    manifest = {
        name: {
            "url": asset_url(name),
            "size": size,
            "sha256": sha,
            "verified": bool(
                dataset.asset_verification.get(name, {}).get("sha256_ok", False)
            ),
        }
        for name, (size, sha) in ASSET_MANIFEST.items()
    }
    return {
        "dataset": "SyneTune LCBench blackbox-repository representation",
        "repo": DATASET_REPO,
        "revision": REPO_REVISION,
        "selection_rule": (
            "For each named task, take the first 256 curves in canonical LCBench "
            "configuration order that have finite validation accuracy and finite, "
            "positive, non-decreasing cumulative elapsed time at all 50 epochs."
        ),
        "epochs_per_curve": NUM_EPOCHS,
        "tasks": len(dataset.tasks),
        "task_names": list(dataset.tasks),
        "curves": int(dataset.num_curves),
        "observations": int(dataset.num_observations),
        "manifest": manifest,
        "per_task": per_task,
    }
