from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from prunereplay.dataset import (
    ASSET_MANIFEST,
    NUM_EPOCHS,
    TASKS,
    AssetError,
    SelectedDataset,
    TaskCurves,
    _complete_mask,
    asset_url,
    build_dataset_report,
    default_asset_dir,
    ensure_assets,
    sha256_file,
    verify_assets,
)


def test_pinned_manifest_matches_synetune_revision_and_size() -> None:
    assert set(ASSET_MANIFEST) == {
        "configspace.json",
        "fidelities_values.npy",
        "fidelityspace.json",
        "hyperparameters.parquet",
        "metadata.json",
        "objectives_evaluations.npy",
    }
    size, sha = ASSET_MANIFEST["objectives_evaluations.npy"]
    assert size == 98_000_128
    assert sha == "fbbea3f237479c1ca59c6814230a34f65ce1697d25b2ba6e520fe5f6c6312f98"
    assert "995af6f66f6036c038191cd9ee7e7ce844440922" in asset_url(
        "objectives_evaluations.npy"
    )
    assert len(TASKS) == 8
    assert NUM_EPOCHS == 50


def test_complete_mask_requires_finite_positive_monotonic_observations() -> None:
    good = np.zeros((4, 1, 50, 7), dtype=np.float32)
    good[:, :, :, 0] = 50.0
    good[:, :, :, 6] = np.arange(1, 51, dtype=np.float32)[None, None, :]
    mask = _complete_mask(good)
    assert mask.tolist() == [True, True, True, True]

    with_nan = good.copy()
    with_nan[1, 0, 10, 0] = np.nan
    assert _complete_mask(with_nan).tolist() == [True, False, True, True]

    decreasing_time = good.copy()
    decreasing_time[2, 0, 20, 6] = 0.0
    assert _complete_mask(decreasing_time).tolist() == [True, True, False, True]

    zero_time = good.copy()
    zero_time[3, 0, 0, 6] = 0.0
    assert _complete_mask(zero_time).tolist() == [True, True, True, False]


def test_task_curves_rejects_wrong_shape() -> None:
    with pytest.raises(ValueError, match="bad curve shape"):
        TaskCurves(
            task="Australian",
            curves=np.zeros((10, 50)),
            times=np.ones((10, 50)),
            curve_indices=tuple(range(10)),
        )
    with pytest.raises(ValueError, match="bad time shape"):
        TaskCurves(
            task="Australian",
            curves=np.zeros((256, 50)),
            times=np.ones((256, 49)),
            curve_indices=tuple(range(256)),
        )


def test_verify_assets_reports_missing_files_on_empty_dir(tmp_path: Path) -> None:
    verification = verify_assets(tmp_path)
    assert all(item["exists"] is False for item in verification.values())
    assert all(item["sha256_ok"] is False for item in verification.values())


def test_ensure_assets_without_download_raises_helpful_error(tmp_path: Path) -> None:
    with pytest.raises(AssetError, match="missing/unverified"):
        ensure_assets(tmp_path, download=False)


def test_sha256_file_hashes_contents(tmp_path: Path) -> None:
    import hashlib

    path = tmp_path / "sample.txt"
    path.write_bytes(b"prunereplay")
    assert sha256_file(path) == hashlib.sha256(b"prunereplay").hexdigest()


def test_build_dataset_report_counts_from_loaded_curves() -> None:
    data = {}
    for task in TASKS:
        curves = np.full((256, 50), 80.0)
        curves[:, 1:] = 80.0
        times = np.cumsum(np.ones((256, 50)), axis=1)
        data[task] = TaskCurves(
            task=task,
            curves=curves,
            times=times,
            curve_indices=tuple(range(256)),
        )
    verification = {
        name: {
            "exists": True,
            "size_ok": True,
            "sha256_ok": True,
            "sha256": sha,
        }
        for name, (_size, sha) in ASSET_MANIFEST.items()
    }
    dataset = SelectedDataset(tasks=TASKS, data=data, asset_verification=verification)
    assert dataset.num_curves == 2048
    assert dataset.num_observations == 102400
    report = build_dataset_report(dataset)
    assert report["tasks"] == 8
    assert report["curves"] == 2048
    assert report["observations"] == 102400
    assert all(
        item["curves"] == 256 and item["epochs"] == 50
        for item in report["per_task"].values()
    )
    assert all(item["complete"] for item in report["per_task"].values())
    assert all(entry["verified"] for entry in report["manifest"].values())


def test_default_asset_dir_honours_runtime_environment(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PRUNEREPLAY_RUNTIME", str(tmp_path / "rt"))
    assert default_asset_dir() == tmp_path / "rt" / "lcbench_synetune"
