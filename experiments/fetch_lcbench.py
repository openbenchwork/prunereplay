#!/usr/bin/env python
"""Download and SHA-256 verify the pinned SyneTune LCBench representation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prunereplay.dataset import (  # noqa: E402
    ASSET_MANIFEST,
    asset_url,
    default_asset_dir,
    ensure_assets,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-dir", type=Path, default=default_asset_dir())
    parser.add_argument("--no-download", action="store_true", help="Only verify existing assets")
    args = parser.parse_args()
    verification = ensure_assets(args.asset_dir, download=not args.no_download)
    total = 0
    for name, (size, _sha) in sorted(ASSET_MANIFEST.items()):
        item = verification[name]
        total += item.get("size", size)
        print(
            f"{name}: ok sha256={item['sha256']} size={item.get('size', size)} "
            f"url={asset_url(name)}"
        )
    print(f"verified {len(ASSET_MANIFEST)} files, {total} bytes in {args.asset_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
