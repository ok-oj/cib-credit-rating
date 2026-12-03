"""Dataset download via the Kaggle CLI.

The CSV is not committed: the dataset is redistributed under its own licence
on Kaggle, so the repo ships a fetch step instead of a copy.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from cib_credit_rating.data import DEFAULT_DATA_FILE

DATASET = "kirtandelwadia/corporate-credit-rating-with-financial-ratios"
RAW_DIR = DEFAULT_DATA_FILE.parent
TARGET_NAME = DEFAULT_DATA_FILE.name


def kaggle_available() -> bool:
    return shutil.which("kaggle") is not None


def fetch(dataset: str = DATASET, dest_dir: Path = RAW_DIR) -> Path:
    """Download and unzip the dataset; return the CSV path."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / TARGET_NAME
    if target.exists():
        print(f"already present: {target}")
        return target

    if not kaggle_available():
        raise SystemExit(
            "the kaggle CLI is not on PATH. Install it with `uv tool install kaggle`, "
            "put ~/.kaggle/kaggle.json in place, then re-run."
        )

    archive = dest_dir / f"{dataset.split('/')[-1]}.zip"
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", dataset, "-p", str(dest_dir)],
        check=True,
    )
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(dest_dir)
    archive.unlink(missing_ok=True)

    if not target.exists():
        raise SystemExit(
            f"expected {TARGET_NAME} after extraction, got {list(dest_dir.iterdir())}"
        )
    return target


def main() -> int:
    path = fetch()
    print(f"dataset ready: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
