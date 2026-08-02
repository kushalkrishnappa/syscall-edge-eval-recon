#!/usr/bin/env python3
"""Download the ADFA-LD syscall trace dataset into deliverables/data/adfa-ld/.

ADFA-LD (Australian Defence Force Academy Linux Dataset, UNSW/ADFA, 2013) is a
public academic HIDS benchmark. This script fetches it from the labelled GitHub
mirror:

    https://github.com/verazuo/a-labelled-version-of-the-ADFA-LD-dataset

and lays it out at:

    deliverables/data/adfa-ld/Training_Data_Master/    normal traces (~833 files)
    deliverables/data/adfa-ld/Validation_Data_Master/  normal traces (~4372 files)
    deliverables/data/adfa-ld/Attack_Data_Master/<Family>_<n>/  attack (~746 total)

The dataset is never committed to the repo (deliverables/data/ is gitignored).
Re-running this script is a no-op if the expected layout is already present.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

DATASET_URL = (
    "https://raw.githubusercontent.com/verazuo/"
    "a-labelled-version-of-the-ADFA-LD-dataset/master/ADFA-LD.zip"
)
MIRROR_URL = (
    "https://github.com/verazuo/a-labelled-version-of-the-ADFA-LD-dataset"
)

# scripts/download_data.py -> deliverables/ is parents[1]; data lives under it.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TARGET_DIR = PROJECT_ROOT / "data" / "adfa-ld"

TRAIN_DIR = "Training_Data_Master"
VALIDATION_DIR = "Validation_Data_Master"
ATTACK_DIR = "Attack_Data_Master"
REQUIRED_SUBDIRS = (TRAIN_DIR, VALIDATION_DIR, ATTACK_DIR)


def _manual_instructions() -> str:
    return (
        "\nCould not download ADFA-LD automatically.\n"
        "Please download it manually:\n"
        f"  1. Visit {MIRROR_URL}\n"
        "  2. Download ADFA-LD.zip (or clone the repo) and unzip it.\n"
        f"  3. Place its contents at: {TARGET_DIR}\n"
        "     so that the following layout exists:\n"
        f"       {TARGET_DIR / TRAIN_DIR}/\n"
        f"       {TARGET_DIR / VALIDATION_DIR}/\n"
        f"       {TARGET_DIR / ATTACK_DIR}/<Family>_<n>/\n"
    )


def _count_files(directory: Path) -> int:
    return sum(1 for p in directory.rglob("*") if p.is_file())


def _layout_present(target: Path) -> bool:
    """True if target already has all required subdirs, each non-empty."""
    if not target.is_dir():
        return False
    return all(
        (target / sub).is_dir() and _count_files(target / sub) > 0
        for sub in REQUIRED_SUBDIRS
    )


def _verify_layout(target: Path) -> dict[str, int]:
    """Verify the canonical layout exists under `target`; return trace counts."""
    counts: dict[str, int] = {}
    for sub in REQUIRED_SUBDIRS:
        sub_path = target / sub
        if not sub_path.is_dir():
            raise RuntimeError(f"Expected directory missing after setup: {sub_path}")
        counts[sub] = _count_files(sub_path)
        if counts[sub] == 0:
            raise RuntimeError(f"Directory is empty after setup: {sub_path}")

    attack_subdirs = [p for p in (target / ATTACK_DIR).iterdir() if p.is_dir()]
    if not attack_subdirs:
        raise RuntimeError(
            f"{target / ATTACK_DIR} has no attack-family subdirectories"
        )

    return counts


def _download_and_extract(target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="adfa-ld-download-") as tmp:
        tmp_path = Path(tmp)
        zip_path = tmp_path / "ADFA-LD.zip"

        request = urllib.request.Request(
            DATASET_URL, headers={"User-Agent": "syscall-anomaly-dataset-fetch"}
        )
        with urllib.request.urlopen(request, timeout=60) as response, open(
            zip_path, "wb"
        ) as fh:
            shutil.copyfileobj(response, fh)

        extract_dir = tmp_path / "extracted"
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(extract_dir)

        # The archive's root is a top-level "ADFA-LD/" directory containing the
        # three canonical split folders.
        extracted_root = extract_dir / "ADFA-LD"
        if not extracted_root.is_dir():
            raise RuntimeError(
                f"Unexpected archive layout: '{extracted_root.name}' not found "
                "in downloaded ADFA-LD.zip"
            )

        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(extracted_root), str(target))


def main() -> int:
    if _layout_present(TARGET_DIR):
        print(f"ADFA-LD already present at {TARGET_DIR}, skipping download.")
    else:
        print(f"Downloading ADFA-LD from {DATASET_URL} ...")
        try:
            _download_and_extract(TARGET_DIR)
        except (
            urllib.error.URLError,
            TimeoutError,
            OSError,
            zipfile.BadZipFile,
            RuntimeError,
        ) as exc:
            print(
                f"Failed to download or extract ADFA-LD: {exc}", file=sys.stderr
            )
            print(_manual_instructions(), file=sys.stderr)
            return 1

    try:
        counts = _verify_layout(TARGET_DIR)
    except RuntimeError as exc:
        print(f"Dataset layout verification failed: {exc}", file=sys.stderr)
        print(_manual_instructions(), file=sys.stderr)
        return 1

    print("ADFA-LD layout verified:")
    for sub in REQUIRED_SUBDIRS:
        print(f"  {sub}: {counts[sub]} trace files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
