#!/usr/bin/env python3
"""Assemble the CS5100 submission and zip it.

This script lives at the project root and uses only the standard library. It
stages a clean copy of the project into

    submission/AI_Project_KushalKrishnappa_DeepakRamesh/

and then zips that staged folder into

    AI_Project_KushalKrishnappa_DeepakRamesh.zip

next to this script. The zip root is the AI_Project_... folder itself, so
unzipping recreates a single self-contained project directory. Every path is
resolved relative to this file, so the script keeps working after the folder is
exported somewhere else.

Included from the project root:
    README.md, requirements.txt, conftest.py, src/, scripts/, tests/,
    notebook/, report/ (report.pdf, report.md, results.json, figures/) and
    slides/ (whatever .pptx files are present).

Excluded anywhere in the tree:
    data/, submission/, __pycache__, .ipynb_checkpoints, .pytest_cache, *.pyc,
    *.zip, the REFERENCE_* reference inputs, "Final Project Details_revised-1.pdf"
    and rubric.png.
"""

from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

# This file sits at the project root (deliverables/).
PROJECT_ROOT = Path(__file__).resolve().parent

SUBMISSION_NAME = "AI_Project_KushalKrishnappa_DeepakRamesh"
SUBMISSION_DIR = PROJECT_ROOT / "submission"
STAGE_DIR = SUBMISSION_DIR / SUBMISSION_NAME
ZIP_PATH = PROJECT_ROOT / f"{SUBMISSION_NAME}.zip"

# Top-level items copied into the staged folder. A missing entry is skipped with
# a note so a not-yet-built piece does not break the build. conftest.py is
# included because the tests import ``src`` through it.
INCLUDE_TOP_LEVEL = (
    "README.md",
    "requirements.txt",
    "conftest.py",
    "src",
    "scripts",
    "tests",
    "notebook",
    "report",
)

# slides/ is handled on its own: only the .pptx deck is shipped, not the
# builder script or any caches.
SLIDES_DIR_NAME = "slides"

# Directory names pruned anywhere in the tree while copying.
EXCLUDE_DIR_NAMES = frozenset(
    {
        "data",
        "submission",
        "__pycache__",
        ".ipynb_checkpoints",
        ".pytest_cache",
    }
)

# File suffixes pruned anywhere in the tree.
EXCLUDE_SUFFIXES = frozenset({".pyc", ".zip"})

# Exact file names (the provided reference inputs) pruned anywhere in the tree.
EXCLUDE_FILE_NAMES = frozenset(
    {
        "Final Project Details_revised-1.pdf",
        "rubric.png",
    }
)


def _should_skip(name: str) -> bool:
    """True if a file or directory ``name`` must be excluded from staging."""
    if name in EXCLUDE_DIR_NAMES or name in EXCLUDE_FILE_NAMES:
        return True
    if name.startswith("REFERENCE_"):
        return True
    return any(name.endswith(suffix) for suffix in EXCLUDE_SUFFIXES)


def _ignore(_dir: str, names: list[str]) -> set[str]:
    """shutil.copytree ignore callback applying the exclusion rules."""
    return {name for name in names if _should_skip(name)}


def _stage_slides() -> None:
    """Copy only the .pptx deck(s) from slides/, warn if none are present."""
    source = PROJECT_ROOT / SLIDES_DIR_NAME
    destination = STAGE_DIR / SLIDES_DIR_NAME
    destination.mkdir(parents=True, exist_ok=True)

    if not source.is_dir():
        print(f"  warning: '{SLIDES_DIR_NAME}/' not found, shipped empty.")
        return

    decks = sorted(source.glob("*.pptx"))
    if not decks:
        print(
            f"  warning: no .pptx found in '{SLIDES_DIR_NAME}/', shipped empty."
        )
        return

    for deck in decks:
        shutil.copy2(deck, destination / deck.name)
        print(f"  slides: {deck.name}")


def _stage() -> None:
    """Build a clean staged copy of the project under STAGE_DIR."""
    if SUBMISSION_DIR.exists():
        shutil.rmtree(SUBMISSION_DIR)
    STAGE_DIR.mkdir(parents=True)

    for entry_name in INCLUDE_TOP_LEVEL:
        source = PROJECT_ROOT / entry_name
        destination = STAGE_DIR / entry_name

        if not source.exists():
            print(f"  note: '{entry_name}' not found, skipping.")
            continue

        if source.is_dir():
            shutil.copytree(source, destination, ignore=_ignore)
        else:
            shutil.copy2(source, destination)

    _stage_slides()


def _zip_stage() -> None:
    """Zip STAGE_DIR so the archive root is the AI_Project_... folder."""
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(STAGE_DIR.rglob("*")):
            arcname = path.relative_to(SUBMISSION_DIR)
            zf.write(path, arcname)


def _human_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0:
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TB"


def _print_listing() -> None:
    """Print the top-level contents of the staged folder and the file count."""
    top_level = sorted(
        p.name + ("/" if p.is_dir() else "") for p in STAGE_DIR.iterdir()
    )
    file_count = sum(1 for p in STAGE_DIR.rglob("*") if p.is_file())

    print("\nStaged folder contents (top level):")
    for name in top_level:
        print(f"  {name}")
    print(f"\nTotal files staged: {file_count}")


def main() -> int:
    print(f"Staging submission under {STAGE_DIR} ...")
    _stage()
    _print_listing()

    print(f"\nWriting zip to {ZIP_PATH} ...")
    _zip_stage()

    if not ZIP_PATH.is_file():
        print("Failed to create the submission zip.", file=sys.stderr)
        return 1

    print("\nSubmission zip created.")
    print(f"  path: {ZIP_PATH}")
    print(f"  size: {_human_size(ZIP_PATH.stat().st_size)}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
