"""Loader for the ADFA-LD syscall trace dataset.

Expects the canonical ADFA-LD layout rooted at `root`:

    Training_Data_Master/            normal traces
    Validation_Data_Master/          normal traces
    Attack_Data_Master/<Family>_<n>/ attack traces, grouped by attack family

Each trace file is space-separated integer syscall IDs.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TypedDict


class TraceMeta(TypedDict):
    """Metadata for a single loaded trace, parallel to its int-list."""

    filename: str
    family: str | None


_SPLIT_DIRS = {
    "train": "Training_Data_Master",
    "validation": "Validation_Data_Master",
    "attack": "Attack_Data_Master",
}

_ATTACK_DIR_RE = re.compile(r"^(?P<family>.+)_(?P<index>\d+)$")


def parse_attack_family(dirname: str) -> str:
    """Parse the attack family name out of an Attack_Data_Master subdirectory
    name, e.g. "Adduser_3" -> "Adduser", "Hydra_FTP_2" -> "Hydra_FTP".

    Raises ValueError if `dirname` does not end in "_<digits>".
    """
    match = _ATTACK_DIR_RE.match(dirname)
    if not match:
        raise ValueError(
            f"Cannot parse attack family from directory name '{dirname}': "
            "expected '<Family>_<index>' (e.g. 'Adduser_1')"
        )
    return match.group("family")


def _parse_trace_file(path: Path) -> list[int]:
    tokens = path.read_text(encoding="utf-8").split()
    try:
        return [int(tok) for tok in tokens]
    except ValueError as exc:
        raise ValueError(
            f"Malformed trace file {path}: expected space-separated integer "
            f"syscall IDs, found non-integer token ({exc})"
        ) from exc


def load_split(
    root: str | Path, split: str, min_length: int = 6
) -> tuple[list[list[int]], list[TraceMeta]]:
    """Load one ADFA-LD split.

    Args:
        root: path to the ADFA-LD dataset root (contains Training_Data_Master,
            Validation_Data_Master, Attack_Data_Master).
        split: one of "train", "validation", "attack".
        min_length: traces shorter than this are skipped (default 6, to
            support n-grams up to n=6).

    Returns:
        (traces, metadata) where traces is a list of int-lists and metadata
        is a parallel list of dicts with keys "filename" and "family"
        (family is None for "train"/"validation", the parsed attack family
        string for "attack").
    """
    if split not in _SPLIT_DIRS:
        raise ValueError(
            f"Unknown split '{split}': expected one of {sorted(_SPLIT_DIRS)}"
        )

    root = Path(root)
    split_dir = root / _SPLIT_DIRS[split]
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    traces: list[list[int]] = []
    metadata: list[TraceMeta] = []

    if split == "attack":
        attack_dirs = sorted(p for p in split_dir.iterdir() if p.is_dir())
        for attack_dir in attack_dirs:
            family = parse_attack_family(attack_dir.name)
            for trace_file in sorted(attack_dir.glob("*.txt")):
                if not trace_file.is_file():
                    continue
                trace = _parse_trace_file(trace_file)
                if len(trace) < min_length:
                    continue
                traces.append(trace)
                metadata.append({"filename": trace_file.name, "family": family})
    else:
        for trace_file in sorted(split_dir.glob("*.txt")):
            if not trace_file.is_file():
                continue
            trace = _parse_trace_file(trace_file)
            if len(trace) < min_length:
                continue
            traces.append(trace)
            metadata.append({"filename": trace_file.name, "family": None})

    return traces, metadata
