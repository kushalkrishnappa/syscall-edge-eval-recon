"""Data layer for the ADFA-LD syscall trace benchmark.

ADFA-LD (Australian Defence Force Academy Linux Dataset, UNSW/ADFA, 2013) is a
public host-intrusion benchmark. Each sample is one process syscall trace: a
variable-length sequence of integer syscall IDs. The canonical layout rooted at
``root`` is::

    Training_Data_Master/            normal traces
    Validation_Data_Master/          normal traces
    Attack_Data_Master/<Family>_<n>/ attack traces, grouped by attack family

Each trace file is space-separated integer syscall IDs.

This module loads those splits into plain Python int-lists and provides the
stride-1 syscall n-gram sliding-window helpers used by the TF-IDF featurizer.
Nothing here is a training signal on its own; the attack family labels only
support per-family evaluation downstream.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, TypedDict

# Default dataset root: <deliverables>/data/adfa-ld. `parents[1]` of this file
# (deliverables/src/data.py) is the deliverables/ project root, so the default
# resolves correctly no matter what the caller's working directory is.
DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "data" / "adfa-ld"


class TraceMeta(TypedDict):
    """Metadata for a single loaded trace, parallel to its int-list."""

    filename: str
    family: Optional[str]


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
    root: str | Path = DEFAULT_ROOT, split: str = "train", min_length: int = 6
) -> tuple[list[list[int]], list[TraceMeta]]:
    """Load one ADFA-LD split.

    Args:
        root: path to the ADFA-LD dataset root (contains Training_Data_Master,
            Validation_Data_Master, Attack_Data_Master).
        split: one of "train", "validation", "attack".
        min_length: traces shorter than this are skipped (default 6, to support
            n-grams up to n=6).

    Returns:
        (traces, metadata) where traces is a list of int-lists and metadata is a
        parallel list of dicts with keys "filename" and "family" (family is None
        for "train"/"validation", the parsed attack family string for "attack").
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


@dataclass
class AdfaLd:
    """Loaded ADFA-LD dataset: the three splits plus attack family labels.

    Attributes:
        train: normal traces used to fit featurizers and detectors.
        validation: normal traces later split into calibration + test halves.
        attack: held-out anomaly-class traces (evaluation only).
        attack_families: parallel family label per attack trace.
    """

    train: list[list[int]]
    validation: list[list[int]]
    attack: list[list[int]]
    attack_families: list[str]


def load_adfa_ld(root: str | Path = DEFAULT_ROOT, min_length: int = 6) -> AdfaLd:
    """Load all three ADFA-LD splits at once.

    Convenience wrapper over :func:`load_split` returning the normal train,
    normal validation and attack int-sequence lists plus the parallel attack
    family labels. `root` defaults to ``<deliverables>/data/adfa-ld``.
    """
    train, _ = load_split(root, "train", min_length=min_length)
    validation, _ = load_split(root, "validation", min_length=min_length)
    attack, attack_meta = load_split(root, "attack", min_length=min_length)
    families = [m["family"] for m in attack_meta]
    return AdfaLd(
        train=train,
        validation=validation,
        attack=attack,
        attack_families=families,
    )


# --------------------------------------------------------------------------- #
# n-gram sliding-window helpers
# --------------------------------------------------------------------------- #
def trace_to_ngrams(trace: list[int], n: int) -> list[str]:
    """Slide a window of size `n` (stride 1) over `trace`, emitting one
    underscore-joined token per window.

    Example: trace=[6, 174, 45, 3], n=3 -> ["6_174_45", "174_45_3"]

    Returns an empty list if `trace` is shorter than `n`.
    """
    if n <= 0:
        raise ValueError(f"n must be a positive integer, got {n}")
    if len(trace) < n:
        return []
    return [
        "_".join(str(token) for token in trace[i : i + n])
        for i in range(len(trace) - n + 1)
    ]


def trace_to_document(trace: list[int], n: int) -> str:
    """Space-joined n-grams for `trace` -- the TF-IDF "document" form."""
    return " ".join(trace_to_ngrams(trace, n))
