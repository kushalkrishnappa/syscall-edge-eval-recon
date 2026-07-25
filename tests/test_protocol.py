"""Tests for ml.eval.protocol: the one-class zero-day evaluation orchestration.

Runs end-to-end on the tiny synthetic fixture tree (tests/fixtures/adfa_mini/).
Tiny data => assert structure / sanity / determinism, NOT accuracy values.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from ml.data.adfa import load_split
from ml.eval.protocol import run_edge_eval, zero_day_split
from ml.models.isolation_forest import IsolationForestDetector
from ml.models.ocsvm import OneClassSVMDetector

FIXTURES_ROOT = Path(__file__).parent / "fixtures" / "adfa_mini"

EXPECTED_KEYS = {
    "model",
    "n",
    "target_fpr",
    "roc_auc",
    "pr_auc",
    "measured_fpr",
    "recall",
    "log_recall_over_fpr",
    "per_family_recall",
}

DETECTOR_FACTORIES = {
    "isolation_forest": lambda: IsolationForestDetector(random_state=0),
    "ocsvm": lambda: OneClassSVMDetector(),
}


def _load_fixture():
    train, _ = load_split(FIXTURES_ROOT, "train")
    validation, _ = load_split(FIXTURES_ROOT, "validation")
    attack, attack_meta = load_split(FIXTURES_ROOT, "attack")
    attack_families = [m["family"] for m in attack_meta]
    return train, validation, attack, attack_families


# --- zero_day_split --------------------------------------------------------


def test_zero_day_split_partitions_without_overlap():
    traces = [[i, i, i, i, i, i] for i in range(6)]
    cal, test = zero_day_split(traces, seed=0, cal_frac=0.5)

    assert len(cal) + len(test) == len(traces)
    assert len(cal) == 3
    # No trace appears in both halves; together they cover the input.
    combined = sorted(cal + test)
    assert combined == sorted(traces)


def test_zero_day_split_is_deterministic():
    traces = [[i, i, i, i, i, i] for i in range(6)]
    a = zero_day_split(traces, seed=42)
    b = zero_day_split(traces, seed=42)
    assert a == b


def test_zero_day_split_seed_changes_partition():
    traces = [[i, i, i, i, i, i] for i in range(10)]
    cal0, _ = zero_day_split(traces, seed=0)
    cal1, _ = zero_day_split(traces, seed=1)
    # Extremely unlikely to be identical for different seeds on 10 items.
    assert cal0 != cal1


# --- run_edge_eval ---------------------------------------------------------


@pytest.mark.parametrize("factory_name", list(DETECTOR_FACTORIES))
def test_run_edge_eval_row_structure_and_ranges(factory_name):
    train, validation, attack, families = _load_fixture()

    rows = run_edge_eval(
        train,
        validation,
        attack,
        families,
        n=3,
        max_features=50,
        detector_factory=DETECTOR_FACTORIES[factory_name],
        target_fprs=[0.05],
        seed=0,
    )

    assert isinstance(rows, list)
    assert len(rows) == 1  # one target_fpr => one row
    row = rows[0]

    assert set(row) == EXPECTED_KEYS
    assert isinstance(row["model"], str)
    assert row["n"] == 3
    assert row["target_fpr"] == 0.05

    for key in ("roc_auc", "pr_auc", "measured_fpr", "recall"):
        assert 0.0 <= row[key] <= 1.0, f"{key}={row[key]} out of [0,1]"

    # log_recall_over_fpr is a float (may be +-inf / nan by design).
    assert isinstance(row["log_recall_over_fpr"], float)


@pytest.mark.parametrize("factory_name", list(DETECTOR_FACTORIES))
def test_run_edge_eval_per_family_recall_covers_fixture_groups(factory_name):
    train, validation, attack, families = _load_fixture()

    rows = run_edge_eval(
        train,
        validation,
        attack,
        families,
        n=3,
        max_features=50,
        detector_factory=DETECTOR_FACTORIES[factory_name],
        target_fprs=[0.05],
        seed=0,
    )
    pfr = rows[0]["per_family_recall"]

    assert set(pfr) == {"Adduser", "Hydra_FTP", "Web_Shell"}
    assert all(0.0 <= v <= 1.0 for v in pfr.values())


def test_run_edge_eval_multiple_target_fprs_one_row_each():
    train, validation, attack, families = _load_fixture()

    rows = run_edge_eval(
        train,
        validation,
        attack,
        families,
        n=3,
        max_features=50,
        detector_factory=DETECTOR_FACTORIES["isolation_forest"],
        target_fprs=[0.05, 0.1],
        seed=0,
    )
    assert len(rows) == 2
    assert [r["target_fpr"] for r in rows] == [0.05, 0.1]


def test_run_edge_eval_rejects_mismatched_attack_lengths():
    train, validation, attack, families = _load_fixture()

    with pytest.raises(ValueError):
        run_edge_eval(
            train,
            validation,
            attack,
            families[:-1],  # one fewer family than attack traces
            n=3,
            max_features=50,
            detector_factory=DETECTOR_FACTORIES["isolation_forest"],
            target_fprs=[0.05],
            seed=0,
        )


def _deep_equal(a, b) -> bool:
    if isinstance(a, dict):
        return set(a) == set(b) and all(_deep_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_deep_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and math.isnan(a):
        return isinstance(b, float) and math.isnan(b)
    return a == b


@pytest.mark.parametrize("factory_name", list(DETECTOR_FACTORIES))
def test_run_edge_eval_is_deterministic(factory_name):
    train, validation, attack, families = _load_fixture()

    kwargs = dict(
        n=3,
        max_features=50,
        detector_factory=DETECTOR_FACTORIES[factory_name],
        target_fprs=[0.05],
        seed=0,
    )
    rows1 = run_edge_eval(train, validation, attack, families, **kwargs)
    rows2 = run_edge_eval(train, validation, attack, families, **kwargs)

    assert _deep_equal(rows1, rows2)
