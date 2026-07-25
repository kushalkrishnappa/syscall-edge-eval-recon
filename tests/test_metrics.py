"""Tests for ml.eval.metrics: pure scoring functions with hand-computed goldens.

Convention throughout: higher score = more anomalous; label 1 = anomaly,
0 = normal.
"""

import math

import numpy as np

from ml.eval.metrics import (
    fpr_at_threshold,
    log_recall_over_fpr,
    per_group_recall,
    pr_auc,
    recall_at_threshold,
    roc_auc,
    threshold_at_fpr,
)


# --- roc_auc / pr_auc ------------------------------------------------------


def test_roc_auc_perfect_separation():
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1])
    assert roc_auc(scores, labels) == 1.0


def test_roc_auc_inverted_separation_is_zero():
    scores = np.array([0.9, 0.8, 0.2, 0.1])
    labels = np.array([0, 0, 1, 1])
    assert roc_auc(scores, labels) == 0.0


def test_pr_auc_perfect_separation():
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1])
    assert pr_auc(scores, labels) == 1.0


# --- threshold_at_fpr ------------------------------------------------------


def test_threshold_at_fpr_matches_quantile():
    cal = np.arange(10.0)  # [0,1,...,9]
    # np.quantile(cal, 0.9) == 8.1 with default linear interpolation.
    thr = threshold_at_fpr(cal, target_fpr=0.1)
    assert math.isclose(thr, 8.1)
    # And the measured fpr on the calibration set is ~target.
    assert math.isclose(fpr_at_threshold(cal, thr), 0.1)


def test_threshold_at_fpr_zero_targets_max():
    cal = np.arange(10.0)
    thr = threshold_at_fpr(cal, target_fpr=0.0)
    assert thr == 9.0
    assert fpr_at_threshold(cal, thr) == 0.0


# --- fpr_at_threshold / recall_at_threshold --------------------------------


def test_fpr_at_threshold_strictly_above():
    normal = np.array([1.0, 2.0, 3.0, 4.0])
    assert fpr_at_threshold(normal, threshold=2.5) == 0.5


def test_recall_at_threshold_strictly_above():
    anomaly = np.array([1.0, 2.0, 3.0, 4.0])
    assert recall_at_threshold(anomaly, threshold=2.0) == 0.5  # 3,4 above; 2 excluded


def test_boundary_value_not_counted():
    # A score exactly equal to the threshold is NOT above it.
    assert recall_at_threshold(np.array([5.0, 5.0]), threshold=5.0) == 0.0
    assert fpr_at_threshold(np.array([5.0, 5.0]), threshold=5.0) == 0.0


# --- log_recall_over_fpr ---------------------------------------------------


def test_log_recall_over_fpr_normal_case():
    assert math.isclose(log_recall_over_fpr(0.5, 0.1), math.log(5.0))


def test_log_recall_over_fpr_zero_fpr_is_plus_inf():
    # Perfect: caught anomalies with no false positives -> +inf (best).
    assert log_recall_over_fpr(0.5, 0.0) == float("inf")


def test_log_recall_over_fpr_zero_recall_is_minus_inf():
    # Missed everything but raised false alarms -> -inf (worst).
    assert log_recall_over_fpr(0.0, 0.1) == float("-inf")


def test_log_recall_over_fpr_both_zero_is_nan():
    assert math.isnan(log_recall_over_fpr(0.0, 0.0))


# --- per_group_recall ------------------------------------------------------


def test_per_group_recall_small_labeled_set():
    scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    groups = ["a", "a", "b", "b", "b"]
    result = per_group_recall(scores, groups, threshold=2.5)

    assert set(result) == {"a", "b"}
    assert result["a"] == 0.0  # neither a-score (1,2) exceeds 2.5
    assert result["b"] == 1.0  # all b-scores (3,4,5) exceed 2.5
