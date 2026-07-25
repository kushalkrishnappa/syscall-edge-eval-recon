"""Pure evaluation metrics on anomaly-score arrays.

Conventions used everywhere in this module:
    * higher score  = more anomalous
    * label 1       = anomaly class, label 0 = normal class
    * "above threshold" always means *strictly* greater than the threshold.
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def roc_auc(scores, labels) -> float:
    """Area under the ROC curve for anomaly `scores` vs binary `labels`."""
    return float(roc_auc_score(labels, scores))


def pr_auc(scores, labels) -> float:
    """Average precision (area under the precision-recall curve)."""
    return float(average_precision_score(labels, scores))


def threshold_at_fpr(cal_normal_scores, target_fpr: float) -> float:
    """Threshold whose strict-exceedance rate on calibration-normal scores
    approximates `target_fpr`.

    Uses the `(1 - target_fpr)` empirical quantile of the calibration-normal
    score distribution, so about a `target_fpr` fraction of normal scores lie
    strictly above it.
    """
    return float(np.quantile(np.asarray(cal_normal_scores), 1.0 - target_fpr))


def fpr_at_threshold(normal_scores, threshold: float) -> float:
    """False-positive rate: fraction of normal scores strictly above `threshold`."""
    scores = np.asarray(normal_scores)
    return float(np.mean(scores > threshold))


def recall_at_threshold(anomaly_scores, threshold: float) -> float:
    """Recall: fraction of anomaly scores strictly above `threshold`."""
    scores = np.asarray(anomaly_scores)
    return float(np.mean(scores > threshold))


def log_recall_over_fpr(recall: float, fpr: float) -> float:
    """`log(recall / fpr)` -- a single "detection lift" figure of merit.

    Guarded edge cases (documented and tested):
        * recall == 0 and fpr == 0  -> nan   (undefined 0/0)
        * fpr == 0    and recall > 0 -> +inf (best: detections, no false alarms)
        * recall == 0 and fpr > 0    -> -inf (worst: false alarms, no detections)
    """
    if recall == 0.0 and fpr == 0.0:
        return math.nan
    if fpr == 0.0:
        return math.inf
    if recall == 0.0:
        return -math.inf
    return math.log(recall / fpr)


def per_group_recall(anomaly_scores, groups, threshold: float) -> dict[str, float]:
    """Recall within each group label.

    Args:
        anomaly_scores: scores for the anomaly-class samples.
        groups: parallel sequence of group labels (e.g. attack families).
        threshold: decision threshold (strict exceedance = detected).

    Returns:
        dict mapping each distinct group label -> recall within that group.
    """
    scores = np.asarray(anomaly_scores)
    groups = np.asarray(groups, dtype=object)
    result: dict[str, float] = {}
    for group in dict.fromkeys(groups.tolist()):  # preserve first-seen order
        mask = groups == group
        result[group] = float(np.mean(scores[mask] > threshold))
    return result
