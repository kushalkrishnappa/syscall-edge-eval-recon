"""One-class zero-day evaluation: metrics, protocol and operating points.

Everything downstream is fit ONLY on the normal class. The anomaly/attack class
is used solely for evaluation. Conventions used throughout:

    * higher score = more anomalous
    * label 1      = anomaly class, label 0 = normal class
    * "above threshold" always means *strictly* greater than the threshold.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Callable, Protocol, Union

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from src.features import NgramTfidf

if TYPE_CHECKING:
    from scipy.sparse import csr_matrix

FeatureMatrix = Union[np.ndarray, "csr_matrix"]


# --------------------------------------------------------------------------- #
# Ranking metrics
# --------------------------------------------------------------------------- #
def roc_auc(scores, labels) -> float:
    """Area under the ROC curve for anomaly `scores` vs binary `labels`."""
    return float(roc_auc_score(labels, scores))


def pr_auc(scores, labels) -> float:
    """Average precision (area under the precision-recall curve)."""
    return float(average_precision_score(labels, scores))


# --------------------------------------------------------------------------- #
# Threshold / operating-point primitives
# --------------------------------------------------------------------------- #
def threshold_at_fpr(cal_normal_scores, target_fpr: float) -> float:
    """Threshold whose strict-exceedance rate on calibration-normal scores
    approximates `target_fpr`.

    Uses the ``(1 - target_fpr)`` empirical quantile of the calibration-normal
    score distribution, so about a `target_fpr` fraction of normal scores lie
    strictly above it.

    Raises:
        ValueError: if `cal_normal_scores` is empty.
    """
    scores = np.asarray(cal_normal_scores)
    if scores.size == 0:
        raise ValueError(
            "cal_normal_scores must be non-empty to compute a threshold quantile"
        )
    return float(np.quantile(scores, 1.0 - target_fpr))


def fpr_at_threshold(normal_scores, threshold: float) -> float:
    """False-positive rate: fraction of normal scores strictly above `threshold`."""
    scores = np.asarray(normal_scores)
    return float(np.mean(scores > threshold))


def recall_at_threshold(anomaly_scores, threshold: float) -> float:
    """Recall: fraction of anomaly scores strictly above `threshold`."""
    scores = np.asarray(anomaly_scores)
    return float(np.mean(scores > threshold))


def log_recall_over_fpr(recall: float, fpr: float) -> float:
    """``log(recall / fpr)`` -- a single "detection lift" figure of merit.

    Guarded edge cases:
        * recall == 0 and fpr == 0  -> nan   (undefined 0/0)
        * fpr == 0 and recall > 0   -> +inf  (detections, no false alarms)
        * recall == 0 and fpr > 0   -> -inf  (false alarms, no detections)
    """
    if recall == 0.0 and fpr == 0.0:
        return math.nan
    if fpr == 0.0:
        return math.inf
    if recall == 0.0:
        return -math.inf
    return math.log(recall / fpr)


def per_group_recall(anomaly_scores, groups, threshold: float) -> dict[str, float]:
    """Recall within each group label (e.g. attack family).

    Returns a dict mapping each distinct group label -> recall within that
    group. Key order is deterministic: first-seen order of `groups`.
    """
    scores = np.asarray(anomaly_scores)
    groups = np.asarray(groups, dtype=object)
    result: dict[str, float] = {}
    for group in dict.fromkeys(groups.tolist()):  # preserve first-seen order
        mask = groups == group
        result[group] = float(np.mean(scores[mask] > threshold))
    return result


def operating_point_metrics(scores, labels, threshold: float) -> dict:
    """Confusion matrix + accuracy/precision/recall/F1 at a fixed `threshold`.

    Predicted positive = score strictly above `threshold`. `labels` uses the
    project convention (1 = anomaly/positive, 0 = normal/negative).

    Returns a dict with keys accuracy, precision, recall, f1 and
    confusion_matrix (``[[TN, FP], [FN, TP]]``). This is how the project
    produces classifier-style metrics WITHOUT ever training a supervised model:
    a one-class anomaly score is simply thresholded.
    """
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    pred = scores > threshold

    pos = labels == 1
    neg = ~pos
    tp = int(np.sum(pred & pos))
    fp = int(np.sum(pred & neg))
    fn = int(np.sum(~pred & pos))
    tn = int(np.sum(~pred & neg))

    total = tn + fp + fn + tp
    acc = (tn + tp) / total if total else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


# --------------------------------------------------------------------------- #
# Zero-day protocol
# --------------------------------------------------------------------------- #
class Detector(Protocol):
    """Minimal duck-typed interface shared by the detector wrappers."""

    def fit(self, X: FeatureMatrix) -> "Detector": ...

    def anomaly_score(self, X: FeatureMatrix) -> np.ndarray: ...


def zero_day_split(
    traces: list[list[int]], seed: int, cal_frac: float = 0.5
) -> tuple[list[list[int]], list[list[int]]]:
    """Deterministically partition normal `traces` into (calibration, test).

    A seeded RNG shuffles the trace indices; the first ``round(N * cal_frac)``
    go to calibration, the remainder to test. Same seed => same partition.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(traces))
    n_cal = int(round(len(traces) * cal_frac))
    cal_idx = order[:n_cal]
    test_idx = order[n_cal:]
    cal = [traces[i] for i in cal_idx]
    test = [traces[i] for i in test_idx]
    return cal, test


def run_edge_eval(
    train_normal: list[list[int]],
    validation_normal: list[list[int]],
    attack_traces: list[list[int]],
    attack_families: list[str],
    *,
    n: int,
    max_features: int,
    detector_factory: Callable[[], Detector],
    target_fprs: list[float],
    seed: int,
) -> list[dict]:
    """Run the one-class edge evaluation, one result row per target FPR.

    Pipeline: fit ``NgramTfidf(n, max_features)`` and a fresh detector on the
    normal training traces; split the normal validation traces into
    calibration + test halves (seeded); score the normal test half and the
    attack traces; compute ROC-AUC / PR-AUC over (test-normal=0, attacks=1);
    per target FPR pick a threshold from calibration-normal scores and measure
    FPR (on test-normal), recall (on attacks), per-family recall and the
    ``log(recall/fpr)`` detection lift.

    Returns a list of dicts with keys: model, n, target_fpr, roc_auc, pr_auc,
    measured_fpr, recall, log_recall_over_fpr, per_family_recall.
    """
    if len(attack_traces) != len(attack_families):
        raise ValueError(
            "attack_traces and attack_families must be parallel: got "
            f"{len(attack_traces)} traces vs {len(attack_families)} families"
        )

    featurizer = NgramTfidf(n=n, max_features=max_features)
    X_train = featurizer.fit_transform(train_normal)

    detector = detector_factory()
    detector.fit(X_train)
    model_name = type(detector).__name__

    cal_normal, test_normal = zero_day_split(validation_normal, seed=seed)

    cal_scores = detector.anomaly_score(featurizer.transform(cal_normal))
    test_scores = detector.anomaly_score(featurizer.transform(test_normal))
    attack_scores = detector.anomaly_score(featurizer.transform(attack_traces))

    scores = np.concatenate([test_scores, attack_scores])
    labels = np.concatenate(
        [np.zeros(len(test_scores)), np.ones(len(attack_scores))]
    )
    roc = roc_auc(scores, labels)
    pr = pr_auc(scores, labels)

    rows: list[dict] = []
    for target_fpr in target_fprs:
        threshold = threshold_at_fpr(cal_scores, target_fpr)
        measured_fpr = fpr_at_threshold(test_scores, threshold)
        recall = recall_at_threshold(attack_scores, threshold)
        rows.append(
            {
                "model": model_name,
                "n": n,
                "target_fpr": target_fpr,
                "roc_auc": roc,
                "pr_auc": pr,
                "measured_fpr": measured_fpr,
                "recall": recall,
                "log_recall_over_fpr": log_recall_over_fpr(recall, measured_fpr),
                "per_family_recall": per_group_recall(
                    attack_scores, attack_families, threshold
                ),
            }
        )
    return rows
