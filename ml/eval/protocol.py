"""Orchestration of the one-class zero-day evaluation.

Everything is fit ONLY on the normal class (train split). The anomaly/attack
class is used solely for evaluation -- its labels/families are never seen at
fit time. Higher anomaly score = more anomalous throughout.

Pipeline per run:
    1. Fit `NgramTfidf(n, max_features)` on the normal training traces; fit a
       fresh detector (from `detector_factory`) on the transformed matrix.
    2. Split the normal validation traces into calibration + test halves
       (`zero_day_split`, seeded/deterministic).
    3. Score the normal test half and the attack traces.
    4. Compute ROC-AUC / PR-AUC over (test-normal=0, attacks=1).
    5. Per target FPR: pick a threshold from calibration-normal scores, then
       measure FPR (on test-normal), recall (on attacks), per-family recall,
       and the log(recall/fpr) detection lift.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Protocol, Union

import numpy as np

if TYPE_CHECKING:
    from scipy.sparse import csr_matrix

# Feature matrices are either dense arrays or sparse TF-IDF matrices.
FeatureMatrix = Union[np.ndarray, "csr_matrix"]

from ml.eval.metrics import (
    fpr_at_threshold,
    log_recall_over_fpr,
    per_group_recall,
    pr_auc,
    recall_at_threshold,
    roc_auc,
    threshold_at_fpr,
)
from ml.features.tfidf import NgramTfidf


class Detector(Protocol):
    """Minimal duck-typed interface shared by the detector wrappers."""

    def fit(self, X: FeatureMatrix) -> "Detector": ...

    def anomaly_score(self, X: FeatureMatrix) -> np.ndarray: ...


def zero_day_split(
    traces: list[list[int]], seed: int, cal_frac: float = 0.5
) -> tuple[list[list[int]], list[list[int]]]:
    """Deterministically partition normal `traces` into (calibration, test).

    A seeded RNG shuffles the trace indices; the first `round(N * cal_frac)`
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
    """Run the one-class evaluation and return one result row per target FPR.

    Args:
        train_normal: normal traces used to fit the featurizer + detector.
        validation_normal: normal traces split into calibration + test halves.
        attack_traces: held-out anomaly-class traces (evaluation only).
        attack_families: parallel family label per attack trace.
        n: n-gram size for the TF-IDF featurizer.
        max_features: TF-IDF vocabulary cap.
        detector_factory: zero-arg callable returning a FRESH detector, so the
            same protocol runs for IsolationForest, OC-SVM, etc.
        target_fprs: calibration-normal FPR operating points to report.
        seed: seed for the deterministic calibration/test split.

    Returns:
        A list of plain dicts (one per target FPR) with keys: model, n,
        target_fpr, roc_auc, pr_auc, measured_fpr, recall,
        log_recall_over_fpr, per_family_recall.
    """
    if len(attack_traces) != len(attack_families):
        raise ValueError(
            "attack_traces and attack_families must be parallel: got "
            f"{len(attack_traces)} traces vs {len(attack_families)} families"
        )

    # 1. Fit featurizer + detector on the normal training data only.
    featurizer = NgramTfidf(n=n, max_features=max_features)
    X_train = featurizer.fit_transform(train_normal)

    detector = detector_factory()
    detector.fit(X_train)
    model_name = type(detector).__name__

    # 2. Deterministic calibration / test split of the normal validation set.
    cal_normal, test_normal = zero_day_split(validation_normal, seed=seed)

    # 3. Score the normal test half and the attack traces.
    cal_scores = detector.anomaly_score(featurizer.transform(cal_normal))
    test_scores = detector.anomaly_score(featurizer.transform(test_normal))
    attack_scores = detector.anomaly_score(featurizer.transform(attack_traces))

    # 4. Ranking metrics over (test-normal = 0, attacks = 1).
    scores = np.concatenate([test_scores, attack_scores])
    labels = np.concatenate(
        [np.zeros(len(test_scores)), np.ones(len(attack_scores))]
    )
    roc = roc_auc(scores, labels)
    pr = pr_auc(scores, labels)

    # 5. Threshold-based operating points, one row per target FPR.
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
