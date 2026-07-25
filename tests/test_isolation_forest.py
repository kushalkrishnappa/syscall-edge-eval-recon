"""Tests for ml.models.isolation_forest: IsolationForestDetector wrapper.

One-class: fit on normal points only; higher anomaly_score = more anomalous.
"""

import numpy as np

from ml.models.isolation_forest import IsolationForestDetector


def _normal_cluster(seed: int = 0, n: int = 100) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(loc=0.0, scale=0.05, size=(n, 2))


def test_outlier_scores_higher_than_inlier():
    X = _normal_cluster()
    det = IsolationForestDetector(random_state=0)
    det.fit(X)

    inlier = np.array([[0.0, 0.0]])
    outlier = np.array([[10.0, 10.0]])

    inlier_score = det.anomaly_score(inlier)[0]
    outlier_score = det.anomaly_score(outlier)[0]

    assert outlier_score > inlier_score


def test_anomaly_score_returns_ndarray_of_right_length():
    X = _normal_cluster()
    det = IsolationForestDetector(random_state=0).fit(X)

    scores = det.anomaly_score(X)
    assert isinstance(scores, np.ndarray)
    assert scores.shape == (len(X),)


def test_deterministic_with_fixed_random_state():
    X = _normal_cluster()
    query = np.array([[5.0, -5.0], [0.0, 0.0]])

    s1 = IsolationForestDetector(random_state=0).fit(X).anomaly_score(query)
    s2 = IsolationForestDetector(random_state=0).fit(X).anomaly_score(query)

    assert np.allclose(s1, s2)
