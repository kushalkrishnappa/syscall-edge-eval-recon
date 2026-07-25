"""Isolation Forest anomaly detector (thin sklearn wrapper).

One-class usage: fit on the normal class only. `anomaly_score` returns a
higher-is-more-anomalous score by negating sklearn's `score_samples` (whose
convention is higher = more normal).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Union

import numpy as np
from sklearn.ensemble import IsolationForest

if TYPE_CHECKING:
    from scipy.sparse import csr_matrix

# Feature matrices are either dense arrays or sparse TF-IDF matrices.
FeatureMatrix = Union[np.ndarray, "csr_matrix"]


class IsolationForestDetector:
    """Detector exposing the shared `.fit(X)` / `.anomaly_score(X)` interface.

    Args mirror the relevant `sklearn.ensemble.IsolationForest` parameters.

    Note on `contamination`: it does NOT affect `anomaly_score`. This wrapper
    scores with `-score_samples`, which is independent of `contamination`;
    that parameter only influences sklearn's `predict()` / `offset_` (the
    hard inlier/outlier decision), which this wrapper does not use. The
    parameter is retained so callers can still configure the underlying model.
    """

    def __init__(
        self,
        n_estimators: int = 200,
        max_samples: str | int | float = "auto",
        contamination: str | float = "auto",
        random_state: int = 0,
    ) -> None:
        self._model = IsolationForest(
            n_estimators=n_estimators,
            max_samples=max_samples,
            contamination=contamination,
            random_state=random_state,
        )

    def fit(self, X: FeatureMatrix) -> "IsolationForestDetector":
        self._model.fit(X)
        return self

    def anomaly_score(self, X: FeatureMatrix) -> np.ndarray:
        """Higher = more anomalous (negated `score_samples`)."""
        return -self._model.score_samples(X)
