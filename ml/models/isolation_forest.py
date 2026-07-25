"""Isolation Forest anomaly detector (thin sklearn wrapper).

One-class usage: fit on the normal class only. `anomaly_score` returns a
higher-is-more-anomalous score by negating sklearn's `score_samples` (whose
convention is higher = more normal).
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest


class IsolationForestDetector:
    """Detector exposing the shared `.fit(X)` / `.anomaly_score(X)` interface.

    Args mirror the relevant `sklearn.ensemble.IsolationForest` parameters.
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

    def fit(self, X) -> "IsolationForestDetector":
        self._model.fit(X)
        return self

    def anomaly_score(self, X) -> np.ndarray:
        """Higher = more anomalous (negated `score_samples`)."""
        return -self._model.score_samples(X)
