"""One-Class SVM anomaly detector (thin sklearn wrapper).

One-class usage: fit on the normal class only. `anomaly_score` returns a
higher-is-more-anomalous score by negating sklearn's `decision_function`
(whose convention is positive = inlier, negative = outlier).
"""

from __future__ import annotations

import numpy as np
from sklearn.svm import OneClassSVM


class OneClassSVMDetector:
    """Detector exposing the shared `.fit(X)` / `.anomaly_score(X)` interface.

    Args mirror the relevant `sklearn.svm.OneClassSVM` parameters.
    """

    def __init__(
        self,
        nu: float = 0.1,
        kernel: str = "rbf",
        gamma: str | float = "scale",
    ) -> None:
        self._model = OneClassSVM(nu=nu, kernel=kernel, gamma=gamma)

    def fit(self, X) -> "OneClassSVMDetector":
        self._model.fit(X)
        return self

    def anomaly_score(self, X) -> np.ndarray:
        """Higher = more anomalous (negated `decision_function`)."""
        return -self._model.decision_function(X)
