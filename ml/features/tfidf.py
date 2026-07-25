"""TF-IDF over syscall n-gram tokens, fit on the normal class only.

Each trace is turned into a "document" of space-joined n-gram tokens (via
`ml.data.ngrams.trace_to_document`), then vectorized with a scikit-learn
`TfidfVectorizer` configured with explicit, export-friendly parameters so the
learned vocabulary and IDF weights can later be serialized deterministically.

The vectorizer treats each n-gram token (e.g. ``"6_174_45"``) as a single
opaque word -- ``token_pattern=r"(?u)\\S+"`` splits only on whitespace, so the
underscores inside a token are preserved.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

from ml.data.ngrams import trace_to_document


class NgramTfidf:
    """TF-IDF vectorizer over stride-1 syscall n-gram tokens.

    Args:
        n: n-gram window size (passed to `trace_to_document`).
        max_features: keep only the top-`max_features` tokens by corpus
            frequency (the `TfidfVectorizer` cap).

    Attributes (populated after `fit`/`fit_transform`):
        vocabulary_: dict mapping token string -> feature column index.
        idf_: 1-D numpy array of inverse-document-frequency weights, aligned
            with the column indices in `vocabulary_`.
    """

    def __init__(self, n: int, max_features: int) -> None:
        self.n = n
        self.max_features = max_features
        self._vectorizer = TfidfVectorizer(
            analyzer="word",
            token_pattern=r"(?u)\S+",
            lowercase=False,
            norm="l2",
            use_idf=True,
            smooth_idf=True,
            sublinear_tf=False,
            max_features=max_features,
        )

    def _documents(self, traces: list[list[int]]) -> list[str]:
        return [trace_to_document(trace, self.n) for trace in traces]

    def fit(self, traces: list[list[int]]) -> "NgramTfidf":
        """Learn the vocabulary and IDF weights from `traces` (normal only)."""
        self._vectorizer.fit(self._documents(traces))
        return self

    def transform(self, traces: list[list[int]]) -> sp.csr_matrix:
        """Vectorize `traces` into an L2-normalized TF-IDF sparse matrix."""
        return self._vectorizer.transform(self._documents(traces))

    def fit_transform(self, traces: list[list[int]]) -> sp.csr_matrix:
        """`fit` then `transform` in one pass (matches sklearn semantics)."""
        return self._vectorizer.fit_transform(self._documents(traces))

    @property
    def vocabulary_(self) -> dict[str, int]:
        # Cast values to plain ``int``: sklearn stores column indices as
        # ``numpy.int64``, which ``json.dumps`` cannot serialize. A later
        # step exports this mapping to JSON.
        return {
            token: int(idx)
            for token, idx in self._vectorizer.vocabulary_.items()
        }

    @property
    def idf_(self) -> np.ndarray:
        return self._vectorizer.idf_
