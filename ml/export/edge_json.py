"""Plain-JSON export of the edge model (TF-IDF + IsolationForest) + a reference
scorer that reproduces the live sklearn pipeline from the exported JSON alone.

Why JSON (not just ONNX): the edge tier runs inside a Go agent that scores
syscall windows on the hot path. IsolationForest scoring is a dependency-light
tree traversal, so exporting the raw trees + the TF-IDF vocabulary/IDF lets the
agent score with hand-written Go and no ML runtime. The pure-Python
:func:`score_traces` below is both the parity oracle for tests and the
executable specification the Go port must match.

Scope: the exporter supports the edge model as this project builds it — a
full-feature IsolationForest (no per-tree feature subsampling) over a
TF-IDF(``norm="l2"``, ``sublinear_tf=False``) featurizer. Configurations
outside that (e.g. ``max_features < 1.0`` on the forest) are refused rather than
silently mis-exported.

Honest note on accuracy: notebook 02 found IsolationForest degenerate on this
sparse TF-IDF representation (ROC-AUC ~0.5); OC-SVM / the deep backends carry
the detection accuracy in the offline science. This export exists to
demonstrate faithful **train/serve plumbing** for the runtime prototype, not to
ship an accurate edge detector.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ml.data.ngrams import trace_to_ngrams

FORMAT_VERSION = 1


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
def export_tfidf(featurizer) -> dict:
    """Serialize a fitted :class:`ml.features.tfidf.NgramTfidf` to a dict.

    ``vocabulary`` maps each n-gram token to its column index and ``idf`` is the
    per-column IDF weight (aligned to those indices); both come from the
    featurizer's public, already-JSON-safe attributes.
    """
    return {
        "type": "tfidf",
        "n": int(featurizer.n),
        "vocabulary": featurizer.vocabulary_,  # {token: int col}, JSON-safe
        "idf": [float(v) for v in featurizer.idf_],
        "norm": "l2",
        "sublinear_tf": False,
    }


def export_isolation_forest(detector) -> dict:
    """Serialize a fitted :class:`ml.models.isolation_forest.IsolationForestDetector`.

    Each tree is exported as parallel node arrays (``feature``, ``threshold``,
    ``children_left``, ``children_right``, ``n_node_samples``) — exactly what an
    isolation-path traversal needs. ``max_samples`` is the per-tree subsample
    size used for the average-path-length normalization.

    Raises:
        NotImplementedError: if the forest uses per-tree feature subsampling
            (``max_features < 1.0``); the JSON scorer assumes every tree indexes
            the full feature vector.
    """
    model = detector._model
    n_features = int(model.n_features_in_)

    full = np.arange(n_features)
    for feats in model.estimators_features_:
        if len(feats) != n_features or not np.array_equal(np.asarray(feats), full):
            raise NotImplementedError(
                "per-tree feature subsampling (max_features < 1.0) is not "
                "supported by the JSON exporter; the scorer assumes full-feature "
                "trees"
            )

    trees = []
    for est in model.estimators_:
        t = est.tree_
        trees.append({
            "feature": t.feature.astype(int).tolist(),
            "threshold": t.threshold.astype(float).tolist(),
            "children_left": t.children_left.astype(int).tolist(),
            "children_right": t.children_right.astype(int).tolist(),
            "n_node_samples": t.n_node_samples.astype(int).tolist(),
        })

    return {
        "type": "isolation_forest",
        "n_estimators": len(trees),
        "max_samples": int(model.max_samples_),
        "n_features": n_features,
        "trees": trees,
    }


def export_edge_model(featurizer, detector) -> dict:
    """Combined edge-model export: TF-IDF featurizer + IsolationForest."""
    return {
        "format_version": FORMAT_VERSION,
        "tfidf": export_tfidf(featurizer),
        "isolation_forest": export_isolation_forest(detector),
    }


def save_edge_model(featurizer, detector, path) -> dict:
    """Export the edge model and write it to `path` as JSON. Returns the dict."""
    edge = export_edge_model(featurizer, detector)
    Path(path).write_text(json.dumps(edge))
    return edge


def load_edge_model(path) -> dict:
    """Load an edge-model JSON file previously written by :func:`save_edge_model`."""
    return json.loads(Path(path).read_text())


# --------------------------------------------------------------------------- #
# Reference scorer (parity oracle + Go spec)
# --------------------------------------------------------------------------- #
def tfidf_vectorize(tfidf_export: dict, traces) -> np.ndarray:
    """Vectorize `traces` to a dense TF-IDF matrix from the exported TF-IDF dict.

    Reproduces ``TfidfVectorizer(norm="l2", sublinear_tf=False)``: term frequency
    is the raw n-gram count, each column is weighted by its IDF, then the row is
    L2-normalized. Rows with no in-vocabulary tokens stay all-zero (as sklearn
    leaves them). Output shape is ``(len(traces), n_features)``.
    """
    vocab = tfidf_export["vocabulary"]
    idf = np.asarray(tfidf_export["idf"], dtype=float)
    n = tfidf_export["n"]
    n_features = len(idf)

    out = np.zeros((len(traces), n_features), dtype=float)
    for r, trace in enumerate(traces):
        counts: dict[int, int] = {}
        for tok in trace_to_ngrams(list(trace), n):
            col = vocab.get(tok)
            if col is not None:
                counts[col] = counts.get(col, 0) + 1
        if not counts:
            continue
        row = out[r]
        for col, c in counts.items():
            row[col] = c * idf[col]
        norm = float(np.sqrt(np.dot(row, row)))
        if norm > 0.0:
            row /= norm
    return out


def _average_path_length(n_samples_leaf: np.ndarray) -> np.ndarray:
    """Average unsuccessful-search path length c(n) — matches sklearn exactly."""
    n = np.asarray(n_samples_leaf, dtype=float)
    out = np.zeros(n.shape, dtype=float)
    mask_1 = n <= 1.0
    mask_2 = n == 2.0
    rest = ~(mask_1 | mask_2)
    out[mask_2] = 1.0
    out[rest] = (
        2.0 * (np.log(n[rest] - 1.0) + np.euler_gamma)
        - 2.0 * (n[rest] - 1.0) / n[rest]
    )
    return out  # mask_1 stays 0.0


def _node_depths(children_left: np.ndarray, children_right: np.ndarray) -> np.ndarray:
    """Depth (edges from root) of every node, from the child-index arrays."""
    depths = np.zeros(len(children_left), dtype=float)
    stack = [(0, 0.0)]
    while stack:
        node, d = stack.pop()
        depths[node] = d
        if children_left[node] != -1:  # internal node
            stack.append((children_left[node], d + 1.0))
            stack.append((children_right[node], d + 1.0))
    return depths


def _tree_apply(tree: dict, X: np.ndarray) -> np.ndarray:
    """Leaf-node index reached by each row of `X` (sklearn ``tree_.apply``).

    At each internal node go left iff ``X[:, feature] <= threshold``.
    """
    cl = np.asarray(tree["children_left"])
    cr = np.asarray(tree["children_right"])
    feat = np.asarray(tree["feature"])
    thr = np.asarray(tree["threshold"], dtype=float)

    node = np.zeros(X.shape[0], dtype=np.intp)
    while True:
        internal = cl[node] != -1
        if not internal.any():
            break
        cur = node[internal]
        go_left = X[internal, feat[cur]] <= thr[cur]
        node[internal] = np.where(go_left, cl[cur], cr[cur])
    return node


def iforest_anomaly_score(if_export: dict, X: np.ndarray) -> np.ndarray:
    """Anomaly score per row of `X` (higher = more anomalous).

    Reproduces ``IsolationForestDetector.anomaly_score`` = ``-score_samples``:
    for each tree, sum the leaf depth plus the leaf's average-path-length
    correction; normalize by ``n_estimators * c(max_samples)``; score is
    ``2 ** (-mean_depth_ratio)``.
    """
    X = np.asarray(X, dtype=float)
    trees = if_export["trees"]
    depths = np.zeros(X.shape[0], dtype=float)
    for tree in trees:
        leaves = _tree_apply(tree, X)
        node_depth = _node_depths(
            np.asarray(tree["children_left"]), np.asarray(tree["children_right"])
        )
        n_node_samples = np.asarray(tree["n_node_samples"])
        depths += node_depth[leaves] + _average_path_length(n_node_samples[leaves])

    apl_max = _average_path_length(np.array([if_export["max_samples"]]))[0]
    denominator = len(trees) * apl_max
    return np.power(2.0, -depths / denominator)


def score_traces(edge_export: dict, traces) -> np.ndarray:
    """End-to-end edge score per trace from the exported edge model.

    Equivalent to
    ``IsolationForestDetector.anomaly_score(featurizer.transform(traces))`` on
    the live objects, computed from the JSON export alone. Higher = more
    anomalous.
    """
    X = tfidf_vectorize(edge_export["tfidf"], traces)
    return iforest_anomaly_score(edge_export["isolation_forest"], X)
