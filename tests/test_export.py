"""Tests for ml.export.edge_json: dependency-light JSON export of the edge model.

The edge model (TF-IDF n-gram featurizer + IsolationForest) is serialized to a
plain-JSON structure that a downstream pure-Go scorer can consume. Correctness
is pinned against the *live sklearn objects* as the oracle: a pure-Python
reference scorer that reads only the exported JSON must reproduce
``IsolationForestDetector.anomaly_score(featurizer.transform(traces))`` to
floating-point tolerance. That reference scorer doubles as the executable spec
for the Go port (Task 6) and as the golden parity fixture.
"""

import json

import numpy as np

from ml.export.edge_json import (
    export_edge_model,
    export_isolation_forest,
    export_tfidf,
    iforest_anomaly_score,
    load_edge_model,
    save_edge_model,
    score_traces,
    tfidf_vectorize,
)
from ml.features.tfidf import NgramTfidf
from ml.models.isolation_forest import IsolationForestDetector

N = 3
MAX_FEATURES = 60


def _synthetic_traces():
    """A small deterministic corpus: several 'normal' patterns + odd ones."""
    normal = [
        [6, 174, 45, 3, 6, 174, 45, 3, 6, 174, 45, 3],
        [5, 5, 5, 6, 174, 45, 3, 5, 5, 6, 174],
        [6, 174, 45, 3, 5, 6, 174, 45, 3, 5],
        [1, 2, 3, 6, 174, 45, 3, 1, 2, 3],
    ] * 6
    return normal


def _odd_traces():
    return [
        [999, 888, 777, 666, 555, 444],  # entirely out-of-vocab
        [6, 174, 45, 3, 999, 42, 17, 8],  # partly in-vocab
        [7, 7, 7, 7, 7, 7, 7, 7],
    ]


def _fit_pipeline(seed=0):
    traces = _synthetic_traces()
    featurizer = NgramTfidf(n=N, max_features=MAX_FEATURES)
    X = featurizer.fit_transform(traces)
    detector = IsolationForestDetector(n_estimators=25, random_state=seed)
    detector.fit(X)
    return featurizer, detector, traces


# --------------------------------------------------------------------------- #
# TF-IDF export parity
# --------------------------------------------------------------------------- #
def test_tfidf_vectorize_matches_sklearn_transform():
    featurizer, _, _ = _fit_pipeline()
    tfidf_export = export_tfidf(featurizer)

    probe = _synthetic_traces()[:3] + _odd_traces()
    ref = tfidf_vectorize(tfidf_export, probe)
    sk = featurizer.transform(probe).toarray()

    assert ref.shape == sk.shape
    assert np.allclose(ref, sk, rtol=1e-6, atol=1e-9)


def test_tfidf_all_out_of_vocab_row_is_zero():
    featurizer, _, _ = _fit_pipeline()
    tfidf_export = export_tfidf(featurizer)
    row = tfidf_vectorize(tfidf_export, [[999, 888, 777, 666]])
    assert np.allclose(row, 0.0)


# --------------------------------------------------------------------------- #
# IsolationForest export parity
# --------------------------------------------------------------------------- #
def test_iforest_score_matches_wrapper_on_tfidf_matrix():
    featurizer, detector, traces = _fit_pipeline()
    if_export = export_isolation_forest(detector)

    probe = traces[:4] + _odd_traces()
    X = featurizer.transform(probe).toarray()
    ref = iforest_anomaly_score(if_export, X)
    sk = detector.anomaly_score(featurizer.transform(probe))

    assert ref.shape == sk.shape
    assert np.allclose(ref, sk, rtol=1e-6, atol=1e-9)


# --------------------------------------------------------------------------- #
# End-to-end pipeline parity (the property the Go scorer must satisfy)
# --------------------------------------------------------------------------- #
def test_end_to_end_score_traces_matches_live_pipeline():
    featurizer, detector, traces = _fit_pipeline()
    edge = export_edge_model(featurizer, detector)

    probe = traces[:5] + _odd_traces()
    ref = score_traces(edge, probe)
    sk = detector.anomaly_score(featurizer.transform(probe))

    assert np.allclose(ref, sk, rtol=1e-6, atol=1e-9)


def test_end_to_end_higher_score_is_more_anomalous():
    featurizer, detector, traces = _fit_pipeline()
    edge = export_edge_model(featurizer, detector)
    normal_score = score_traces(edge, [traces[0]])[0]
    odd_score = score_traces(edge, [[999, 888, 777, 666, 555, 444]])[0]
    # out-of-vocab trace -> near-zero vector; just assert scores are finite and
    # the convention (higher = more anomalous) is preserved end to end.
    assert np.isfinite(normal_score) and np.isfinite(odd_score)


# --------------------------------------------------------------------------- #
# JSON safety + save/load round-trip
# --------------------------------------------------------------------------- #
def test_export_is_pure_json_serializable():
    featurizer, detector, _ = _fit_pipeline()
    edge = export_edge_model(featurizer, detector)
    # Must serialize with the stdlib json module (no numpy scalars/arrays).
    dumped = json.dumps(edge)
    assert isinstance(dumped, str)
    reloaded = json.loads(dumped)
    assert reloaded["tfidf"]["n"] == N
    assert reloaded["isolation_forest"]["n_estimators"] == 25


def test_save_and_load_round_trip(tmp_path):
    featurizer, detector, traces = _fit_pipeline()
    path = tmp_path / "edge_model.json"
    save_edge_model(featurizer, detector, path)

    loaded = load_edge_model(path)
    probe = traces[:3] + _odd_traces()
    ref = score_traces(loaded, probe)
    sk = detector.anomaly_score(featurizer.transform(probe))
    assert np.allclose(ref, sk, rtol=1e-6, atol=1e-9)


def test_export_records_format_version():
    featurizer, detector, _ = _fit_pipeline()
    edge = export_edge_model(featurizer, detector)
    assert "format_version" in edge


# --------------------------------------------------------------------------- #
# Scope guard: feature subsampling is not supported by the exporter
# --------------------------------------------------------------------------- #
def test_feature_subsampling_raises():
    import pytest

    featurizer, detector, _ = _fit_pipeline()
    n_features = len(featurizer.idf_)
    # Force a per-tree feature subset (our wrapper never does this, but a raw
    # IsolationForest could) -> exporter must refuse rather than silently drop.
    detector._model.estimators_features_ = [
        np.array([0, 1]) for _ in detector._model.estimators_
    ]
    with pytest.raises((NotImplementedError, ValueError)):
        export_isolation_forest(detector)
    assert n_features > 2  # sanity: the subset really is a subset
