"""Unit tests for the standalone syscall anomaly-detection pipeline.

These exercise the small, deterministic pieces of ``src`` on tiny synthetic
data so they run in well under a second and need no dataset download:
    * n-gram sliding-window correctness
    * TF-IDF matrix shape and L2 normalization
    * vocabulary reservation / UNK handling
    * metric sanity (perfect separation, thresholding, operating point)
    * the zero-day protocol running end-to-end on synthetic traces
    * IsolationForest / OC-SVM fit + score shapes and sign convention
"""

from __future__ import annotations

import numpy as np
import pytest

from src import data, evaluation, features, models


# --------------------------------------------------------------------------- #
# n-grams
# --------------------------------------------------------------------------- #
def test_trace_to_ngrams_basic():
    assert data.trace_to_ngrams([6, 174, 45, 3], 3) == ["6_174_45", "174_45_3"]


def test_trace_to_ngrams_short_trace_is_empty():
    assert data.trace_to_ngrams([1, 2], 3) == []


def test_trace_to_ngrams_rejects_nonpositive_n():
    with pytest.raises(ValueError):
        data.trace_to_ngrams([1, 2, 3], 0)


def test_trace_to_document_joins_with_spaces():
    assert data.trace_to_document([1, 2, 3], 2) == "1_2 2_3"


# --------------------------------------------------------------------------- #
# TF-IDF
# --------------------------------------------------------------------------- #
def test_tfidf_shape_and_l2_norm():
    traces = [[1, 2, 3, 4, 5], [1, 2, 2, 3, 3], [5, 4, 3, 2, 1]]
    vec = features.NgramTfidf(n=2, max_features=50)
    X = vec.fit_transform(traces)
    assert X.shape[0] == len(traces)
    assert X.shape[1] == len(vec.vocabulary_)
    # L2 norm of each non-empty row is ~1.
    norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    assert np.allclose(norms, 1.0, atol=1e-6)


def test_tfidf_max_features_caps_vocab():
    traces = [list(range(20)), list(range(5, 25))]
    vec = features.NgramTfidf(n=1, max_features=4).fit(traces)
    assert len(vec.vocabulary_) <= 4


# --------------------------------------------------------------------------- #
# Vocabulary
# --------------------------------------------------------------------------- #
def test_vocab_reserves_indices_and_sorts():
    vocab = models.SyscallVocab.build([[10, 5, 5], [7]])
    # Distinct IDs {5, 7, 10} -> contiguous indices from 4 in sorted order.
    assert vocab.id_to_index == {5: 4, 7: 5, 10: 6}
    assert vocab.size == 4 + 3


def test_vocab_encode_unk_and_bos_eos():
    vocab = models.SyscallVocab.build([[5, 7]])
    enc = vocab.encode([5, 999, 7], add_bos_eos=True)
    assert enc[0] == models.SyscallVocab.BOS
    assert enc[-1] == models.SyscallVocab.EOS
    assert enc[2] == models.SyscallVocab.UNK  # 999 unseen -> UNK


# --------------------------------------------------------------------------- #
# make_windows
# --------------------------------------------------------------------------- #
def test_make_windows_pads_and_skips_singletons():
    # A length-5 encoded sequence, window 4 stride 3: window at 0 = full,
    # window at 3 = [tok3, tok4] padded to 4.
    wins = models.make_windows([[1, 2, 3, 4, 5]], window=4, stride=3)
    assert wins[0] == [1, 2, 3, 4]
    assert wins[1] == [4, 5, models.PAD, models.PAD]
    assert all(len(w) == 4 for w in wins)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def test_roc_auc_perfect_separation():
    scores = np.array([0.1, 0.2, 0.9, 1.0])
    labels = np.array([0, 0, 1, 1])
    assert evaluation.roc_auc(scores, labels) == pytest.approx(1.0)


def test_threshold_recall_fpr_consistency():
    cal = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    thr = evaluation.threshold_at_fpr(cal, 0.1)
    # ~10% of calibration-normal scores strictly above the threshold.
    assert evaluation.fpr_at_threshold(cal, thr) <= 0.2
    attacks = np.array([0.95, 0.99, 0.05])
    assert evaluation.recall_at_threshold(attacks, thr) == pytest.approx(2 / 3)


def test_log_recall_over_fpr_edge_cases():
    assert np.isnan(evaluation.log_recall_over_fpr(0.0, 0.0))
    assert evaluation.log_recall_over_fpr(0.5, 0.0) == np.inf
    assert evaluation.log_recall_over_fpr(0.0, 0.5) == -np.inf


def test_per_group_recall():
    scores = np.array([1.0, 0.0, 1.0, 1.0])
    groups = ["A", "A", "B", "B"]
    res = evaluation.per_group_recall(scores, groups, threshold=0.5)
    assert res == {"A": 0.5, "B": 1.0}


def test_operating_point_metrics_confusion_matrix():
    # scores: two normals below, two attacks above the threshold.
    scores = np.array([0.1, 0.2, 0.9, 0.95])
    labels = np.array([0, 0, 1, 1])
    op = evaluation.operating_point_metrics(scores, labels, threshold=0.5)
    assert op["confusion_matrix"] == [[2, 0], [0, 2]]
    assert op["accuracy"] == pytest.approx(1.0)
    assert op["precision"] == pytest.approx(1.0)
    assert op["recall"] == pytest.approx(1.0)
    assert op["f1"] == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# Edge detectors
# --------------------------------------------------------------------------- #
def _synthetic_edge_data(seed=0):
    """Normal traces from a small vocab; attacks from a disjoint vocab."""
    rng = np.random.default_rng(seed)
    normal = [list(rng.integers(1, 8, size=30)) for _ in range(40)]
    attack = [list(rng.integers(50, 60, size=30)) for _ in range(15)]
    families = ["synthA"] * 8 + ["synthB"] * 7
    return normal, attack, families


def _dense_normal_and_outliers(seed=0):
    """A tight normal cluster near the origin plus far-away outliers."""
    rng = np.random.default_rng(seed)
    normal = rng.normal(0.0, 0.3, size=(120, 4))
    outliers = rng.normal(6.0, 0.3, size=(20, 4))
    return normal, outliers


def test_isolation_forest_fit_score_shape_and_sign():
    normal, outliers = _dense_normal_and_outliers()
    det = models.IsolationForestDetector(random_state=0).fit(normal)
    normal_scores = det.anomaly_score(normal)
    outlier_scores = det.anomaly_score(outliers)
    assert outlier_scores.shape == (len(outliers),)
    assert np.isfinite(outlier_scores).all()
    # Higher = more anomalous: far outliers outscore the normal cluster.
    assert outlier_scores.mean() > normal_scores.mean()


def test_ocsvm_fit_score_and_sign_convention():
    normal, outliers = _dense_normal_and_outliers()
    det = models.OneClassSVMDetector().fit(normal)
    normal_scores = det.anomaly_score(normal)
    outlier_scores = det.anomaly_score(outliers)
    assert outlier_scores.shape == (len(outliers),)
    # Higher = more anomalous (negated decision_function).
    assert outlier_scores.mean() > normal_scores.mean()


def test_edge_detectors_score_tfidf_shape():
    # Detectors also accept sparse TF-IDF matrices; check the plumbing + shape.
    normal, attack, _ = _synthetic_edge_data()
    vec = features.NgramTfidf(n=2, max_features=100)
    X = vec.fit_transform(normal)
    for det in (
        models.IsolationForestDetector(random_state=0).fit(X),
        models.OneClassSVMDetector().fit(X),
    ):
        scores = det.anomaly_score(vec.transform(attack))
        assert scores.shape == (len(attack),)
        assert np.isfinite(scores).all()


# --------------------------------------------------------------------------- #
# Zero-day protocol end-to-end
# --------------------------------------------------------------------------- #
def test_zero_day_split_deterministic_and_partitions():
    traces = [[i] for i in range(10)]
    a1, b1 = evaluation.zero_day_split(traces, seed=0)
    a2, b2 = evaluation.zero_day_split(traces, seed=0)
    assert a1 == a2 and b1 == b2
    assert len(a1) + len(b1) == len(traces)


def test_run_edge_eval_runs_on_synthetic():
    normal, attack, families = _synthetic_edge_data()
    rows = evaluation.run_edge_eval(
        normal, normal, attack, families,
        n=2, max_features=100,
        detector_factory=lambda: models.OneClassSVMDetector(),
        target_fprs=[0.05, 0.1], seed=0,
    )
    assert len(rows) == 2
    for row in rows:
        assert 0.0 <= row["roc_auc"] <= 1.0
        assert set(row["per_family_recall"]) == {"synthA", "synthB"}


# --------------------------------------------------------------------------- #
# Deep backends (tiny smoke test: trains + scores, checks finiteness)
# --------------------------------------------------------------------------- #
def test_transformer_lm_trains_and_scores():
    import torch

    torch.manual_seed(0)
    traces = [list(range(2, 12)) for _ in range(8)]
    vocab = models.SyscallVocab.build(traces)
    encoded = [vocab.encode(s) for s in traces]
    wins = models.make_windows(encoded, window=8, stride=4)
    lm = models.SyscallTransformerLM(
        vocab_size=vocab.size, d_model=16, nhead=2, num_layers=1,
        dim_feedforward=32, dropout=0.0, max_len=8,
    )
    losses = models.train_lm(
        lm, wins, window=8, stride=4, epochs=3, lr=1e-2, batch_size=4, seed=0,
    )
    assert len(losses) == 3
    scores = models.lm_score_traces(lm, vocab, traces)
    assert scores.shape == (len(traces),)
    assert np.isfinite(scores).all()


def test_lstm_autoencoder_trains_and_scores():
    import torch

    torch.manual_seed(0)
    traces = [list(range(2, 12)) for _ in range(8)]
    vocab = models.SyscallVocab.build(traces)
    encoded = [vocab.encode(s) for s in traces]
    wins = models.make_windows(encoded, window=8, stride=4)
    ae = models.SyscallLSTMAutoencoder(
        vocab_size=vocab.size, d_model=16, hidden_size=16, num_layers=1, dropout=0.0,
    )
    losses = models.train_autoencoder(
        ae, wins, window=8, stride=4, epochs=3, lr=1e-2, batch_size=4, seed=0,
    )
    assert len(losses) == 3
    scores = models.ae_score_traces(ae, vocab, traces)
    assert scores.shape == (len(traces),)
    assert np.isfinite(scores).all()
