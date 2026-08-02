"""Tests for ml.features.tfidf: n-gram TF-IDF over syscall traces (fit on normal).

Uses tiny hand-built corpora so expected n-gram tokens are known exactly.
Never relies on the large real dataset.
"""

import json
import math

import numpy as np
import scipy.sparse as sp

from ml.features.tfidf import NgramTfidf

# A tiny corpus of integer syscall traces.
#   trace A -> 3-grams: "1_2_3", "2_3_4"
#   trace B -> 3-grams: "1_2_3", "2_3_5"
CORPUS = [
    [1, 2, 3, 4],
    [1, 2, 3, 5],
]


def test_vocabulary_contains_expected_ngram_tokens():
    model = NgramTfidf(n=3, max_features=100)
    model.fit(CORPUS)

    vocab = model.vocabulary_
    # n-gram tokens must survive intact as single tokens (no splitting on "_").
    for token in ("1_2_3", "2_3_4", "2_3_5"):
        assert token in vocab, f"expected {token!r} in vocabulary"
    assert all(isinstance(k, str) for k in vocab)


def test_idf_length_matches_vocabulary():
    model = NgramTfidf(n=3, max_features=100)
    model.fit(CORPUS)

    assert len(model.idf_) == len(model.vocabulary_)


def test_transform_shape_is_ndocs_by_vocab():
    model = NgramTfidf(n=3, max_features=100)
    model.fit(CORPUS)

    X = model.transform(CORPUS)
    assert sp.issparse(X)
    assert X.shape == (len(CORPUS), len(model.vocabulary_))


def test_rows_are_l2_normalized():
    model = NgramTfidf(n=3, max_features=100)
    X = model.fit_transform(CORPUS)

    # Each non-empty row should have unit L2 norm.
    row_norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    assert np.allclose(row_norms, 1.0)


def test_fit_transform_matches_fit_then_transform():
    a = NgramTfidf(n=3, max_features=100)
    Xa = a.fit_transform(CORPUS)

    b = NgramTfidf(n=3, max_features=100)
    b.fit(CORPUS)
    Xb = b.transform(CORPUS)

    assert np.allclose(Xa.toarray(), Xb.toarray())


def test_max_features_cap_is_respected():
    model = NgramTfidf(n=3, max_features=2)
    model.fit(CORPUS)

    assert len(model.vocabulary_) <= 2
    assert model.transform(CORPUS).shape[1] <= 2


def test_deterministic_across_two_fits():
    m1 = NgramTfidf(n=3, max_features=100)
    X1 = m1.fit_transform(CORPUS)
    m2 = NgramTfidf(n=3, max_features=100)
    X2 = m2.fit_transform(CORPUS)

    assert m1.vocabulary_ == m2.vocabulary_
    assert np.allclose(m1.idf_, m2.idf_)
    assert np.allclose(X1.toarray(), X2.toarray())


def test_vocabulary_is_json_serializable_and_round_trips():
    # A later step exports .vocabulary_ to JSON; the indices must be plain
    # ``int`` (not numpy.int64, which json cannot serialize).
    model = NgramTfidf(n=3, max_features=100)
    model.fit(CORPUS)

    vocab = model.vocabulary_
    assert all(isinstance(v, int) for v in vocab.values())

    dumped = json.dumps(vocab)  # would raise TypeError on numpy.int64
    restored = json.loads(dumped)
    assert restored == vocab


# --- golden alignment (parity-critical) ------------------------------------

# A corpus (n=2) whose bigram frequencies are strictly separated so that a
# max_features cap prunes deterministically (no cutoff ties):
#   "1_2" -> appears in docs 0,1,2 (count 3, df 3)
#   "2_3" -> appears in docs 0,1   (count 2, df 2)
#   "2_7", "8_9", "9_4" -> count 1 each (pruned by max_features=2)
PRUNING_CORPUS = [
    [1, 2, 3],
    [1, 2, 3],
    [1, 2, 7],
    [8, 9, 4],
]


def test_idf_stays_aligned_with_vocabulary_after_pruning():
    # Pin the invariant a future re-implementation depends on: after feature
    # selection, idf_[vocabulary_[token]] must still be that token's idf.
    model = NgramTfidf(n=2, max_features=2)
    model.fit(PRUNING_CORPUS)

    vocab = model.vocabulary_
    idf = model.idf_

    # Pruning actually happened: 5 distinct bigrams collapsed to the top 2.
    assert len(vocab) == 2
    assert set(vocab) == {"1_2", "2_3"}
    assert "2_7" not in vocab  # a pruned rare token

    # Surviving columns are assigned in alphabetical token order.
    tokens_by_index = [t for t, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
    assert tokens_by_index == sorted(vocab)

    # Per-token idf matches the smooth-idf formula: ln((1+n)/(1+df)) + 1,
    # with n = 4 documents. df("1_2")=3, df("2_3")=2.
    n_docs = len(PRUNING_CORPUS)
    expected = {
        "1_2": math.log((1 + n_docs) / (1 + 3)) + 1,
        "2_3": math.log((1 + n_docs) / (1 + 2)) + 1,
    }
    for token, exp_idf in expected.items():
        assert math.isclose(idf[vocab[token]], exp_idf, rel_tol=1e-12)


def test_underscore_token_stays_single_feature():
    # "6_174_45" must be ONE feature, not split into 6 / 174 / 45.
    model = NgramTfidf(n=3, max_features=100)
    model.fit([[6, 174, 45, 3]])

    assert "6_174_45" in model.vocabulary_
    assert "174_45_3" in model.vocabulary_
    # No bare single-number sub-tokens should leak in.
    assert "6" not in model.vocabulary_
    assert "174" not in model.vocabulary_
