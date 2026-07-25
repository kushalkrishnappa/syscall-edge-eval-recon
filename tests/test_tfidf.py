"""Tests for ml.features.tfidf: n-gram TF-IDF over syscall traces (fit on normal).

Uses tiny hand-built corpora so expected n-gram tokens are known exactly.
Never relies on the large real dataset.
"""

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


def test_underscore_token_stays_single_feature():
    # "6_174_45" must be ONE feature, not split into 6 / 174 / 45.
    model = NgramTfidf(n=3, max_features=100)
    model.fit([[6, 174, 45, 3]])

    assert "6_174_45" in model.vocabulary_
    assert "174_45_3" in model.vocabulary_
    # No bare single-number sub-tokens should leak in.
    assert "6" not in model.vocabulary_
    assert "174" not in model.vocabulary_
