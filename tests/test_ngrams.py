"""Tests for ml.data.ngrams: sliding-window n-gram tokenization of syscall traces."""

import pytest

from ml.data.ngrams import trace_to_document, trace_to_ngrams


def test_trace_to_ngrams_n3_golden():
    trace = [6, 174, 45, 3]
    assert trace_to_ngrams(trace, 3) == ["6_174_45", "174_45_3"]


def test_trace_to_ngrams_n6_golden():
    trace = [6, 174, 45, 3, 1, 2, 8]
    assert trace_to_ngrams(trace, 6) == [
        "6_174_45_3_1_2",
        "174_45_3_1_2_8",
    ]


def test_trace_to_ngrams_stride_is_one():
    trace = [1, 2, 3, 4, 5]
    result = trace_to_ngrams(trace, 2)
    assert result == ["1_2", "2_3", "3_4", "4_5"]


def test_trace_to_ngrams_exact_length_match_yields_single_ngram():
    trace = [1, 2, 3]
    assert trace_to_ngrams(trace, 3) == ["1_2_3"]


def test_trace_to_ngrams_shorter_than_n_returns_empty_list():
    trace = [1, 2]
    assert trace_to_ngrams(trace, 3) == []


def test_trace_to_ngrams_empty_trace_returns_empty_list():
    assert trace_to_ngrams([], 3) == []


def test_trace_to_ngrams_n_equals_1():
    trace = [1, 2, 3]
    assert trace_to_ngrams(trace, 1) == ["1", "2", "3"]


def test_trace_to_document_joins_ngrams_with_space():
    trace = [6, 174, 45, 3]
    assert trace_to_document(trace, 3) == "6_174_45 174_45_3"


def test_trace_to_document_empty_when_trace_too_short():
    assert trace_to_document([1, 2], 3) == ""


def test_trace_to_ngrams_n_zero_raises():
    with pytest.raises(ValueError):
        trace_to_ngrams([1, 2, 3], 0)


def test_trace_to_ngrams_negative_n_raises():
    with pytest.raises(ValueError):
        trace_to_ngrams([1, 2, 3], -2)


def test_trace_to_document_n_zero_raises():
    with pytest.raises(ValueError):
        trace_to_document([1, 2, 3], 0)


def test_trace_to_document_negative_n_raises():
    with pytest.raises(ValueError):
        trace_to_document([1, 2, 3], -1)
