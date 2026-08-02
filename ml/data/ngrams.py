"""Sliding-window n-gram tokenization of syscall ID traces.

Turns an integer syscall trace into overlapping n-gram tokens (stride 1),
suitable for feeding into a TF-IDF vectorizer downstream.
"""

from __future__ import annotations


def trace_to_ngrams(trace: list[int], n: int) -> list[str]:
    """Slide a window of size `n` (stride 1) over `trace`, emitting one
    underscore-joined token per window.

    Example: trace=[6, 174, 45, 3], n=3 -> ["6_174_45", "174_45_3"]

    Returns an empty list if `trace` is shorter than `n`.
    """
    if n <= 0:
        raise ValueError(f"n must be a positive integer, got {n}")
    if len(trace) < n:
        return []
    return [
        "_".join(str(token) for token in trace[i : i + n])
        for i in range(len(trace) - n + 1)
    ]


def trace_to_document(trace: list[int], n: int) -> str:
    """Space-joined n-grams for `trace` -- the TF-IDF "document" form."""
    return " ".join(trace_to_ngrams(trace, n))
