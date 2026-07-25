"""Tests for ml.models.transformer_lm: windowing + compact causal Transformer LM.

Everything here is tiny and CPU-only for speed. The behavioral tests train on
a fixed, learnable repeating cycle so a small model converges in a few epochs.
"""

import numpy as np
import pytest

# torch is an optional ("deep") dependency; skip cleanly if unavailable.
torch = pytest.importorskip("torch")

from ml.models.transformer_lm import (  # noqa: E402
    SyscallTransformerLM,
    make_windows,
    perplexity,
    score_traces,
    sequence_anomaly_score,
    train_lm,
)
from ml.models.vocab import SyscallVocab  # noqa: E402

PAD = SyscallVocab.PAD

# Tiny model config shared across behavioral tests.
TINY = dict(d_model=16, nhead=2, num_layers=1, dim_feedforward=32, dropout=0.0)
WINDOW = 8
STRIDE = 4


# --------------------------------------------------------------------------- #
# make_windows
# --------------------------------------------------------------------------- #
def test_windows_exact_multiple():
    windows, lengths = make_windows([[1, 2, 3, 4, 5, 6, 7, 8]], window=4, stride=4)
    assert windows == [[1, 2, 3, 4], [5, 6, 7, 8]]
    assert lengths == [4, 4]


def test_windows_trailing_partial_is_padded():
    windows, lengths = make_windows([[1, 2, 3, 4, 5]], window=4, stride=4)
    assert windows == [[1, 2, 3, 4], [5, PAD, PAD, PAD]]
    assert lengths == [4, 1]


def test_windows_overlapping_stride():
    windows, lengths = make_windows([[1, 2, 3, 4, 5, 6]], window=4, stride=2)
    assert windows == [[1, 2, 3, 4], [3, 4, 5, 6], [5, 6, PAD, PAD]]
    assert lengths == [4, 4, 2]


def test_windows_sequence_shorter_than_window():
    windows, lengths = make_windows([[1, 2, 3]], window=8, stride=4)
    assert windows == [[1, 2, 3, PAD, PAD, PAD, PAD, PAD]]
    assert lengths == [3]


def test_windows_all_rows_have_window_length():
    windows, _ = make_windows([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]], window=4, stride=3)
    assert all(len(w) == 4 for w in windows)


def test_windows_across_multiple_sequences():
    windows, lengths = make_windows([[1, 2], [3, 4, 5]], window=2, stride=2)
    assert windows == [[1, 2], [3, 4], [5, PAD]]
    assert lengths == [2, 2, 1]


# --------------------------------------------------------------------------- #
# fixtures / helpers
# --------------------------------------------------------------------------- #
def _cycle_sequences(n_seqs=40, reps=8, cycle=(10, 11, 12)):
    """A learnable, in-distribution repeating cycle: [10,11,12,10,11,12,...]."""
    body = list(cycle) * reps
    return [list(body) for _ in range(n_seqs)]


def _make_training_windows(vocab, sequences):
    encoded = [vocab.encode(s, add_bos_eos=True) for s in sequences]
    windows, _ = make_windows(encoded, window=WINDOW, stride=STRIDE)
    return windows


def _fresh_model(vocab, seed=0):
    torch.manual_seed(seed)
    return SyscallTransformerLM(vocab_size=vocab.size, max_len=WINDOW, **TINY)


# --------------------------------------------------------------------------- #
# training reduces loss
# --------------------------------------------------------------------------- #
def test_training_reduces_loss():
    seqs = _cycle_sequences()
    vocab = SyscallVocab.build(seqs)
    windows = _make_training_windows(vocab, seqs)
    model = _fresh_model(vocab)

    losses = train_lm(
        model, windows, epochs=15, lr=1e-2, batch_size=32, device="cpu", seed=0
    )
    assert len(losses) == 15
    assert losses[-1] < losses[0]


# --------------------------------------------------------------------------- #
# discrimination (core behavioral test)
# --------------------------------------------------------------------------- #
def test_discriminates_in_distribution_from_foreign():
    seqs = _cycle_sequences()
    vocab = SyscallVocab.build(seqs)
    windows = _make_training_windows(vocab, seqs)
    model = _fresh_model(vocab)
    train_lm(model, windows, epochs=80, lr=1e-2, batch_size=32, device="cpu", seed=0)

    in_dist = list((10, 11, 12)) * 8  # same cycle the model was trained on

    # A clearly foreign sequence: same vocab IDs, but scrambled so the learned
    # transition structure (10->11->12->10) is broken.
    rng = np.random.default_rng(0)
    foreign = rng.choice([10, 11, 12], size=len(in_dist)).tolist()

    in_score = sequence_anomaly_score(
        model, vocab, in_dist, window=WINDOW, stride=STRIDE, agg="mean"
    )
    foreign_score = sequence_anomaly_score(
        model, vocab, foreign, window=WINDOW, stride=STRIDE, agg="mean"
    )
    assert in_score < foreign_score


def test_score_traces_returns_one_score_per_sequence():
    seqs = _cycle_sequences()
    vocab = SyscallVocab.build(seqs)
    windows = _make_training_windows(vocab, seqs)
    model = _fresh_model(vocab)
    train_lm(model, windows, epochs=10, lr=1e-2, batch_size=32, seed=0)

    traces = [list((10, 11, 12)) * 5, list((12, 11, 10)) * 5, [10, 10, 10, 10]]
    scores = score_traces(model, vocab, traces, window=WINDOW, stride=STRIDE)
    assert isinstance(scores, np.ndarray)
    assert scores.shape == (3,)


def test_perplexity_matches_exp_nll():
    assert perplexity(0.0) == pytest.approx(1.0)
    assert perplexity(1.0) == pytest.approx(np.e)


def test_agg_max_at_least_mean():
    seqs = _cycle_sequences()
    vocab = SyscallVocab.build(seqs)
    windows = _make_training_windows(vocab, seqs)
    model = _fresh_model(vocab)
    train_lm(model, windows, epochs=10, lr=1e-2, batch_size=32, seed=0)

    foreign = (np.random.default_rng(1).choice([10, 11, 12], size=32)).tolist()
    mean_score = sequence_anomaly_score(
        model, vocab, foreign, window=WINDOW, stride=STRIDE, agg="mean"
    )
    max_score = sequence_anomaly_score(
        model, vocab, foreign, window=WINDOW, stride=STRIDE, agg="max"
    )
    assert max_score >= mean_score


# --------------------------------------------------------------------------- #
# determinism
# --------------------------------------------------------------------------- #
def test_training_is_deterministic_with_fixed_seed():
    seqs = _cycle_sequences()
    vocab = SyscallVocab.build(seqs)
    windows = _make_training_windows(vocab, seqs)

    model_a = _fresh_model(vocab, seed=0)
    losses_a = train_lm(model_a, windows, epochs=8, lr=1e-2, batch_size=32, seed=0)

    model_b = _fresh_model(vocab, seed=0)
    losses_b = train_lm(model_b, windows, epochs=8, lr=1e-2, batch_size=32, seed=0)

    assert np.allclose(losses_a, losses_b)
