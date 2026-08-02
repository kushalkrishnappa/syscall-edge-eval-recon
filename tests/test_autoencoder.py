"""Tests for ml.models.autoencoder: compact LSTM sequence autoencoder.

Mirrors tests/test_transformer_lm.py conventions: tiny CPU-only models trained
on a fixed, learnable repeating cycle so a small model converges in a few
epochs. The autoencoder's anomaly score is per-token *reconstruction* error
(mean cross-entropy of the reconstructed token distribution vs the input),
higher = more anomalous -- the same score-sign convention as the LM, so the
two backends are directly comparable under ml.eval.
"""

import numpy as np
import pytest

# torch is an optional ("deep") dependency; skip cleanly if unavailable.
torch = pytest.importorskip("torch")

from ml.models.autoencoder import (  # noqa: E402
    SyscallLSTMAutoencoder,
    score_traces,
    sequence_anomaly_score,
    train_autoencoder,
)
from ml.models.transformer_lm import make_windows  # noqa: E402
from ml.models.vocab import SyscallVocab  # noqa: E402

PAD = SyscallVocab.PAD

# Tiny model config shared across behavioral tests.
TINY = dict(d_model=16, hidden_size=16, num_layers=1, dropout=0.0)
WINDOW = 8
STRIDE = 4


# --------------------------------------------------------------------------- #
# fixtures / helpers
# --------------------------------------------------------------------------- #
def _cycle_sequences(n_seqs=40, reps=8, cycle=(10, 11, 12)):
    """A learnable, in-distribution repeating cycle: [10,11,12,10,11,12,...]."""
    body = list(cycle) * reps
    return [list(body) for _ in range(n_seqs)]


def _make_training_windows(vocab, sequences):
    encoded = [vocab.encode(s, add_bos_eos=True) for s in sequences]
    return make_windows(encoded, window=WINDOW, stride=STRIDE)


def _fresh_model(vocab, seed=0):
    torch.manual_seed(seed)
    return SyscallLSTMAutoencoder(vocab_size=vocab.size, **TINY)


# --------------------------------------------------------------------------- #
# training reduces loss
# --------------------------------------------------------------------------- #
def test_training_reduces_loss():
    seqs = _cycle_sequences()
    vocab = SyscallVocab.build(seqs)
    windows = _make_training_windows(vocab, seqs)
    model = _fresh_model(vocab)

    losses = train_autoencoder(
        model,
        windows,
        window=WINDOW,
        stride=STRIDE,
        epochs=15,
        lr=1e-2,
        batch_size=32,
        device="cpu",
        seed=0,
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
    train_autoencoder(
        model,
        windows,
        window=WINDOW,
        stride=STRIDE,
        epochs=120,
        lr=1e-2,
        batch_size=32,
        device="cpu",
        seed=0,
    )

    in_dist = list((10, 11, 12)) * 8  # same cycle the model was trained on

    # A clearly foreign sequence: same vocab IDs, but scrambled so the learned
    # transition structure (10->11->12->10) is broken -> higher reconstruction
    # error.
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
    train_autoencoder(
        model, windows, window=WINDOW, stride=STRIDE, epochs=10, lr=1e-2, batch_size=32, seed=0
    )

    traces = [list((10, 11, 12)) * 5, list((12, 11, 10)) * 5, [10, 10, 10, 10]]
    scores = score_traces(model, vocab, traces, window=WINDOW, stride=STRIDE)
    assert isinstance(scores, np.ndarray)
    assert scores.shape == (3,)


def test_agg_max_at_least_mean():
    seqs = _cycle_sequences()
    vocab = SyscallVocab.build(seqs)
    windows = _make_training_windows(vocab, seqs)
    model = _fresh_model(vocab)
    train_autoencoder(
        model, windows, window=WINDOW, stride=STRIDE, epochs=10, lr=1e-2, batch_size=32, seed=0
    )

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
    losses_a = train_autoencoder(
        model_a, windows, window=WINDOW, stride=STRIDE, epochs=8, lr=1e-2, batch_size=32, seed=0
    )

    model_b = _fresh_model(vocab, seed=0)
    losses_b = train_autoencoder(
        model_b, windows, window=WINDOW, stride=STRIDE, epochs=8, lr=1e-2, batch_size=32, seed=0
    )

    assert np.allclose(losses_a, losses_b)


# --------------------------------------------------------------------------- #
# windowing config is bound to the trained model (parity with transformer_lm)
# --------------------------------------------------------------------------- #
def test_train_records_window_and_stride_on_model():
    seqs = _cycle_sequences()
    vocab = SyscallVocab.build(seqs)
    windows = _make_training_windows(vocab, seqs)
    model = _fresh_model(vocab)

    assert model.train_window is None
    assert model.train_stride is None

    train_autoencoder(
        model, windows, window=WINDOW, stride=STRIDE, epochs=1, lr=1e-2, batch_size=32, seed=0
    )
    assert model.train_window == WINDOW
    assert model.train_stride == STRIDE


def test_scoring_defaults_to_recorded_window_stride():
    seqs = _cycle_sequences()
    vocab = SyscallVocab.build(seqs)
    windows = _make_training_windows(vocab, seqs)
    model = _fresh_model(vocab)
    train_autoencoder(
        model, windows, window=WINDOW, stride=STRIDE, epochs=5, lr=1e-2, batch_size=32, seed=0
    )

    traces = [list((10, 11, 12)) * 5, list((12, 11, 10)) * 4]

    default_scores = score_traces(model, vocab, traces)
    explicit_scores = score_traces(model, vocab, traces, window=WINDOW, stride=STRIDE)
    assert np.array_equal(default_scores, explicit_scores)

    default_one = sequence_anomaly_score(model, vocab, traces[0])
    explicit_one = sequence_anomaly_score(model, vocab, traces[0], window=WINDOW, stride=STRIDE)
    assert default_one == explicit_one


def test_scoring_without_window_before_training_raises():
    seqs = _cycle_sequences()
    vocab = SyscallVocab.build(seqs)
    model = _fresh_model(vocab)  # never trained -> no recorded window/stride

    with pytest.raises(ValueError):
        score_traces(model, vocab, [list((10, 11, 12)) * 5])
    with pytest.raises(ValueError):
        sequence_anomaly_score(model, vocab, list((10, 11, 12)) * 5)


# --------------------------------------------------------------------------- #
# scores are always finite (protects downstream roc_auc)
# --------------------------------------------------------------------------- #
def test_scores_are_finite_for_degenerate_sequences():
    seqs = _cycle_sequences()
    vocab = SyscallVocab.build(seqs)
    windows = _make_training_windows(vocab, seqs)
    model = _fresh_model(vocab)
    train_autoencoder(
        model, windows, window=WINDOW, stride=STRIDE, epochs=3, lr=1e-2, batch_size=32, seed=0
    )

    empty: list[int] = []
    single = [10]
    two = [10, 11]
    all_unseen = [9999, 8888, 7777, 6666]  # IDs never seen -> all map to UNK

    for seq in (empty, single, two, all_unseen):
        for agg in ("mean", "max"):
            s = sequence_anomaly_score(model, vocab, seq, agg=agg)
            assert np.isfinite(s), f"non-finite score {s} for seq={seq} agg={agg}"

    batch = score_traces(model, vocab, [empty, single, two, all_unseen])
    assert np.all(np.isfinite(batch))


# --------------------------------------------------------------------------- #
# input guards
# --------------------------------------------------------------------------- #
def test_train_rejects_window_below_two():
    seqs = _cycle_sequences()
    vocab = SyscallVocab.build(seqs)
    windows = _make_training_windows(vocab, seqs)
    model = _fresh_model(vocab)
    with pytest.raises(ValueError):
        train_autoencoder(
            model, windows, window=1, stride=STRIDE, epochs=1, lr=1e-2, batch_size=32, seed=0
        )


def test_train_rejects_nonpositive_stride():
    seqs = _cycle_sequences()
    vocab = SyscallVocab.build(seqs)
    windows = _make_training_windows(vocab, seqs)
    model = _fresh_model(vocab)
    with pytest.raises(ValueError):
        train_autoencoder(
            model, windows, window=WINDOW, stride=0, epochs=1, lr=1e-2, batch_size=32, seed=0
        )


def test_train_rejects_empty_windows():
    seqs = _cycle_sequences()
    vocab = SyscallVocab.build(seqs)
    model = _fresh_model(vocab)
    with pytest.raises(ValueError):
        train_autoencoder(
            model, [], window=WINDOW, stride=STRIDE, epochs=1, lr=1e-2, batch_size=32, seed=0
        )


def test_bad_agg_raises():
    seqs = _cycle_sequences()
    vocab = SyscallVocab.build(seqs)
    windows = _make_training_windows(vocab, seqs)
    model = _fresh_model(vocab)
    train_autoencoder(
        model, windows, window=WINDOW, stride=STRIDE, epochs=1, lr=1e-2, batch_size=32, seed=0
    )
    with pytest.raises(ValueError):
        sequence_anomaly_score(model, vocab, [10, 11, 12], agg="median")
