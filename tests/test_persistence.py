"""Tests for ml.models.persistence: save/load of the deep backend models.

The backend confirmer service (Task 8) must load a model trained elsewhere, so a
saved model has to round-trip its weights, its vocabulary, and the windowing it
was trained on -- reproducing identical anomaly scores after a save/load cycle.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ml.models.autoencoder import (  # noqa: E402
    SyscallLSTMAutoencoder,
    train_autoencoder,
)
from ml.models.autoencoder import score_traces as ae_score_traces  # noqa: E402
from ml.models.persistence import load_deep_model, save_deep_model  # noqa: E402
from ml.models.transformer_lm import (  # noqa: E402
    SyscallTransformerLM,
    make_windows,
    train_lm,
)
from ml.models.transformer_lm import score_traces as lm_score_traces  # noqa: E402
from ml.models.vocab import SyscallVocab  # noqa: E402

WINDOW = 8
STRIDE = 4
PROBES = [list((10, 11, 12)) * 5, list((12, 11, 10)) * 4, [10, 9999, 11]]


def _cycle_sequences(n_seqs=30, reps=6, cycle=(10, 11, 12)):
    body = list(cycle) * reps
    return [list(body) for _ in range(n_seqs)]


def _trained_lm():
    seqs = _cycle_sequences()
    vocab = SyscallVocab.build(seqs)
    windows = make_windows(
        [vocab.encode(s, add_bos_eos=True) for s in seqs], window=WINDOW, stride=STRIDE
    )
    torch.manual_seed(0)
    model = SyscallTransformerLM(
        vocab_size=vocab.size, d_model=16, nhead=2, num_layers=1,
        dim_feedforward=32, dropout=0.0, max_len=WINDOW,
    )
    train_lm(model, windows, window=WINDOW, stride=STRIDE, epochs=4,
             lr=1e-2, batch_size=32, seed=0)
    return model, vocab


def _trained_ae():
    seqs = _cycle_sequences()
    vocab = SyscallVocab.build(seqs)
    windows = make_windows(
        [vocab.encode(s, add_bos_eos=True) for s in seqs], window=WINDOW, stride=STRIDE
    )
    torch.manual_seed(0)
    model = SyscallLSTMAutoencoder(
        vocab_size=vocab.size, d_model=16, hidden_size=16, num_layers=1, dropout=0.0,
    )
    train_autoencoder(model, windows, window=WINDOW, stride=STRIDE, epochs=4,
                      lr=1e-2, batch_size=32, seed=0)
    return model, vocab


def test_transformer_lm_roundtrip_reproduces_scores(tmp_path):
    model, vocab = _trained_lm()
    before = lm_score_traces(model, vocab, PROBES)

    path = tmp_path / "lm.pt"
    save_deep_model(model, vocab, path)
    loaded, loaded_vocab = load_deep_model(path)

    after = lm_score_traces(loaded, loaded_vocab, PROBES)
    assert np.allclose(before, after, rtol=0, atol=0), "scores changed after round-trip"
    assert loaded.train_window == WINDOW
    assert loaded.train_stride == STRIDE


def test_autoencoder_roundtrip_reproduces_scores(tmp_path):
    model, vocab = _trained_ae()
    before = ae_score_traces(model, vocab, PROBES)

    path = tmp_path / "ae.pt"
    save_deep_model(model, vocab, path)
    loaded, loaded_vocab = load_deep_model(path)

    after = ae_score_traces(loaded, loaded_vocab, PROBES)
    assert np.allclose(before, after, rtol=0, atol=0), "scores changed after round-trip"
    assert loaded.train_window == WINDOW
    assert loaded.train_stride == STRIDE


def test_loaded_vocab_matches_original(tmp_path):
    model, vocab = _trained_lm()
    path = tmp_path / "lm.pt"
    save_deep_model(model, vocab, path)
    _, loaded_vocab = load_deep_model(path)

    assert loaded_vocab.id_to_index == vocab.id_to_index
    assert loaded_vocab.encode([10, 11, 9999]) == vocab.encode([10, 11, 9999])


def test_loaded_model_is_correct_class(tmp_path):
    model, vocab = _trained_ae()
    path = tmp_path / "ae.pt"
    save_deep_model(model, vocab, path)
    loaded, _ = load_deep_model(path)
    assert isinstance(loaded, SyscallLSTMAutoencoder)
