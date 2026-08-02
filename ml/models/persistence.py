"""Save/load for the deep backend models (Transformer LM, LSTM autoencoder).

The backend confirmer service trains a model in one process and loads it in
another, so a persisted model must carry everything needed to reproduce its
anomaly scores: the network weights, the vocabulary (raw syscall ID -> index
map), the constructor hyperparameters (to rebuild the module), and the
window/stride the model was trained on (so scoring reuses the exact windowing).

This module is torch-only and is imported explicitly (like the deep models
themselves), keeping ``import ml`` torch-free.

    from ml.models.persistence import save_deep_model, load_deep_model

Both deep model classes expose a ``.hparams`` dict of their constructor
arguments; :func:`load_deep_model` reconstructs the right class from the saved
class name and those hyperparameters.
"""

from __future__ import annotations

import torch

from ml.models.autoencoder import SyscallLSTMAutoencoder
from ml.models.transformer_lm import SyscallTransformerLM
from ml.models.vocab import SyscallVocab

# Maps a saved ``model_class`` name back to the class to instantiate on load.
_MODEL_REGISTRY = {
    cls.__name__: cls
    for cls in (SyscallTransformerLM, SyscallLSTMAutoencoder)
}


def save_deep_model(model, vocab: SyscallVocab, path) -> None:
    """Persist a trained deep model + its vocab to `path` (torch pickle).

    Stores the class name, constructor hyperparameters, ``state_dict``, the
    vocabulary's ``id_to_index`` map, and the recorded ``train_window`` /
    ``train_stride`` so :func:`load_deep_model` can fully reconstruct a scorer.
    """
    payload = {
        "model_class": type(model).__name__,
        "hparams": dict(model.hparams),
        "state_dict": model.state_dict(),
        "vocab_id_to_index": dict(vocab.id_to_index),
        "train_window": model.train_window,
        "train_stride": model.train_stride,
    }
    torch.save(payload, path)


def load_deep_model(path, device: str = "cpu"):
    """Load a model saved by :func:`save_deep_model`.

    Returns ``(model, vocab)``. The model is moved to `device`, put in eval
    mode, and has its ``train_window`` / ``train_stride`` restored so
    ``score_traces(model, vocab, ...)`` works with no further configuration.

    ``weights_only=False`` is required because the payload carries plain-Python
    metadata (hyperparameters, the vocab map) alongside tensors; only load
    files you trust.
    """
    payload = torch.load(path, map_location=device, weights_only=False)

    cls = _MODEL_REGISTRY.get(payload["model_class"])
    if cls is None:
        raise ValueError(
            f"unknown model_class {payload['model_class']!r}; "
            f"known: {sorted(_MODEL_REGISTRY)}"
        )

    model = cls(**payload["hparams"])
    model.load_state_dict(payload["state_dict"])
    model.train_window = payload["train_window"]
    model.train_stride = payload["train_stride"]
    model.to(device)
    model.eval()

    vocab = SyscallVocab(payload["vocab_id_to_index"])
    return model, vocab
