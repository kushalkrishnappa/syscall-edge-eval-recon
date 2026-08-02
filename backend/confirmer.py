"""Decision core of the backend confirmer (transport-independent).

A :class:`BackendConfirmer` holds the trained deep backend model(s) and their
precision-biased thresholds, and decides whether an edge-flagged syscall
sequence is a real anomaly. The Transformer LM is the primary confirmer (it wins
the head-to-head in notebook 04); the LSTM autoencoder, if loaded, is scored and
reported as a second opinion but does not drive the decision by default.

Kept free of any HTTP/socket code so it can be unit-tested directly;
:mod:`backend.service` wraps it in an HTTP endpoint.
"""

from __future__ import annotations

from collections.abc import Sequence

from ml.models import autoencoder, transformer_lm
from ml.models.autoencoder import SyscallLSTMAutoencoder
from ml.models.persistence import load_deep_model
from ml.models.transformer_lm import SyscallTransformerLM


def _score_one(model, vocab, sequence: Sequence[int]) -> float:
    """Anomaly score for one sequence, dispatching to the right scorer."""
    if isinstance(model, SyscallTransformerLM):
        return float(transformer_lm.sequence_anomaly_score(model, vocab, sequence))
    if isinstance(model, SyscallLSTMAutoencoder):
        return float(autoencoder.sequence_anomaly_score(model, vocab, sequence))
    raise TypeError(f"unsupported model type: {type(model).__name__}")


class BackendConfirmer:
    """Precision-biased confirmer over one or two trained deep backends.

    Args:
        lm, lm_vocab: the Transformer LM and its vocab (primary confirmer).
        lm_threshold: strict decision threshold; confirm iff LM score exceeds it
            (higher = more anomalous), calibrated offline (e.g. notebook 04's
            1%-FPR operating point).
        ae, ae_vocab, ae_threshold: optional autoencoder second opinion; scored
            and reported but not decisive by default.
    """

    def __init__(self, lm, lm_vocab, lm_threshold, ae=None, ae_vocab=None,
                 ae_threshold=None):
        self.lm = lm
        self.lm_vocab = lm_vocab
        self.lm_threshold = lm_threshold
        self.ae = ae
        self.ae_vocab = ae_vocab
        self.ae_threshold = ae_threshold

    @classmethod
    def from_saved(cls, lm_path, lm_threshold, ae_path=None, ae_threshold=None,
                   device: str = "cpu") -> "BackendConfirmer":
        """Build a confirmer from model files saved by ml.models.persistence."""
        lm, lm_vocab = load_deep_model(lm_path, device=device)
        ae = ae_vocab = None
        if ae_path is not None:
            ae, ae_vocab = load_deep_model(ae_path, device=device)
        return cls(lm, lm_vocab, lm_threshold, ae, ae_vocab, ae_threshold)

    def score(self, sequence: Sequence[int]) -> dict[str, float]:
        """Per-model anomaly scores for a sequence (higher = more anomalous)."""
        scores = {"transformer_lm": _score_one(self.lm, self.lm_vocab, sequence)}
        if self.ae is not None:
            scores["autoencoder"] = _score_one(self.ae, self.ae_vocab, sequence)
        return scores

    def confirm(self, sequence: Sequence[int]) -> dict:
        """Confirm decision for an edge-flagged sequence.

        Returns a dict with the boolean ``confirmed`` (LM score strictly above
        ``lm_threshold``), the per-model ``scores``, the ``primary`` model, and
        the ``threshold`` used — enough for the SIEM to log the rationale.
        """
        scores = self.score(sequence)
        confirmed = scores["transformer_lm"] > self.lm_threshold
        return {
            "confirmed": bool(confirmed),
            "scores": scores,
            "primary": "transformer_lm",
            "threshold": self.lm_threshold,
        }
