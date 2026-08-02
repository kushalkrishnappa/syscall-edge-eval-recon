"""Compact LSTM sequence autoencoder over syscall-token indices.

This is the second "deep" (torch) backend anomaly scorer, compared head-to-head
with :mod:`ml.models.transformer_lm`. Like that module it is intentionally NOT
imported by ``ml.models.__init__`` or any edge model, so importing the package
stays torch-free. Import it explicitly:

    from ml.models.autoencoder import SyscallLSTMAutoencoder, train_autoencoder, ...

Model: an embed -> encoder-LSTM -> bottleneck code -> decoder-LSTM -> token-logit
reconstruction. The encoder compresses a whole fixed-length window into a single
code vector (its final hidden state); the decoder must reconstruct the input
token sequence from that code alone (a "repeat-vector" seq autoencoder). Trained
on normal windows only, it reconstructs normal syscall structure well and unusual
structure poorly.

Scoring convention (matching :mod:`ml.models.transformer_lm` and
``ml.models.isolation_forest``): higher score = more anomalous. Here the score is
the mean per-token **reconstruction** cross-entropy (negative log-likelihood the
decoder assigns to the true input tokens) -- sequences the normal-trained model
reconstructs poorly score high. Because both deep backends share this score-sign,
the same ``ml.eval`` metrics apply to both without change.

Windowing is shared with the transformer LM: :func:`ml.models.transformer_lm.make_windows`
is reused verbatim so both backends tile traces identically.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.models.transformer_lm import make_windows
from ml.models.vocab import SyscallVocab

PAD = SyscallVocab.PAD


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class SyscallLSTMAutoencoder(nn.Module):
    """Repeat-vector LSTM sequence autoencoder over token indices.

    ``forward(tokens)`` maps ``[B, T]`` int indices to ``[B, T, vocab_size]``
    reconstruction logits: the encoder LSTM reads the embedded window and its
    final-layer hidden state is taken as a single code vector ``z``; ``z`` is
    repeated across all ``T`` positions and fed to the decoder LSTM, whose
    outputs are projected back to per-position token logits. PAD positions are
    given a zero embedding (``padding_idx``) and are excluded from the
    reconstruction loss/score by the caller, so padding never contributes.

    Unlike :class:`ml.models.transformer_lm.SyscallTransformerLM` there is no
    ``max_len``: an LSTM is recurrent and handles any sequence length, so a
    positional cap would be meaningless here.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        # Constructor arguments, kept so the model can be reconstructed on load
        # (see ml.models.persistence). Additive: does not affect forward/train.
        self.hparams = dict(
            vocab_size=vocab_size,
            d_model=d_model,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.dropout = nn.Dropout(dropout)
        # LSTM's own inter-layer dropout is only valid for num_layers > 1;
        # regularization for a single layer is handled by self.dropout on the
        # embeddings, so pass 0.0 to avoid PyTorch's noisy dropout warning.
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.encoder = nn.LSTM(
            d_model, hidden_size, num_layers=num_layers,
            batch_first=True, dropout=lstm_dropout,
        )
        self.decoder = nn.LSTM(
            hidden_size, hidden_size, num_layers=num_layers,
            batch_first=True, dropout=lstm_dropout,
        )
        self.head = nn.Linear(hidden_size, vocab_size)

        # Windowing config the model was trained on. Recorded by
        # ``train_autoencoder`` so scoring reuses the exact same window/stride
        # and never silently drifts from what training saw. ``None`` until
        # trained. (Parity with SyscallTransformerLM.)
        self.train_window: int | None = None
        self.train_stride: int | None = None

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """`tokens`: LongTensor ``[B, T]`` -> recon logits ``[B, T, vocab_size]``."""
        _, seq_len = tokens.shape
        emb = self.dropout(self.embedding(tokens))  # [B, T, d_model]
        _, (h_n, _) = self.encoder(emb)  # h_n: [num_layers, B, hidden]
        code = h_n[-1]  # [B, hidden] -- last layer's final hidden state
        # Repeat the code across every position; the decoder must reconstruct
        # the whole window from this single vector (the information bottleneck).
        dec_in = code.unsqueeze(1).repeat(1, seq_len, 1)  # [B, T, hidden]
        dec_out, _ = self.decoder(dec_in)  # [B, T, hidden]
        return self.head(dec_out)  # [B, T, vocab_size]


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train_autoencoder(
    model: SyscallLSTMAutoencoder,
    windows: Sequence[Sequence[int]],
    *,
    window: int,
    stride: int,
    epochs: int,
    lr: float,
    batch_size: int,
    device: str = "cpu",
    seed: int = 0,
) -> list[float]:
    """Train the autoencoder with per-token reconstruction cross-entropy.

    `windows` are fixed-length rows (each ``window`` tokens long, e.g. from
    :func:`ml.models.transformer_lm.make_windows`); `window` and `stride`
    describe how they were tiled and are recorded onto the model
    (``model.train_window`` / ``model.train_stride``) so scoring reuses the
    exact same windowing instead of silently drifting.

    The loss is cross-entropy between the reconstruction logits and the input
    tokens themselves (reconstruction, not next-token prediction), ignoring PAD
    targets. Deterministic given `seed`. Returns the per-epoch mean training
    loss (one float per epoch), so callers can assert the loss decreases.
    """
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}")
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}")

    model.train_window = window
    model.train_stride = stride

    torch.manual_seed(seed)
    model.to(device)
    model.train()

    data = torch.tensor(list(windows), dtype=torch.long, device=device)
    n = data.shape[0]
    if n == 0:
        raise ValueError("no training windows provided")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    generator = torch.Generator(device="cpu").manual_seed(seed)

    epoch_losses: list[float] = []
    for _ in range(epochs):
        perm = torch.randperm(n, generator=generator).to(device)
        total_loss = 0.0
        total_batches = 0
        for start in range(0, n, batch_size):
            batch = data[perm[start : start + batch_size]]  # [B, T]
            logits = model(batch)  # [B, T, V]
            loss = F.cross_entropy(
                logits.reshape(-1, model.vocab_size),
                batch.reshape(-1),
                ignore_index=PAD,
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            total_batches += 1
        epoch_losses.append(total_loss / total_batches)
    return epoch_losses


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def _window_recon_errors(
    model: SyscallLSTMAutoencoder, windows: torch.Tensor
) -> torch.Tensor:
    """Mean per-token reconstruction NLL for each window, ignoring PAD.

    `windows`: LongTensor ``[N, window]``. Returns ``[N]`` of mean per-token
    reconstruction cross-entropies; windows with no valid (non-PAD) position
    yield NaN and should be dropped by the caller.
    """
    logits = model(windows)  # [N, T, V]
    token_ce = F.cross_entropy(
        logits.reshape(-1, model.vocab_size),
        windows.reshape(-1),
        reduction="none",
    ).reshape(windows.shape)  # [N, T]

    valid = windows != PAD
    token_ce = token_ce * valid
    counts = valid.sum(dim=1)
    return token_ce.sum(dim=1) / counts  # NaN where counts == 0


def _resolve_window_stride(
    model: SyscallLSTMAutoencoder,
    window: int | None,
    stride: int | None,
) -> tuple[int, int]:
    """Resolve window/stride, defaulting to what the model was trained on.

    Explicit values win; otherwise fall back to ``model.train_window`` /
    ``model.train_stride`` recorded by :func:`train_autoencoder`. Raises
    ``ValueError`` if neither is available, so scoring can never silently use a
    windowing the model was not trained on.
    """
    if window is None:
        window = model.train_window
    if stride is None:
        stride = model.train_stride
    if window is None or stride is None:
        raise ValueError(
            "window/stride were not provided and the model has no recorded "
            "train_window/train_stride; train the model with "
            "train_autoencoder(...) first, or pass window and stride explicitly."
        )
    return window, stride


def _score_encoded(
    model: SyscallLSTMAutoencoder,
    encoded: Sequence[int],
    *,
    window: int,
    stride: int,
    agg: Literal["mean", "max"],
    device: str,
) -> float:
    """Score one already-encoded sequence. Assumes model is on `device`/eval."""
    win_rows = make_windows([encoded], window=window, stride=stride)
    if not win_rows:
        return float("nan")
    with torch.no_grad():
        windows = torch.tensor(win_rows, dtype=torch.long, device=device)
        errors = _window_recon_errors(model, windows)

    errors = errors[~torch.isnan(errors)]
    if errors.numel() == 0:
        return float("nan")
    if agg == "mean":
        return float(errors.mean().item())
    return float(errors.max().item())


def sequence_anomaly_score(
    model: SyscallLSTMAutoencoder,
    vocab: SyscallVocab,
    sequence: Sequence[int],
    *,
    window: int | None = None,
    stride: int | None = None,
    agg: Literal["mean", "max"] = "mean",
    device: str = "cpu",
) -> float:
    """Anomaly score for one raw syscall-ID sequence (higher = more anomalous).

    Encodes with BOS/EOS, windows the encoding, computes each window's mean
    per-token reconstruction error under the autoencoder, then aggregates across
    windows (``"mean"`` or ``"max"``).

    `window`/`stride` are optional: when omitted they default to the windowing
    the model was trained on (``model.train_window`` / ``model.train_stride``,
    recorded by :func:`train_autoencoder`), so scoring cannot silently drift from
    training. Pass them explicitly to override. Raises ``ValueError`` if neither
    is provided nor recorded, or if `agg` is invalid.
    """
    if agg not in ("mean", "max"):
        raise ValueError(f"agg must be 'mean' or 'max', got {agg!r}")
    window, stride = _resolve_window_stride(model, window, stride)

    encoded = vocab.encode(sequence, add_bos_eos=True)
    model.to(device)
    model.eval()
    return _score_encoded(
        model, encoded, window=window, stride=stride, agg=agg, device=device
    )


def score_traces(
    model: SyscallLSTMAutoencoder,
    vocab: SyscallVocab,
    sequences: Sequence[Sequence[int]],
    *,
    window: int | None = None,
    stride: int | None = None,
    agg: Literal["mean", "max"] = "mean",
    device: str = "cpu",
) -> np.ndarray:
    """One anomaly score per input sequence, as a 1-D ``np.ndarray``.

    Convenience wrapper over :func:`sequence_anomaly_score`; the output feeds
    directly into ``ml.eval`` metrics (higher = more anomalous). Like
    :func:`sequence_anomaly_score`, `window`/`stride` default to the model's
    recorded ``train_window`` / ``train_stride`` when omitted.
    """
    if agg not in ("mean", "max"):
        raise ValueError(f"agg must be 'mean' or 'max', got {agg!r}")
    window, stride = _resolve_window_stride(model, window, stride)

    model.to(device)
    model.eval()
    scores = [
        _score_encoded(
            model,
            vocab.encode(seq, add_bos_eos=True),
            window=window,
            stride=stride,
            agg=agg,
            device=device,
        )
        for seq in sequences
    ]
    return np.asarray(scores, dtype=float)
