"""Compact from-scratch causal Transformer LM over syscall-token indices.

This module is the "deep" (torch) anomaly scorer. It is intentionally NOT
imported by ``ml.models.__init__`` or any edge model, so importing the package
stays torch-free. Import it explicitly:

    from ml.models.transformer_lm import SyscallTransformerLM, train_lm, ...

Scoring convention (matching ``ml.models.isolation_forest``): higher score =
more anomalous. Here the score is the mean per-token negative log-likelihood
(NLL) the trained LM assigns to a sequence -- surprising sequences (poorly
modelled by the normal-trained LM) score high.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.models.vocab import SyscallVocab

PAD = SyscallVocab.PAD


# --------------------------------------------------------------------------- #
# Windowing
# --------------------------------------------------------------------------- #
def make_windows(
    encoded_sequences: Sequence[Sequence[int]],
    window: int,
    stride: int,
) -> list[list[int]]:
    """Tile already-encoded sequences into fixed-length windows.

    For each sequence we take windows starting at 0, stride, 2*stride, ...
    while the start is still inside the sequence. Each window has exactly
    `window` tokens; a trailing window that runs past the sequence end is
    padded with ``PAD``. Windows that would contain fewer than two real
    (non-PAD) tokens are skipped: a next-token objective needs at least two
    positions (one input token, one target), so a single-real-token trailing
    window produces no valid target and would only be NaN-dropped later.

    Args:
        encoded_sequences: sequences of model indices (e.g. from
            ``SyscallVocab.encode``).
        window: fixed window length (number of tokens per row); must be >= 2.
        stride: step between consecutive window starts.

    Returns:
        A list of ``window``-long int lists. No separate length bookkeeping is
        returned: real tokens are always >= 1 (``PAD`` is 0), so downstream PAD
        masking via ``!= PAD`` is exact.
    """
    if window < 2:
        raise ValueError(
            f"window must be >= 2 for a next-token objective, got {window}"
        )
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}")

    windows: list[list[int]] = []
    for seq in encoded_sequences:
        seq = list(seq)
        n = len(seq)
        if n == 0:
            continue
        for start in range(0, n, stride):
            chunk = seq[start : start + window]
            real = len(chunk)
            if real < 2:
                # Fewer than two real tokens => no next-token target; skip.
                continue
            if real < window:
                chunk = chunk + [PAD] * (window - real)
            windows.append(chunk)
    return windows


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class SyscallTransformerLM(nn.Module):
    """GPT-style causal Transformer language model over token indices.

    Token embedding + learned positional embedding + a stack of causal
    self-attention encoder layers (a causal ``attn_mask`` makes the
    ``nn.TransformerEncoder`` autoregressive) + a linear LM head.

    ``forward(tokens)`` maps ``[B, T]`` int indices to ``[B, T, vocab_size]``
    next-token logits. PAD positions are masked out of attention via a
    key-padding mask so padding never influences real positions.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        max_len: int = 512,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.max_len = max_len
        # Constructor arguments, kept so the model can be reconstructed on load
        # (see ml.models.persistence). Additive: does not affect forward/train.
        self.hparams = dict(
            vocab_size=vocab_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_len=max_len,
        )
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.position_embedding = nn.Embedding(max_len, d_model)
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.lm_head = nn.Linear(d_model, vocab_size)

        # Windowing config the model was trained on. Recorded by ``train_lm``
        # so scoring can reuse the exact same window/stride and never silently
        # drift from what training saw. ``None`` until trained.
        self.train_window: int | None = None
        self.train_stride: int | None = None

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """`tokens`: LongTensor ``[B, T]`` -> logits ``[B, T, vocab_size]``."""
        _, seq_len = tokens.shape
        if seq_len > self.max_len:
            raise ValueError(
                f"sequence length {seq_len} exceeds max_len {self.max_len}"
            )
        positions = torch.arange(seq_len, device=tokens.device)
        x = self.token_embedding(tokens) + self.position_embedding(positions)
        x = self.dropout(x)

        # Boolean causal mask (True = disallowed) matching the bool pad mask,
        # so a position may only attend to itself and earlier positions.
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=tokens.device),
            diagonal=1,
        )
        pad_mask = tokens == PAD  # [B, T]; True where padded
        x = self.encoder(x, mask=causal_mask, src_key_padding_mask=pad_mask)
        return self.lm_head(x)


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train_lm(
    model: SyscallTransformerLM,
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
    """Train the LM with next-token cross-entropy, ignoring PAD targets.

    `windows` are fixed-length rows (each ``window`` tokens long, e.g. from
    :func:`make_windows`); `window` and `stride` describe how they were tiled
    and are recorded onto the model (``model.train_window`` /
    ``model.train_stride``) so scoring reuses the exact same windowing instead
    of silently drifting to different values.

    Window/max_len relationship: each row is sliced into a ``window - 1`` long
    input (the final token is only ever a target), so the model must be able
    to hold that input -- i.e. ``model.max_len >= window - 1``. This is
    validated up front so a too-small ``max_len`` fails clearly here rather
    than cryptically mid-forward.

    Deterministic given `seed`: seeds torch and uses a seeded generator for
    batch shuffling. Returns the per-epoch mean training loss (one float per
    epoch), so callers can assert the loss decreases.
    """
    if window < 2:
        raise ValueError(
            f"window must be >= 2 for a next-token objective, got {window}"
        )
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}")
    if model.max_len < window - 1:
        raise ValueError(
            f"model.max_len ({model.max_len}) must be >= window - 1 "
            f"({window - 1}); inputs fed to the model are window-1 tokens long"
        )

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
            batch = data[perm[start : start + batch_size]]
            inputs = batch[:, :-1]
            targets = batch[:, 1:]

            logits = model(inputs)  # [B, T-1, V]
            loss = F.cross_entropy(
                logits.reshape(-1, model.vocab_size),
                targets.reshape(-1),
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
def perplexity(nll: float) -> float:
    """Perplexity from a mean per-token NLL: ``exp(nll)``.

    Uses ``np.exp`` so an extreme NLL degrades to ``inf`` gracefully instead
    of raising ``OverflowError`` (as ``math.exp`` would).
    """
    return float(np.exp(nll))


def _window_nlls(
    model: SyscallTransformerLM, windows: torch.Tensor
) -> torch.Tensor:
    """Mean per-token NLL for each window, ignoring PAD target positions.

    `windows`: LongTensor ``[N, window]``. Returns ``[N]`` of mean NLLs;
    windows with no valid (non-PAD) target position yield NaN and should be
    dropped by the caller.
    """
    inputs = windows[:, :-1]
    targets = windows[:, 1:]
    logits = model(inputs)  # [N, T-1, V]
    token_nll = F.cross_entropy(
        logits.reshape(-1, model.vocab_size),
        targets.reshape(-1),
        reduction="none",
    ).reshape(targets.shape)  # [N, T-1]

    valid = targets != PAD
    token_nll = token_nll * valid
    counts = valid.sum(dim=1)
    return token_nll.sum(dim=1) / counts  # NaN where counts == 0


def _resolve_window_stride(
    model: SyscallTransformerLM,
    window: int | None,
    stride: int | None,
) -> tuple[int, int]:
    """Resolve window/stride, defaulting to what the model was trained on.

    Explicit values win; otherwise fall back to ``model.train_window`` /
    ``model.train_stride`` recorded by :func:`train_lm`. Raises ``ValueError``
    if neither is available, so scoring can never silently use a windowing the
    model was not trained on.
    """
    if window is None:
        window = model.train_window
    if stride is None:
        stride = model.train_stride
    if window is None or stride is None:
        raise ValueError(
            "window/stride were not provided and the model has no recorded "
            "train_window/train_stride; train the model with train_lm(...) "
            "first, or pass window and stride explicitly."
        )
    return window, stride


def _score_encoded(
    model: SyscallTransformerLM,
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
        nlls = _window_nlls(model, windows)

    nlls = nlls[~torch.isnan(nlls)]
    if nlls.numel() == 0:
        return float("nan")
    if agg == "mean":
        return float(nlls.mean().item())
    return float(nlls.max().item())


def sequence_anomaly_score(
    model: SyscallTransformerLM,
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
    per-token NLL under the LM, then aggregates across windows (``"mean"`` or
    ``"max"``). The result is the mean/max per-token NLL -- a perplexity-based
    surprise score.

    `window`/`stride` are optional: when omitted they default to the windowing
    the model was trained on (``model.train_window`` / ``model.train_stride``,
    recorded by :func:`train_lm`), so scoring cannot silently drift from
    training. Pass them explicitly to override. Raises ``ValueError`` if
    neither is provided nor recorded.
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
    model: SyscallTransformerLM,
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
