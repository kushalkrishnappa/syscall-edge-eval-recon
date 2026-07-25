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

import math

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
) -> tuple[list[list[int]], list[int]]:
    """Tile already-encoded sequences into fixed-length windows.

    For each sequence we take windows starting at 0, stride, 2*stride, ...
    while the start is still inside the sequence. Each window has exactly
    `window` tokens; a trailing window that runs past the sequence end is
    padded with ``PAD``. Every emitted window therefore contains at least one
    real token.

    Args:
        encoded_sequences: sequences of model indices (e.g. from
            ``SyscallVocab.encode``).
        window: fixed window length (number of tokens per row).
        stride: step between consecutive window starts.

    Returns:
        ``(windows, lengths)`` where ``windows`` is a list of ``window``-long
        int lists and ``lengths[i]`` is the number of non-PAD (real) tokens in
        ``windows[i]`` -- enough to mask PAD in a loss / score.
    """
    if window <= 0:
        raise ValueError(f"window must be positive, got {window}")
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}")

    windows: list[list[int]] = []
    lengths: list[int] = []
    for seq in encoded_sequences:
        seq = list(seq)
        n = len(seq)
        if n == 0:
            continue
        for start in range(0, n, stride):
            chunk = seq[start : start + window]
            real = len(chunk)
            if real < window:
                chunk = chunk + [PAD] * (window - real)
            windows.append(chunk)
            lengths.append(real)
    return windows, lengths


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
    epochs: int,
    lr: float,
    batch_size: int,
    device: str = "cpu",
    seed: int = 0,
) -> list[float]:
    """Train the LM with next-token cross-entropy, ignoring PAD targets.

    Deterministic given `seed`: seeds torch and uses a seeded generator for
    batch shuffling. Returns the per-epoch mean training loss (one float per
    epoch), so callers can assert the loss decreases.
    """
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
    """Perplexity from a mean per-token NLL: ``exp(nll)``."""
    return math.exp(nll)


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


def sequence_anomaly_score(
    model: SyscallTransformerLM,
    vocab: SyscallVocab,
    sequence: Sequence[int],
    *,
    window: int,
    stride: int,
    agg: str = "mean",
    device: str = "cpu",
) -> float:
    """Anomaly score for one raw syscall-ID sequence (higher = more anomalous).

    Encodes with BOS/EOS, windows the encoding, computes each window's mean
    per-token NLL under the LM, then aggregates across windows (``"mean"`` or
    ``"max"``). The result is the mean/max per-token NLL -- a perplexity-based
    surprise score.
    """
    if agg not in ("mean", "max"):
        raise ValueError(f"agg must be 'mean' or 'max', got {agg!r}")

    encoded = vocab.encode(sequence, add_bos_eos=True)
    win_rows, _ = make_windows([encoded], window=window, stride=stride)

    model.to(device)
    model.eval()
    with torch.no_grad():
        windows = torch.tensor(win_rows, dtype=torch.long, device=device)
        nlls = _window_nlls(model, windows)

    nlls = nlls[~torch.isnan(nlls)]
    if nlls.numel() == 0:
        return float("nan")
    if agg == "mean":
        return float(nlls.mean().item())
    return float(nlls.max().item())


def score_traces(
    model: SyscallTransformerLM,
    vocab: SyscallVocab,
    sequences: Sequence[Sequence[int]],
    *,
    window: int,
    stride: int,
    agg: str = "mean",
    device: str = "cpu",
) -> np.ndarray:
    """One anomaly score per input sequence, as a 1-D ``np.ndarray``.

    Convenience wrapper over :func:`sequence_anomaly_score`; the output feeds
    directly into ``ml.eval`` metrics (higher = more anomalous).
    """
    scores = [
        sequence_anomaly_score(
            model, vocab, seq, window=window, stride=stride, agg=agg, device=device
        )
        for seq in sequences
    ]
    return np.asarray(scores, dtype=float)
