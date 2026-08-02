"""Anomaly-detection models: edge one-class detectors and deep backends.

Scoring convention everywhere in this project: **higher score = more
anomalous**. All detectors are fit on the normal class only.

Contents:
    * IsolationForestDetector / OneClassSVMDetector -- thin sklearn wrappers for
      the edge tier, scored over TF-IDF n-gram vectors.
    * SyscallVocab -- deterministic raw-syscall-ID -> compact-index table.
    * SyscallTransformerLM (+ make_windows, train_lm, lm_score_traces,
      perplexity) -- compact causal Transformer LM; anomaly score is the mean
      per-token negative log-likelihood.
    * SyscallLSTMAutoencoder (+ train_autoencoder, ae_score_traces) -- LSTM
      sequence autoencoder; anomaly score is the mean per-token reconstruction
      cross-entropy.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Literal, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

if TYPE_CHECKING:
    from scipy.sparse import csr_matrix

# Feature matrices are either dense arrays or sparse TF-IDF matrices.
FeatureMatrix = Union[np.ndarray, "csr_matrix"]


# --------------------------------------------------------------------------- #
# Edge tier: one-class detectors over TF-IDF vectors
# --------------------------------------------------------------------------- #
class IsolationForestDetector:
    """Isolation Forest anomaly detector (thin sklearn wrapper).

    One-class usage: fit on the normal class only. ``anomaly_score`` returns a
    higher-is-more-anomalous score by negating sklearn's ``score_samples``
    (whose convention is higher = more normal).

    Note on ``contamination``: it does NOT affect ``anomaly_score``. This
    wrapper scores with ``-score_samples``, which is independent of
    ``contamination``; that parameter only influences sklearn's ``predict()`` /
    ``offset_`` (the hard inlier/outlier decision), which this wrapper does not
    use.
    """

    def __init__(
        self,
        n_estimators: int = 200,
        max_samples: str | int | float = "auto",
        contamination: str | float = "auto",
        random_state: int = 0,
    ) -> None:
        self._model = IsolationForest(
            n_estimators=n_estimators,
            max_samples=max_samples,
            contamination=contamination,
            random_state=random_state,
        )

    def fit(self, X: FeatureMatrix) -> "IsolationForestDetector":
        self._model.fit(X)
        return self

    def anomaly_score(self, X: FeatureMatrix) -> np.ndarray:
        """Higher = more anomalous (negated ``score_samples``)."""
        return -self._model.score_samples(X)


class OneClassSVMDetector:
    """One-Class SVM anomaly detector (thin sklearn wrapper).

    One-class usage: fit on the normal class only. ``anomaly_score`` returns a
    higher-is-more-anomalous score by negating sklearn's ``decision_function``
    (whose convention is positive = inlier, negative = outlier).
    """

    def __init__(
        self,
        nu: float = 0.1,
        kernel: str = "rbf",
        gamma: str | float = "scale",
    ) -> None:
        self._model = OneClassSVM(nu=nu, kernel=kernel, gamma=gamma)

    def fit(self, X: FeatureMatrix) -> "OneClassSVMDetector":
        self._model.fit(X)
        return self

    def anomaly_score(self, X: FeatureMatrix) -> np.ndarray:
        """Higher = more anomalous (negated ``decision_function``)."""
        return -self._model.decision_function(X)


# --------------------------------------------------------------------------- #
# Vocabulary shared by the deep backends
# --------------------------------------------------------------------------- #
class SyscallVocab:
    """Deterministic raw-syscall-ID -> model-index vocabulary.

    Reserved indices: ``PAD=0, BOS=1, EOS=2, UNK=3``. Every distinct training
    ID maps to a contiguous index >= 4, assigned in sorted order for
    reproducibility. Unseen IDs at encode time map to ``UNK``.
    """

    PAD = 0
    BOS = 1
    EOS = 2
    UNK = 3
    _NUM_RESERVED = 4

    def __init__(self, id_to_index: dict[int, int]) -> None:
        # Prefer the classmethod `build`; this stores an already-computed map.
        self.id_to_index = id_to_index

    @classmethod
    def build(cls, sequences: Iterable[Sequence[int]]) -> "SyscallVocab":
        """Build a vocab from training integer-ID sequences.

        Distinct IDs across all `sequences` are collected and assigned
        contiguous indices starting at 4, in ascending numeric order so the
        mapping is independent of input order.
        """
        distinct: set[int] = set()
        for seq in sequences:
            distinct.update(seq)
        id_to_index = {
            raw_id: cls._NUM_RESERVED + offset
            for offset, raw_id in enumerate(sorted(distinct))
        }
        return cls(id_to_index)

    @property
    def size(self) -> int:
        """Total vocabulary size: 4 reserved + number of distinct IDs."""
        return self._NUM_RESERVED + len(self.id_to_index)

    def __len__(self) -> int:
        return self.size

    def encode(self, seq: Sequence[int], add_bos_eos: bool = True) -> list[int]:
        """Encode a raw-ID sequence into model indices.

        Unseen IDs map to ``UNK``. When `add_bos_eos` is True the result is
        wrapped with ``BOS`` ... ``EOS``.
        """
        body = [self.id_to_index.get(raw_id, self.UNK) for raw_id in seq]
        if add_bos_eos:
            return [self.BOS, *body, self.EOS]
        return body


PAD = SyscallVocab.PAD


# --------------------------------------------------------------------------- #
# Windowing (shared by both deep backends)
# --------------------------------------------------------------------------- #
def make_windows(
    encoded_sequences: Sequence[Sequence[int]],
    window: int,
    stride: int,
) -> list[list[int]]:
    """Tile already-encoded sequences into fixed-length windows.

    For each sequence we take windows starting at 0, stride, 2*stride, ... while
    the start is still inside the sequence. Each window has exactly `window`
    tokens; a trailing window that runs past the sequence end is padded with
    ``PAD``. Windows that would contain fewer than two real (non-PAD) tokens are
    skipped: a next-token objective needs at least two positions.

    Real tokens are always >= 1 (``PAD`` is 0), so downstream PAD masking via
    ``!= PAD`` is exact.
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
                continue
            if real < window:
                chunk = chunk + [PAD] * (window - real)
            windows.append(chunk)
    return windows


# --------------------------------------------------------------------------- #
# Backend A: compact causal Transformer language model
# --------------------------------------------------------------------------- #
class SyscallTransformerLM(nn.Module):
    """GPT-style causal Transformer language model over token indices.

    Token embedding + learned positional embedding + a stack of causal
    self-attention encoder layers (a causal ``attn_mask`` makes the
    ``nn.TransformerEncoder`` autoregressive) + a linear LM head.
    ``forward(tokens)`` maps ``[B, T]`` int indices to ``[B, T, vocab_size]``
    next-token logits. PAD positions are masked out of attention.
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

        # Windowing config recorded by ``train_lm`` so scoring reuses the exact
        # same window/stride and never silently drifts. ``None`` until trained.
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

        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=tokens.device),
            diagonal=1,
        )
        pad_mask = tokens == PAD  # [B, T]; True where padded
        x = self.encoder(x, mask=causal_mask, src_key_padding_mask=pad_mask)
        return self.lm_head(x)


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

    `windows` are fixed-length rows (each `window` tokens long, e.g. from
    :func:`make_windows`); `window` and `stride` describe how they were tiled
    and are recorded onto the model so scoring reuses the exact same windowing.
    Deterministic given `seed`. Returns the per-epoch mean training loss.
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


def perplexity(nll: float) -> float:
    """Perplexity from a mean per-token NLL: ``exp(nll)`` (via ``np.exp``)."""
    return float(np.exp(nll))


def _lm_window_nlls(
    model: SyscallTransformerLM, windows: torch.Tensor
) -> torch.Tensor:
    """Mean per-token NLL for each window, ignoring PAD target positions."""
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


def _resolve_window_stride(model, window, stride) -> tuple[int, int]:
    """Resolve window/stride, defaulting to what the model was trained on."""
    if window is None:
        window = model.train_window
    if stride is None:
        stride = model.train_stride
    if window is None or stride is None:
        raise ValueError(
            "window/stride were not provided and the model has no recorded "
            "train_window/train_stride; train the model first or pass them."
        )
    return window, stride


def _lm_score_encoded(
    model, encoded, *, window, stride, agg, device
) -> float:
    win_rows = make_windows([encoded], window=window, stride=stride)
    if not win_rows:
        return float("nan")
    with torch.no_grad():
        windows = torch.tensor(win_rows, dtype=torch.long, device=device)
        nlls = _lm_window_nlls(model, windows)

    nlls = nlls[~torch.isnan(nlls)]
    if nlls.numel() == 0:
        return float("nan")
    if agg == "mean":
        return float(nlls.mean().item())
    return float(nlls.max().item())


def lm_score_traces(
    model: SyscallTransformerLM,
    vocab: SyscallVocab,
    sequences: Sequence[Sequence[int]],
    *,
    window: int | None = None,
    stride: int | None = None,
    agg: Literal["mean", "max"] = "mean",
    device: str = "cpu",
) -> np.ndarray:
    """One LM anomaly score per raw syscall-ID sequence (higher = anomalous).

    Encodes with BOS/EOS, windows the encoding, computes each window's mean
    per-token NLL under the LM, then aggregates across windows. `window`/`stride`
    default to the model's recorded ``train_window`` / ``train_stride``.
    """
    if agg not in ("mean", "max"):
        raise ValueError(f"agg must be 'mean' or 'max', got {agg!r}")
    window, stride = _resolve_window_stride(model, window, stride)

    model.to(device)
    model.eval()
    scores = [
        _lm_score_encoded(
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


# --------------------------------------------------------------------------- #
# Backend B: LSTM sequence autoencoder
# --------------------------------------------------------------------------- #
class SyscallLSTMAutoencoder(nn.Module):
    """Repeat-vector LSTM sequence autoencoder over token indices.

    The encoder LSTM reads the embedded window and its final-layer hidden state
    is a single code vector ``z``; ``z`` is repeated across all ``T`` positions
    and fed to the decoder LSTM, whose outputs are projected to per-position
    token logits. The information bottleneck forces the code to summarize the
    whole window. PAD positions get a zero embedding and are excluded from the
    reconstruction loss/score by the caller.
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
        self.hparams = dict(
            vocab_size=vocab_size,
            d_model=d_model,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.dropout = nn.Dropout(dropout)
        # LSTM's own inter-layer dropout is only valid for num_layers > 1.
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

        self.train_window: int | None = None
        self.train_stride: int | None = None

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """`tokens`: LongTensor ``[B, T]`` -> recon logits ``[B, T, vocab_size]``."""
        _, seq_len = tokens.shape
        emb = self.dropout(self.embedding(tokens))  # [B, T, d_model]
        _, (h_n, _) = self.encoder(emb)  # h_n: [num_layers, B, hidden]
        code = h_n[-1]  # [B, hidden] -- last layer's final hidden state
        dec_in = code.unsqueeze(1).repeat(1, seq_len, 1)  # [B, T, hidden]
        dec_out, _ = self.decoder(dec_in)  # [B, T, hidden]
        return self.head(dec_out)  # [B, T, vocab_size]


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

    The loss is cross-entropy between the reconstruction logits and the input
    tokens themselves (reconstruction, not next-token prediction), ignoring PAD.
    Deterministic given `seed`. Returns the per-epoch mean training loss.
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


def _ae_window_recon_errors(
    model: SyscallLSTMAutoencoder, windows: torch.Tensor
) -> torch.Tensor:
    """Mean per-token reconstruction NLL for each window, ignoring PAD."""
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


def _ae_score_encoded(
    model, encoded, *, window, stride, agg, device
) -> float:
    win_rows = make_windows([encoded], window=window, stride=stride)
    if not win_rows:
        return float("nan")
    with torch.no_grad():
        windows = torch.tensor(win_rows, dtype=torch.long, device=device)
        errors = _ae_window_recon_errors(model, windows)

    errors = errors[~torch.isnan(errors)]
    if errors.numel() == 0:
        return float("nan")
    if agg == "mean":
        return float(errors.mean().item())
    return float(errors.max().item())


def ae_score_traces(
    model: SyscallLSTMAutoencoder,
    vocab: SyscallVocab,
    sequences: Sequence[Sequence[int]],
    *,
    window: int | None = None,
    stride: int | None = None,
    agg: Literal["mean", "max"] = "mean",
    device: str = "cpu",
) -> np.ndarray:
    """One autoencoder anomaly score per raw sequence (higher = anomalous).

    Encodes with BOS/EOS, windows the encoding, computes each window's mean
    per-token reconstruction error, then aggregates across windows.
    `window`/`stride` default to the model's recorded ``train_window`` /
    ``train_stride``.
    """
    if agg not in ("mean", "max"):
        raise ValueError(f"agg must be 'mean' or 'max', got {agg!r}")
    window, stride = _resolve_window_stride(model, window, stride)

    model.to(device)
    model.eval()
    scores = [
        _ae_score_encoded(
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
