"""Vocabulary mapping raw syscall integer IDs to compact model indices.

Torch-free by design: this only builds a deterministic ID -> index table so
the Transformer LM can use a small contiguous embedding table instead of one
sized to the raw ID range. Indices 0..3 are reserved for special tokens;
every distinct training ID maps to a contiguous index >= 4, assigned in
sorted order for reproducibility. Unseen IDs at encode time map to UNK.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence


class SyscallVocab:
    """Deterministic raw-syscall-ID -> model-index vocabulary.

    Reserved indices:
        PAD=0, BOS=1, EOS=2, UNK=3

    Build from training sequences with :meth:`build`; encode arbitrary
    sequences with :meth:`encode` (unseen IDs collapse to ``UNK``).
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
