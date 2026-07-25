"""Tests for ml.models.vocab: SyscallVocab integer-ID -> index mapping.

The vocab is torch-free: it only maps raw syscall integer IDs to compact
contiguous indices, reserving 0..3 for PAD/BOS/EOS/UNK.
"""

from ml.models.vocab import SyscallVocab


def test_reserved_constants():
    assert SyscallVocab.PAD == 0
    assert SyscallVocab.BOS == 1
    assert SyscallVocab.EOS == 2
    assert SyscallVocab.UNK == 3


def test_deterministic_sorted_mapping():
    # Distinct IDs are assigned contiguous indices >= 4 in sorted order,
    # regardless of the order they appear in the training data.
    vocab = SyscallVocab.build([[30, 10, 20], [20, 10]])
    assert vocab.id_to_index[10] == 4
    assert vocab.id_to_index[20] == 5
    assert vocab.id_to_index[30] == 6


def test_size_is_four_plus_distinct_ids():
    vocab = SyscallVocab.build([[10, 11, 12], [12, 11, 10, 10]])
    # 4 reserved + 3 distinct IDs (10, 11, 12)
    assert vocab.size == 7
    assert len(vocab) == 7


def test_encode_maps_ids_and_adds_bos_eos():
    vocab = SyscallVocab.build([[10, 20]])
    encoded = vocab.encode([10, 20], add_bos_eos=True)
    assert encoded == [
        SyscallVocab.BOS,
        vocab.id_to_index[10],
        vocab.id_to_index[20],
        SyscallVocab.EOS,
    ]


def test_encode_without_bos_eos():
    vocab = SyscallVocab.build([[10, 20]])
    encoded = vocab.encode([10, 20], add_bos_eos=False)
    assert encoded == [vocab.id_to_index[10], vocab.id_to_index[20]]


def test_unseen_id_maps_to_unk():
    vocab = SyscallVocab.build([[10, 20]])
    encoded = vocab.encode([10, 999, 20], add_bos_eos=False)
    assert encoded == [
        vocab.id_to_index[10],
        SyscallVocab.UNK,
        vocab.id_to_index[20],
    ]


def test_build_is_deterministic_across_calls():
    seqs = [[7, 3, 100], [100, 7]]
    v1 = SyscallVocab.build(seqs)
    v2 = SyscallVocab.build(list(reversed(seqs)))
    assert v1.id_to_index == v2.id_to_index
