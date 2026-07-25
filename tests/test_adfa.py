"""Tests for ml.data.adfa: ADFA-LD split loader.

Uses the tiny synthetic fixture tree under tests/fixtures/adfa_mini/, which
mimics the real ADFA-LD directory layout (Training_Data_Master /
Validation_Data_Master / Attack_Data_Master/<Family>_<n>/) but contains only
a handful of short, fabricated traces -- never real dataset content.
"""

from pathlib import Path

import pytest

from ml.data.adfa import load_split, parse_attack_family

FIXTURES_ROOT = Path(__file__).parent / "fixtures" / "adfa_mini"


# --- train split -------------------------------------------------------


def test_load_train_skips_short_traces_by_default():
    traces, meta = load_split(FIXTURES_ROOT, "train")

    # UTD-0004.txt has only 5 tokens; default min_length=6 excludes it.
    assert len(traces) == 3
    assert all(len(t) >= 6 for t in traces)


def test_load_train_deterministic_filename_order():
    traces, meta = load_split(FIXTURES_ROOT, "train")

    assert [m["filename"] for m in meta] == [
        "UTD-0001.txt",
        "UTD-0002.txt",
        "UTD-0003.txt",
    ]


def test_load_train_trace_contents_are_int_lists():
    traces, meta = load_split(FIXTURES_ROOT, "train")

    assert traces[0] == [1, 2, 3, 4, 5, 6, 7]
    assert traces[1] == [10, 11, 12, 13, 14, 15]


def test_load_train_metadata_has_no_family():
    traces, meta = load_split(FIXTURES_ROOT, "train")

    assert all(m["family"] is None for m in meta)


def test_load_train_min_length_override_includes_short_trace():
    traces, meta = load_split(FIXTURES_ROOT, "train", min_length=5)

    assert len(traces) == 4
    assert [m["filename"] for m in meta][-1] == "UTD-0004.txt"


# --- validation split ----------------------------------------------------


def test_load_validation_skips_short_and_orders_deterministically():
    traces, meta = load_split(FIXTURES_ROOT, "validation")

    assert len(traces) == 2
    assert [m["filename"] for m in meta] == ["UVD-0001.txt", "UVD-0002.txt"]
    assert all(m["family"] is None for m in meta)


# --- attack split ----------------------------------------------------------


def test_load_attack_parses_family_and_skips_short():
    traces, meta = load_split(FIXTURES_ROOT, "attack")

    # 5 attack files total in fixtures; one (Hydra_FTP_1/...-2.txt) has only
    # 4 tokens and is skipped by the default min_length=6.
    assert len(traces) == 4
    families = sorted(m["family"] for m in meta)
    assert families == ["Adduser", "Adduser", "Hydra_FTP", "Web_Shell"]


def test_load_attack_deterministic_order_across_subdirs():
    traces, meta = load_split(FIXTURES_ROOT, "attack")

    filenames = [m["filename"] for m in meta]
    # Subdirs are visited in sorted order (Adduser_1, Adduser_2, Hydra_FTP_1,
    # Web_Shell_5); within each dir, files are sorted too.
    assert filenames == [
        "UAD-Adduser-1-1.txt",
        "UAD-Adduser-2-1.txt",
        "UAD-HydraFTP-1-1.txt",
        "UAD-WebShell-5-1.txt",
    ]


def test_load_attack_is_repeatable():
    traces1, meta1 = load_split(FIXTURES_ROOT, "attack")
    traces2, meta2 = load_split(FIXTURES_ROOT, "attack")

    assert traces1 == traces2
    assert meta1 == meta2


# --- attack family parsing (unit-level) -------------------------------------


@pytest.mark.parametrize(
    "dirname,expected_family",
    [
        ("Adduser_1", "Adduser"),
        ("Adduser_3", "Adduser"),
        ("Hydra_FTP_2", "Hydra_FTP"),
        ("Hydra_SSH_10", "Hydra_SSH"),
        ("Java_Meterpreter_3", "Java_Meterpreter"),
        ("Meterpreter_4", "Meterpreter"),
        ("Web_Shell_5", "Web_Shell"),
    ],
)
def test_parse_attack_family(dirname, expected_family):
    assert parse_attack_family(dirname) == expected_family


def test_parse_attack_family_rejects_unnumbered_dirname():
    with pytest.raises(ValueError):
        parse_attack_family("NotNumbered")


# --- error handling & edge cases ---------------------------------------


def test_invalid_split_raises_value_error():
    with pytest.raises(ValueError):
        load_split(FIXTURES_ROOT, "bogus")


def test_malformed_line_raises_clear_error_naming_file(tmp_path):
    train_dir = tmp_path / "Training_Data_Master"
    train_dir.mkdir(parents=True)
    bad_file = train_dir / "UTD-bad.txt"
    bad_file.write_text("1 2 abc 4 5 6\n")

    with pytest.raises(ValueError) as excinfo:
        load_split(tmp_path, "train")

    assert "UTD-bad.txt" in str(excinfo.value)


def test_deterministic_ordering_regardless_of_filesystem_order(tmp_path):
    train_dir = tmp_path / "Training_Data_Master"
    train_dir.mkdir(parents=True)
    # Create files in a non-alphabetical order to ensure the loader sorts,
    # rather than relying on incidental filesystem/creation order.
    (train_dir / "z_trace.txt").write_text("9 9 9 9 9 9\n")
    (train_dir / "a_trace.txt").write_text("1 1 1 1 1 1\n")
    (train_dir / "m_trace.txt").write_text("5 5 5 5 5 5\n")

    traces, meta = load_split(tmp_path, "train")

    assert [m["filename"] for m in meta] == [
        "a_trace.txt",
        "m_trace.txt",
        "z_trace.txt",
    ]
