"""Tests for the replay harness (Task 9): two-tier runtime path over traces.

Uses the committed golden edge-model fixture (so no dataset is required) and a
tiny trained confirmer, verifying the cascade routes only edge-flagged traces to
the backend and that edge latency is measured.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.export.edge_json import load_edge_model  # noqa: E402
from replay.harness import (  # noqa: E402
    edge_threshold_at_fpr,
    replay_edge,
    two_tier_replay,
)

FIXTURE = Path(__file__).parent / "fixtures" / "edge_export" / "edge_model.json"

# A batch of traces (in-vocab-ish + out-of-vocab), enough to exercise flagging.
TRACES = [
    [6, 174, 45, 3, 6, 174, 45, 3, 6, 174, 45, 3],
    [5, 5, 6, 174, 45, 3, 5, 6, 174, 45, 3, 45],
    [1, 2, 3, 6, 174, 45, 3, 1, 2, 3],
    [999, 888, 777, 666, 555, 444],
    [7, 7, 7, 7, 7, 7, 7, 7],
    [6, 174, 45, 3, 999, 42, 17, 8],
]


def _edge():
    return load_edge_model(FIXTURE)


def test_replay_edge_scores_and_times():
    out = replay_edge(_edge(), TRACES)
    assert out["n"] == len(TRACES)
    assert out["scores"].shape == (len(TRACES),)
    assert np.isfinite(out["scores"]).all()
    assert out["ms_per_trace"] > 0.0


def test_replay_edge_rejects_empty():
    with pytest.raises(ValueError):
        replay_edge(_edge(), [])


def test_two_tier_flag_count_matches_threshold():
    edge = _edge()
    scores = replay_edge(edge, TRACES)["scores"]
    # Threshold below the max guarantees at least one flag; count must match.
    thr = float(np.median(scores))
    expected = int((scores > thr).sum())
    result = two_tier_replay(edge, thr, TRACES)
    assert result["edge_flagged"] == expected
    assert result["n"] == len(TRACES)
    assert 0.0 <= result["edge_flag_rate"] <= 1.0


def test_two_tier_backend_only_sees_flagged(monkeypatch):
    edge = _edge()
    scores = replay_edge(edge, TRACES)["scores"]
    thr = float(np.median(scores))
    n_flagged = int((scores > thr).sum())

    # A stub confirmer counts how many traces it is asked to score.
    class CountingConfirmer:
        def __init__(self):
            self.calls = 0

        def confirm(self, seq):
            self.calls += 1
            return {"confirmed": True}

    confirmer = CountingConfirmer()
    result = two_tier_replay(edge, thr, TRACES, confirmer=confirmer)
    # The heavy model is invoked only on edge-flagged traffic.
    assert confirmer.calls == n_flagged
    assert result["backend_confirmed"] == n_flagged
    assert result["backend_load"] == pytest.approx(n_flagged / len(TRACES))


def test_edge_threshold_at_fpr_is_finite():
    thr = edge_threshold_at_fpr(_edge(), TRACES, target_fpr=0.2)
    assert np.isfinite(thr)
