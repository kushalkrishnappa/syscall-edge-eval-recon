"""Guard the committed golden parity fixture against edge-scorer drift.

The fixture (tests/fixtures/edge_export/) is the frozen cross-language target the
Go edge scorer (Task 6) is tested against. This test re-scores the committed
input traces with the current Python reference scorer and asserts the results
still equal the committed expected scores (to near machine precision). If the
scorer or export schema ever changes incompatibly, this fails and the fixture
must be regenerated (scripts/make_edge_parity_fixture.py) and the Go side
updated in lockstep.
"""

import json
from pathlib import Path

import numpy as np

from ml.export.edge_json import load_edge_model, score_traces

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "edge_export"


def test_golden_fixture_reproduces_committed_scores():
    edge = load_edge_model(FIXTURE_DIR / "edge_model.json")
    cases = json.loads((FIXTURE_DIR / "parity_cases.json").read_text())["cases"]

    traces = [c["trace"] for c in cases]
    expected = np.array([c["expected_score"] for c in cases], dtype=float)
    got = score_traces(edge, traces)

    assert got.shape == expected.shape
    assert np.allclose(got, expected, rtol=1e-9, atol=1e-12)


def test_golden_fixture_has_enough_cases():
    cases = json.loads((FIXTURE_DIR / "parity_cases.json").read_text())["cases"]
    # Must exercise in-distribution, partly/fully out-of-vocab, and short traces.
    assert len(cases) >= 5
