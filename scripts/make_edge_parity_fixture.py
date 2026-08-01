"""Generate the committed golden parity fixture for the pure-Go edge scorer (Task 6).

Deterministic and dataset-independent: it fits the edge model (TF-IDF n-grams +
IsolationForest) on a small fixed synthetic syscall corpus so the fixture can be
regenerated anywhere without ADFA-LD. It writes two small JSON files under
``tests/fixtures/edge_export/``:

* ``edge_model.json``   -- the exported edge model the Go scorer loads.
* ``parity_cases.json`` -- input traces + the expected anomaly score for each,
  computed by the Python reference scorer (which is itself pinned to live
  sklearn by tests/test_export.py).

The Go scorer (Task 6) must reproduce every ``expected_score`` from
``edge_model.json`` alone. A Python guard (tests/test_export_golden_fixture.py)
re-checks the committed fixture so it can never silently drift from the scorer.

Run:  .venv/bin/python scripts/make_edge_parity_fixture.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ml.export.edge_json import export_edge_model, score_traces
from ml.features.tfidf import NgramTfidf
from ml.models.isolation_forest import IsolationForestDetector

N = 5
MAX_FEATURES = 80
N_ESTIMATORS = 15
SEED = 0


def _corpus() -> list[list[int]]:
    """A small deterministic 'normal' syscall corpus with a little structure."""
    patterns = [
        [6, 174, 45, 3, 45, 6, 174, 45, 3, 5, 5, 6, 174, 45, 3, 1, 2, 3, 6, 174],
        [5, 5, 6, 174, 45, 3, 5, 6, 174, 45, 3, 45, 45, 6, 174, 45, 3, 5, 5, 5],
        [1, 2, 3, 6, 174, 45, 3, 1, 2, 3, 6, 174, 45, 3, 1, 2, 3, 45, 6, 174],
        [6, 174, 45, 3, 6, 174, 45, 3, 6, 174, 45, 3, 6, 174, 45, 3, 6, 174, 45, 3],
    ]
    return [list(p) for p in patterns for _ in range(8)]


def _parity_cases() -> list[list[int]]:
    """Traces spanning the scorer's paths: in-distribution, partly/fully
    out-of-vocab, short."""
    return [
        [6, 174, 45, 3, 6, 174, 45, 3, 6, 174, 45, 3, 6, 174, 45, 3],  # in-dist
        [5, 5, 6, 174, 45, 3, 5, 6, 174, 45, 3, 45, 45, 6, 174],       # in-dist
        [6, 174, 45, 3, 999, 42, 17, 8, 6, 174, 45, 3, 7, 7],          # partly OOV
        [999, 888, 777, 666, 555, 444, 333, 222],                      # fully OOV
        [7, 7, 7, 7, 7, 7, 7, 7, 7, 7],                                # repetitive OOV
        [1, 2, 3, 6, 174],                                             # short
    ]


def main() -> None:
    traces = _corpus()
    featurizer = NgramTfidf(n=N, max_features=MAX_FEATURES)
    X = featurizer.fit_transform(traces)
    detector = IsolationForestDetector(n_estimators=N_ESTIMATORS, random_state=SEED)
    detector.fit(X)

    edge = export_edge_model(featurizer, detector)

    cases = _parity_cases()
    ref_scores = score_traces(edge, cases)
    # Guard: the reference scorer must match live sklearn before we freeze it.
    live_scores = detector.anomaly_score(featurizer.transform(cases))
    assert np.allclose(ref_scores, live_scores, rtol=1e-6, atol=1e-9), (
        "reference scorer disagrees with live sklearn; refusing to write fixture"
    )

    out_dir = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "edge_export"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "edge_model.json").write_text(json.dumps(edge))
    (out_dir / "parity_cases.json").write_text(
        json.dumps(
            {"cases": [{"trace": t, "expected_score": float(s)}
                       for t, s in zip(cases, ref_scores)]},
            indent=2,
        )
    )
    print(f"wrote {out_dir}/edge_model.json "
          f"({(out_dir / 'edge_model.json').stat().st_size} bytes, "
          f"{N_ESTIMATORS} trees, {len(featurizer.idf_)} features)")
    print(f"wrote {out_dir}/parity_cases.json ({len(cases)} cases)")


if __name__ == "__main__":
    main()
