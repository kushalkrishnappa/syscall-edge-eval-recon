"""Replay ADFA-LD traces through the deployed two-tier runtime path.

The runtime path is: edge gate (exported-JSON IsolationForest scorer -- the same
math the Go agent runs, verified bit-exact in Task 6) -> for edge-flagged traces
only, the backend confirmer (deep model re-scoring). This module reproduces that
path offline over a batch of traces and times the edge tier, so the deployed
pipeline can be validated and measured against the NFRs without a live host.

Reusable/tested logic lives here; a thin CLI (``python -m replay.harness``) is
provided for the demo.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np

from ml.export.edge_json import score_traces as edge_score_traces


def replay_edge(edge_export: dict, traces: Sequence[Sequence[int]]) -> dict:
    """Score `traces` through the edge scorer and time it.

    Returns the per-trace anomaly ``scores`` plus timing: total wall time and
    mean milliseconds per trace (the edge NFR is < 5 ms/trace).
    """
    if len(traces) == 0:
        raise ValueError("no traces to replay")
    start = time.perf_counter()
    scores = edge_score_traces(edge_export, traces)
    elapsed = time.perf_counter() - start
    return {
        "scores": scores,
        "n": len(traces),
        "total_s": elapsed,
        "ms_per_trace": 1000.0 * elapsed / len(traces),
    }


def two_tier_replay(
    edge_export: dict,
    edge_threshold: float,
    traces: Sequence[Sequence[int]],
    *,
    confirmer=None,
) -> dict:
    """Run the two-tier cascade over `traces`.

    The edge gate flags traces scoring strictly above `edge_threshold`; only
    those go to the `confirmer` (a :class:`backend.confirmer.BackendConfirmer`),
    mirroring the deployment where the heavy model runs only on flagged traffic.

    Returns counts (edge-flagged, backend-confirmed), the backend compute load
    (fraction of traffic the confirmer had to score), and edge latency.
    """
    edge = replay_edge(edge_export, traces)
    scores = edge["scores"]
    flagged = [i for i, s in enumerate(scores) if s > edge_threshold]

    result = {
        "n": len(traces),
        "edge_flagged": len(flagged),
        "edge_flag_rate": len(flagged) / len(traces),
        "edge_ms_per_trace": edge["ms_per_trace"],
    }
    if confirmer is not None:
        confirmed = sum(
            1 for i in flagged if confirmer.confirm(list(traces[i]))["confirmed"]
        )
        result["backend_confirmed"] = confirmed
        # The heavy model is invoked only on edge-flagged traffic.
        result["backend_load"] = len(flagged) / len(traces)
    return result


def edge_threshold_at_fpr(
    edge_export: dict, normal_traces: Sequence[Sequence[int]], target_fpr: float
) -> float:
    """Pick an edge threshold giving ~`target_fpr` on `normal_traces`.

    Uses the (1 - target_fpr) empirical quantile of edge scores on normal
    traffic -- the same operating-point convention as ml.eval.metrics.
    """
    scores = edge_score_traces(edge_export, normal_traces)
    return float(np.quantile(scores, 1.0 - target_fpr))
