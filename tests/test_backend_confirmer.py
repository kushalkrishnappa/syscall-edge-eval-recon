"""Tests for the backend confirmer (Task 8): precision-biased re-scoring service.

The backend receives edge-flagged sequences and re-scores them with the trained
deep model(s) to suppress edge false positives. We test the decision core and a
real HTTP round-trip (the runtime plumbing) against a tiny saved model.
"""

import http.client
import json
import sys
import threading
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

# backend/ is a top-level package (repo layout), not pip-installed; ensure the
# repo root is importable regardless of how pytest is invoked.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.confirmer import BackendConfirmer  # noqa: E402
from backend.service import handle_confirm_request, make_handler  # noqa: E402
from ml.models.persistence import save_deep_model  # noqa: E402
from ml.models.transformer_lm import (  # noqa: E402
    SyscallTransformerLM,
    make_windows,
    train_lm,
)
from ml.models.vocab import SyscallVocab  # noqa: E402

WINDOW, STRIDE = 8, 4
NORMAL = list((10, 11, 12)) * 6            # the trained cycle
ANOMALOUS = [12, 10, 12, 11, 10, 10, 12, 11, 12, 10, 11, 11]  # broken transitions


@pytest.fixture(scope="module")
def saved_lm(tmp_path_factory):
    seqs = [list((10, 11, 12)) * 6 for _ in range(30)]
    vocab = SyscallVocab.build(seqs)
    windows = make_windows(
        [vocab.encode(s, add_bos_eos=True) for s in seqs], window=WINDOW, stride=STRIDE
    )
    torch.manual_seed(0)
    model = SyscallTransformerLM(
        vocab_size=vocab.size, d_model=16, nhead=2, num_layers=1,
        dim_feedforward=32, dropout=0.0, max_len=WINDOW,
    )
    train_lm(model, windows, window=WINDOW, stride=STRIDE, epochs=60,
             lr=1e-2, batch_size=32, seed=0)
    path = tmp_path_factory.mktemp("models") / "lm.pt"
    save_deep_model(model, vocab, path)
    return path


def _confirmer_with_midpoint_threshold(saved_lm):
    c = BackendConfirmer.from_saved(saved_lm, lm_threshold=0.0)
    s_norm = c.score(NORMAL)["transformer_lm"]
    s_anom = c.score(ANOMALOUS)["transformer_lm"]
    assert s_anom > s_norm, "trained LM should score the broken sequence higher"
    c.lm_threshold = (s_norm + s_anom) / 2.0
    return c


def test_confirm_flags_anomalous_but_not_normal(saved_lm):
    c = _confirmer_with_midpoint_threshold(saved_lm)
    assert c.confirm(ANOMALOUS)["confirmed"] is True
    assert c.confirm(NORMAL)["confirmed"] is False


def test_confirm_reports_scores_and_primary(saved_lm):
    c = _confirmer_with_midpoint_threshold(saved_lm)
    out = c.confirm(NORMAL)
    assert out["primary"] == "transformer_lm"
    assert "transformer_lm" in out["scores"]
    assert out["threshold"] == c.lm_threshold


def test_handle_request_rejects_bad_payload(saved_lm):
    c = BackendConfirmer.from_saved(saved_lm, lm_threshold=0.0)
    with pytest.raises(ValueError):
        handle_confirm_request(c, {"pid": 1})  # no 'sequence'
    with pytest.raises(ValueError):
        handle_confirm_request(c, {"sequence": "not-a-list"})


def test_handle_request_passes_through_context(saved_lm):
    c = _confirmer_with_midpoint_threshold(saved_lm)
    resp = handle_confirm_request(c, {"sequence": ANOMALOUS, "pid": 4242,
                                      "context": "svc-x"})
    assert resp["pid"] == 4242
    assert resp["context"] == "svc-x"
    assert resp["confirmed"] is True


def test_http_confirm_roundtrip(saved_lm):
    from http.server import HTTPServer

    c = _confirmer_with_midpoint_threshold(saved_lm)
    server = HTTPServer(("127.0.0.1", 0), make_handler(c))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port)
        conn.request(
            "POST", "/confirm",
            json.dumps({"sequence": ANOMALOUS, "pid": 99}),
            {"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        assert resp.status == 200
        data = json.loads(resp.read())
        assert data["confirmed"] is True
        assert data["pid"] == 99
        assert "scores" in data
        conn.close()
    finally:
        server.shutdown()
        server.server_close()
