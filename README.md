# Syscall-derived zero-day anomaly detection with a two-tier eBPF runtime

A reproducible **zero-day** (train-on-normal-only) host intrusion detector for
system-call traces, plus a **two-tier runtime prototype** — a lightweight edge
gate and a heavier backend confirmer — demonstrated end-to-end.

- **The science** (Python, `ml/` + `notebooks/`): an unsupervised anomaly
  detector evaluated on ADFA-LD under a strict zero-day protocol.
- **The prototype** (Go + Python, `agent/` + `backend/` + `replay/`): a
  cgroup-scoped eBPF syscall sensor feeding a pure-Go edge scorer that gates a
  Python deep-model confirmer.

Design + rationale: `docs/superpowers/specs/2026-07-24-syscall-zeroday-two-tier-design.md`.

> **Honesty up front.** Accuracy numbers come from a **2013 benchmark** (ADFA-LD)
> under an unsupervised, per-trace, no-session-grouping setting. They are
> deliberately **lower** than the source paper's *supervised* BERT (~0.94
> recall@5%FPR) — that is a different, easier problem. The live runtime is
> **functionally** demonstrated (plumbing), not accuracy-validated on live
> traffic. No live-traffic accuracy claims are made.

## Results at a glance

Zero-day protocol: fit on normal `Training` only, calibrate a threshold on
normal `Validation`, measure recall on held-out `Attack_Data_Master`.

| Model (tier) | ROC-AUC | recall@1%FPR | recall@5%FPR | notebook |
|---|---|---|---|---|
| Isolation Forest (edge) | ~0.50 | ~0.02 | ~0.09 | 02 |
| One-Class SVM (edge) | 0.79 / 0.74 | 0.055 | 0.15 | 02 |
| **Transformer LM (backend)** | **0.818** | **0.160** | **0.350** | 03, 04 |
| LSTM autoencoder (backend) | 0.558 | 0.047 | 0.232 | 04 |

**Findings.** Isolation Forest is **degenerate** on this sparse TF-IDF
representation (≈ random); One-Class SVM works as the edge baseline. The
autoregressive **Transformer LM is the strongest detector** and clearly beats
the LSTM autoencoder head-to-head. **Two-tier cascade** (edge OC-SVM @20%FPR →
LM confirm @1%FPR): the backend scores only **18.8%** of traffic (~5.3× compute
cut) and false alarms halve (FPR 0.005), at a recall cost (0.102) — the honest
gate/confirmer trade.

**Runtime NFR.** The pure-Go edge scorer reproduces the Python scores
bit-for-bit; edge latency ≈ **2.2 µs/trace** (15-tree fixture; ~0.03 ms/trace at
the 200-tree production size) — far under the <5 ms edge budget.

See `REPORT.md` for the full write-up.

## Repository layout

```
ml/          Python source of truth (importable, pytest-tested)
  data/      ADFA-LD loader, n-grams
  features/  TF-IDF over syscall n-grams
  models/    isolation_forest, ocsvm, transformer_lm, autoencoder, vocab, persistence
  eval/      zero-day protocol + metrics (ROC/PR AUC, recall@FPR, log(recall/FPR))
  export/    JSON export of the edge model + reference scorer (parity oracle)
notebooks/   narrative/results, committed executed: 01 data, 02 edge, 03 LM,
             04 autoencoder+two-tier, 05 export
agent/       Go runtime agent
  edge/      pure-Go edge scorer (loads the JSON model; parity-tested vs Python)
  window/    per-TID tumbling window manager (+ thread-exit eviction)
  alert/     JSON/HTTP(S) client to the backend confirmer
  bpf/       CO-RE eBPF sensor (Linux-only) + build/run README
  sensor/    Go eBPF loader (Linux) + non-Linux stub
backend/     Python confirmer service (loads a saved deep model, re-scores)
replay/      trace-replay harness (offline ↔ runtime bridge) + NFR
scripts/     dataset download, golden-fixture generator
tests/       pytest suite + committed cross-language golden fixture
```

## Reproduce

Prerequisites: Python 3.12 + [uv](https://docs.astral.sh/uv/), Go ≥ 1.24.
(ADFA-LD is not vendored — it is fetched locally and gitignored.)

```sh
# 1. Environment (runtime deps are lean: numpy/scipy/scikit-learn; extras add
#    jupyter + torch).
uv sync --all-extras

# 2. Fetch ADFA-LD (833 train / 4372 validation / 746 attack traces).
uv run python scripts/download_adfa_ld.py

# 3. Python tests (loader, features, models, metrics, export parity, persistence,
#    backend confirmer incl. a live HTTP round-trip, replay).
uv run pytest tests/            # 141 passing

# 4. Run the notebooks (committed already executed; kernel: syscall-anomaly).
uv run jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=syscall-anomaly notebooks/0*.ipynb

# 5. Go agent tests + edge-latency benchmark (OS-independent parts).
go -C agent test ./...
go -C agent test -bench=ScoreTrace -run='^$' ./edge

# 6. Regenerate the cross-language golden parity fixture (optional).
uv run python scripts/make_edge_parity_fixture.py
```

The **eBPF sensor** (`agent/bpf/`) is Linux-only and is built/run on a Linux
host (kernel ≥ 5.8) per `agent/bpf/README.md`; it is not compiled in a macOS dev
environment. Everything else above runs on macOS/Linux.

## How offline ↔ runtime is bridged

The Go edge scorer is a straight port of the Python reference scorer in
`ml/export/edge_json.py`, pinned to it by a **committed golden fixture**
(`tests/fixtures/edge_export/`) that both languages score identically (verified
to < 1e-9, in practice bit-exact). So the deployed edge tier computes exactly
what the notebooks evaluate; the `replay/` harness runs ADFA-LD traces through
that same two-tier path and measures it. The live eBPF layer adds only
capture/windowing on top of the verified scorer.

## Honest limitations

- ADFA-LD (2013) has no PID/session grouping and is small; zero-day forbids the
  paper's attack-label-based cleaning. Numbers are modest **by construction**.
- Isolation Forest is degenerate here; it is exported for the runtime **plumbing
  demo**, while OC-SVM / the deep backends carry the detection accuracy.
- The eBPF sensor is a Linux-only reference implementation, verified on Linux,
  not in this repo's CI/dev host.
