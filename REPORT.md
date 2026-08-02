# Report: syscall-derived zero-day anomaly detection with a two-tier eBPF runtime

## 1. Problem and framing

Signature-based tooling misses zero-day exploits and fileless malware, but any
payload must reach the kernel via **syscalls**. Profiling the *normal* syscall
behavior of a service and flagging deviations gives a behavioral, signature-free
detector. This project delivers two things: a reproducible **zero-day**
(train-on-normal-only) detector evaluated on **ADFA-LD**, and a **two-tier eBPF
runtime prototype** (lightweight edge gate + heavy backend confirmer)
demonstrated end-to-end.

It reconciles two source documents that recommend incompatible paradigms: a PRD
(ADFA-LD → 3-gram → TF-IDF → Isolation Forest, unsupervised, eBPF edge agent)
and Chen et al. 2021 (BERT/GPT-2 are best — but as **supervised** classifiers,
and it ranks ADFA-LD as its worst dataset). We take the **unsupervised zero-day**
paradigm (the honest, harder problem), right-size the deep model (a compact
from-scratch Transformer, not BERT-110M), and build the runtime the PRD asks for.

## 2. Method

**Data.** ADFA-LD: `Training_Data_Master` (normal, 833), `Validation_Data_Master`
(normal, 4372), `Attack_Data_Master` (746 traces across 6 families: Adduser,
Hydra_FTP, Hydra_SSH, Java_Meterpreter, Meterpreter, Web_Shell). Each file is a
space-separated syscall-ID sequence.

**Zero-day protocol** (`ml/eval/protocol.py`). Fit everything (vectorizer,
models, thresholds) on **normal only**: train on `Training`, calibrate a
threshold on half of `Validation`, test on the other half of `Validation`
(normal) + all of `Attack`. Thresholds are chosen on normal to hit target
FPR ∈ {1%, 5%}. Deduplication is done **within normal only** (zero-day cannot use
attack labels), so numbers are expected to be lower than the paper's cleaned,
supervised setting — the correct harder-problem result.

**Representations & models.**
- **Edge tier** (`ml/features`, `ml/models`): n-gram sliding window → TF-IDF
  (n ∈ {3,5,6} swept), scored by **Isolation Forest** (primary per the PRD) and
  **One-Class SVM** (baseline).
- **Backend tier** (`ml/models`): syscall-ID token sequences scored by (1) a
  **compact causal Transformer LM** (anomaly = mean per-token NLL / perplexity)
  and (2) an **LSTM sequence autoencoder** (anomaly = reconstruction error),
  compared head-to-head.

**Metrics** (`ml/eval/metrics.py`): ROC-AUC, PR-AUC, recall at fixed FPR, the
paper's `log(recall/FPR)` detection lift, and per-attack-family recall.

Reusable logic lives in importable, pytest-tested `ml/*.py`; each modeling step
also ships a committed-executed `notebooks/NN_*.ipynb` narrative that imports it.

## 3. Results (offline science)

| Model | tier | ROC-AUC | PR-AUC | recall@1%FPR | recall@5%FPR |
|---|---|---|---|---|---|
| Isolation Forest | edge | ~0.50 | ~0.28 | ~0.02 | ~0.09 |
| One-Class SVM (n=3 / n=5) | edge | 0.79 / 0.74 | 0.50 | 0.039 / 0.055 | 0.15 |
| **Transformer LM** | backend | **0.818** | **0.635** | **0.160** | **0.350** |
| LSTM autoencoder | backend | 0.558 | 0.414 | 0.047 | 0.232 |

**Isolation Forest is degenerate** on the 2000-dim L2-normalized sparse TF-IDF
vectors (axis-aligned isolation finds no signal; attack traces are largely
out-of-vocabulary → near-zero vectors that "look normal"). Independently
reproduced with raw sklearn — a data/representation finding, not a bug. **OC-SVM
(RBF) works** and is the usable edge baseline.

**The Transformer LM is the strongest detector** (ROC-AUC 0.82) and **clearly
beats the LSTM autoencoder** (0.56); the autoencoder barely separates the classes
(mean anomaly score 2.23 normal vs 2.52 attack) because squashing a window into
one bottleneck vector discards the sequential structure the next-token LM
exploits. Per-family, Hydra_FTP/SSH are easiest (recall@1% ≈ 0.21 / 0.18),
Web_Shell hardest (≈ 0.09).

**Comparison to the paper.** Chen et al. report ~0.94 recall@5%FPR with a
*supervised* BERT on ADFA-LD — a different, easier setting that sees attack
labels at train time. Our unsupervised zero-day numbers are lower by design.

## 4. Two-tier analysis (notebook 04)

Edge gate (OC-SVM @ 20% FPR, recall-biased) → backend confirm (Transformer LM
@ 1% FPR, precision-biased); a trace alerts only if **both** fire.

| mode | recall | FPR | backend load |
|---|---|---|---|
| edge gate alone (@20%) | 0.607 | 0.188 | 100% |
| backend alone (@1%) | 0.160 | 0.010 | 100% |
| **two-tier cascade** | 0.102 | 0.005 | **18.8%** |

The cascade's win is **compute + precision**: the heavy model scores only ~19% of
traffic (~5.3× fewer invocations) and the false-alarm rate halves, at a recall
cost. `EDGE_GATE_FPR` tunes the trade — a deployment picks its point from its
backend budget and target recall.

## 5. Runtime prototype (the plumbing)

- **Export** (`ml/export`, notebook 05): the edge model serializes to
  dependency-light JSON (TF-IDF vocab/idf + IsolationForest trees). A pure-Python
  reference scorer reproduces live sklearn **exactly** (max abs diff 0.0).
- **Go agent** (`agent/`): `edge/` re-implements the scorer in pure Go, pinned to
  the Python reference by a committed golden fixture (parity < 1e-9). `window/`
  keeps a per-TID tumbling window with thread-exit eviction. `alert/` posts
  flagged windows to the backend over JSON/HTTP(S).
- **eBPF sensor** (`agent/bpf`, `agent/sensor`): a CO-RE program attaches
  `raw_syscalls:sys_enter` (→ ring buffer) and `sched:sched_process_exit`
  (→ evict), cgroup-scoped. **Linux-only; verified on Linux, not in this dev
  host.** PRD REQ-03 ("zero drops during panics", physically impossible) is
  reframed as bounded, observable ring-buffer drops.
- **Backend** (`backend/`): a stdlib-HTTP service loads a saved Transformer LM
  (persistence in `ml/models`) and confirms flagged sequences at a precision
  threshold; the autoencoder is a second opinion.
- **Replay + NFR** (`replay/`): injects traces at the ring-buffer-consumer
  boundary through the *deployed* edge scorer → backend, bridging offline eval to
  the runtime code path without a live host. Edge latency ≈ **2.2 µs/trace**
  (15-tree fixture; ~0.03 ms/trace at 200 trees) — far under the <5 ms budget.

## 6. Honest limitations

- ADFA-LD is a small 2013 benchmark with no PID/session grouping; the *runtime*
  agent does group by TID, but the *offline* numbers cannot.
- Isolation Forest is degenerate here and is shipped for **plumbing** parity, not
  accuracy; the accurate models (OC-SVM, Transformer LM) live in the science and
  the backend confirmer.
- The live eBPF path is a Linux-only reference implementation; its accuracy is
  bridged (not re-measured) via the parity fixture + replay harness.
- No live-traffic accuracy claims are made.

## 7. Reproducing

See `README.md` — `uv sync --all-extras`, `scripts/download_adfa_ld.py`,
`pytest tests/` (141 passing), re-execute `notebooks/`, `go -C agent test ./...`.
