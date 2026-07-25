# Design: Syscall-Derived Zero-Day Anomaly Detection with a Two-Tier eBPF Runtime

## Context

**Problem.** Signature-based tools miss zero-day exploits and fileless malware, but any
payload must interact with the kernel via syscalls. Profiling the *normal* syscall behavior
of a service and flagging deviations gives a behavioral, signature-free detector.

**What prompted this.** Two source docs exist in `docs/`:
- The **PRD** (`ML_Syscall_Anomaly_Detection_Report_PRD.pdf`): ADFA-LD → 3-gram → TF-IDF →
  Isolation Forest (unsupervised) + an eBPF edge agent shipping alerts to a SIEM.
- **Chen et al. 2021** (`Data Curation...pdf`): a *data-centric* HIDS study concluding that
  BERT/GPT-2 are the best models — but as **supervised** classifiers, and it ranks ADFA-LD
  as its **worst** dataset (2013, kernel 2.6.38, no PID grouping).

These two recommend incompatible paradigms (unsupervised zero-day vs. supervised known-attack)
and a model (BERT-110M) that violates the PRD's edge NFRs. This design reconciles them.

**Intended outcome.** A reproducible **zero-day** (train-on-normal-only) anomaly detector
evaluated on ADFA-LD, plus a **working two-tier eBPF runtime prototype** (lightweight edge
gate + heavy backend confirmer) demonstrated end-to-end. Deliverable = research report
(the numbers) + functional prototype (the plumbing).

## Locked decisions (from brainstorming)

| Fork | Decision |
|---|---|
| Detection paradigm | **Zero-day**: train on normal only, flag deviations |
| Model topology | **Two-tier**: light edge (Isolation Forest) + heavy backend |
| Dataset | **ADFA-LD only** |
| Deliverable | **Report + working prototype** (offline accuracy + functional runtime demo) |
| eBPF stack | **Go + cilium/ebpf** (CO-RE), kernel side in C |
| Backend model | **Both compared**: transformer LM (perplexity) + LSTM autoencoder (reconstruction) |

## Scope & honest limitations (stated up front)

- Accuracy numbers come from a **2013 benchmark**; the live pipeline is **functionally**
  demonstrated, **not** accuracy-validated on a live modern service. No live-traffic accuracy
  claims will be made.
- Zero-day forbids the paper's "remove overlap between normal & attack" cleaning (it needs
  attack labels). We dedup **within normal only** → expect lower-than-paper numbers; that is
  the correct harder-problem result, not a regression.
- ADFA-LD has **no PID** and is already per-process, so no PID grouping offline (the paper
  flags this as why ADFA-LD underperforms). The *runtime* agent DOES group by TID.
- eBPF is **Linux-only**; dev host is macOS → Part B runs in a Linux VM/CI.

---

## Part A — Offline zero-day core (Python, the science)

**Data.** ADFA-LD (public download; not vendored). Layout used by the PRD:
`Training_Data_Master/` (normal), `Validation_Data_Master/` (normal),
`Attack_Data_Master/<attack_type>/` (6 attack types). Each file = space-separated syscall IDs.

**Zero-day protocol.**
1. Fit everything (vectorizer, models, thresholds) on **normal only** (`Training` + calibrate
   on `Validation`).
2. Test on held-out normal (`Validation` split) + all of `Attack_Data_Master`.
3. Threshold chosen on normal to hit target FPR (report at FPR = 1% and 5%).

**Representations.**
- Edge tier: **n-gram sliding window → TF-IDF** (sparse), fit on normal only, `max_features`
  capped. N is a swept hyperparameter (**3 / 5 / 6** — PRD says 3, paper says 6; report the sweep).
- Backend tier: syscall-ID token sequences (fixed window) for the LM/autoencoder.

**Models.**
- Edge: **Isolation Forest** (primary) + **One-Class SVM** (baseline).
- Backend: **(1) compact transformer LM** over the ~340-token syscall vocab, trained on normal,
  anomaly score = per-sequence perplexity / pseudo-log-likelihood; **(2) LSTM seq autoencoder**,
  anomaly score = reconstruction error. Compared head-to-head.

**Evaluation.** ROC-AUC, PR-AUC, **recall@fixed-FPR** and the paper's **log(recall/FPR)** metric,
per-attack-type recall (which of the 6 ADFA-LD attack families are caught), plus per-tier
inference latency and model size (ties to NFRs). Contrast with the paper's supervised ADFA-LD
BERT (0.94/0.05-FPR) with an explicit "different, harder setting" caveat.

**Export.** Serialize the trained TF-IDF + Isolation Forest to **ONNX** (`skl2onnx`) for the Go edge.

---

## Part B — Two-tier eBPF runtime (Go + Python, the engineering artifact)

**Kernel (C, CO-RE, loaded by Go via cilium/ebpf):**
- Attach `raw_syscalls:sys_enter` → capture `(pid, tid, syscall_id, ts)` → **BPF ring buffer**.
- Attach `sched_process_exit` → signal thread termination (PRD REQ-02).
- **cgroup/PID filter** to scope tracing to the target service (improvement over the PRD, which
  traces the whole host — untenable volume).

**Userspace agent (Go):**
- Poll ring buffer; maintain `TID → sliding window` hash map; **evict on thread exit** (REQ-05).
- On window fill (configurable, default 50 — note the latency tension with the <5ms NFR, which
  we measure and discuss) → n-grams → TF-IDF → **Isolation Forest score via ONNX Runtime (Go)**.
  A hand-rolled Go tree-traversal scorer is the fallback (IF scoring is dependency-light).
- Edge is a **high-recall permissive gate**: on flag, emit JSON `(PID, cgroup/container ctx,
  raw sequence)` → backend over **TLS/gRPC** (REQ-08/09).

**Backend (Python service):**
- Receives flagged sequences; runs **transformer-LM perplexity + autoencoder** (the "both,
  compared" models) as a **high-precision confirmer** to suppress edge false positives; emits
  final SIEM alert.

**Corrected PRD requirements (physically impossible as written):**
- REQ-03 "zero dropped events during kernel panics" → reframed as *bounded, observable* drop
  rate with backpressure metrics (ring buffers drop under overflow; panics guarantee nothing).

**How the runtime is validated (given ADFA-LD-only):**
1. **Functional live demo:** toy service + scripted anomalous action on a Linux VM → show
   capture → edge flag → backend confirm → alert. Proves plumbing; no accuracy claim.
2. **Replay harness:** inject ADFA-LD normal+attack sequences at the ring-buffer-consumer
   boundary → confirm the *deployed* models reproduce the offline metrics in the runtime code
   path (bridges offline eval ↔ runtime without a live dataset).
3. **NFR measurement:** CPU%, RAM, per-batch latency vs PRD thresholds (<3% CPU, <150MB,
   <5ms edge). Backend latency reported separately (off the hot path).

---

## Repository structure (greenfield; polyglot Go + Python)

```
ml/         # Python: data, features, models, zero-day eval, ONNX export
  data/     #   ADFA-LD loader, n-gram, tf-idf
  models/   #   isolation_forest, ocsvm, transformer_lm, autoencoder
  eval/     #   zero-day protocol, metrics, per-attack-type, plots
  export/   #   skl2onnx export of edge model + vectorizer
agent/      # Go: cilium/ebpf loader, ringbuf consumer, TID state, ONNX edge scorer, TLS client
  bpf/      #   C CO-RE program (sys_enter, sched_process_exit)
backend/    # Python: gRPC/HTTP svc, transformer-LM + autoencoder re-scoring, SIEM emitter
replay/     # trace-replay harness (ADFA-LD -> agent inference path)
docs/       # existing PDFs + committed spec
```

## Key design decisions & deviations from the docs (rationale)

- **Custom compact transformer, not bert-base-uncased** — vocab is ~340; 110M params is both
  undeployable and unnecessary. Same perplexity idea, right-sized.
- **Dedup within normal only** — zero-day cannot use attack labels for cleaning.
- **cgroup-scoped tracing** — the PRD's host-wide `sys_enter` capture is untenable in volume.
- **Edge = recall-biased gate, backend = precision-biased confirmer** — this is what makes the
  two-tier split worthwhile; thresholds are tuned per tier accordingly.
- **ONNX for train/serve parity** — plus a Go-vs-Python scorer parity test to catch skew.

## Milestones

- **M1 — Offline core:** loader, n-gram/TF-IDF, IsolationForest + OC-SVM, zero-day protocol,
  metrics + per-attack-type + N-gram sweep. → reproducible results table.
- **M2 — Backend deep models:** transformer-LM (perplexity) + LSTM autoencoder, compared;
  wired as the confirm tier. → extended results, two-tier analysis.
- **M3 — Edge export + Go scorer:** skl2onnx export, Go ONNX scorer + Python-parity test.
- **M4 — eBPF sensor + agent (Linux VM):** sys_enter + sched_process_exit, ring buffer, TID
  grouping/eviction, cgroup filter, edge scoring, TLS/gRPC.
- **M5 — Integration + demo + NFRs:** replay harness, live functional demo, CPU/RAM/latency vs
  PRD, final report.

## Verification

- **Python:** pytest — loader, n-gram correctness (golden fixtures), threshold calibration,
  metric computation; end-to-end offline run produces the results table.
- **Go:** unit tests — ringbuf decode, TID grouping/eviction, n-gram windowing; **ONNX scorer
  parity** test (Go output == Python output for identical inputs).
- **Integration:** replay harness — known ADFA-LD trace → expected flag; live demo on Linux VM
  (kernel ≥5.8 for BPF ringbuf + CO-RE) → capture→flag→confirm→alert.
- **NFRs:** measured on the demo and reported against PRD thresholds honestly.

## Open risks

- ADFA-LD zero-day numbers may be modest (no PID grouping, 2013 data) — acceptable and expected;
  documented as a data-quality finding, echoing the paper's thesis.
- eBPF dev requires a Linux VM on the macOS host — environment setup is an explicit M4 prtask.
- Transformer-LM training on a tiny vocab may overfit/underfit — the autoencoder is the hedge
  (hence "both, compared").
```
