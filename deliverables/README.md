# Behavioural Zero-Day Intrusion Detection from System-Call Sequences

**Team:** Kushal Krishnappa and Deepak Ramesh

**Course:** CS 5100 Foundations of Artificial Intelligence

This folder is a self-contained project. It holds the code, the notebook, the report, the slides and the tests for our syscall anomaly-detection study. It can be unzipped and run on its own.

## Project description

Signature-based defences only catch attacks that someone has already catalogued, so a genuinely new exploit slips through until an analyst writes a rule for it. Every attack still has to ask the kernel for what it wants through a system call, which makes the stream of system calls a process emits a faithful behavioural fingerprint. This project builds and evaluates an unsupervised host-intrusion detector on that signal.

The main objective is zero-day detection under a strict train-on-normal-only protocol. Every model is fit on normal traces alone and never sees an attack during training, so a flagged trace is simply one that looks unlike normal behaviour. We work on the public ADFA-LD benchmark, where each sample is a variable-length sequence of integer syscall IDs.

The scope is two tiers of models. The cheap **edge tier** uses TF-IDF over syscall n-grams feeding an Isolation Forest and a One-Class SVM. The heavier **backend tier** uses a compact causal Transformer language model scored by perplexity and an LSTM autoencoder scored by reconstruction error. We then combine the two into a **two-tier cascade** where the edge gates cheaply and the backend confirms only the traces the edge flags, which lets us read off the compute-and-precision trade-off a real deployment would tune.

The intended end goal of the wider effort is a two-tier eBPF edge-and-backend runtime that watches live syscalls on a host, but this project covers the offline modelling and evaluation only and claims no live-traffic accuracy.

## Results at a glance

Every number below comes straight from `report/results.json`, which the notebook writes. Recall is reported at a 5 percent false-positive rate.

| Model | Tier | ROC-AUC | Recall @ 5% FPR |
|---|---|---|---|
| Transformer language model | Backend | 0.8182 | 0.3499 |
| One-Class SVM (3-gram) | Edge | 0.7916 | 0.1501 |
| LSTM autoencoder | Backend | 0.5577 | 0.2319 |
| Isolation Forest (5-gram) | Edge | 0.4957 | 0.1247 |

The Transformer language model is the strongest detector at 0.8182 ROC-AUC. The One-Class SVM is a solid and much cheaper runner-up at 0.7916. The LSTM autoencoder lands in the middle at 0.5577. The Isolation Forest is effectively degenerate on this feature space at about 0.49 ROC-AUC, which is no better than chance.

The two-tier cascade reaches a recall of 0.1019 at a false-positive rate of 0.005 while sending only 18.8 percent of traffic to the backend. It trades a large slice of recall for a very low false-positive rate and a light backend load, which is the operating point an always-on gate would want.

## Tools and libraries used

The project is written in Python 3.12. The pinned dependencies live in `requirements.txt`.

| Library | Role |
|---|---|
| NumPy | numerical arrays |
| SciPy | sparse matrices and stats |
| scikit-learn | TF-IDF, Isolation Forest, One-Class SVM and metrics |
| PyTorch | Transformer language model and LSTM autoencoder |
| Matplotlib | figures |
| pandas | tabular summaries |
| Jupyter | the end-to-end notebook |
| ipykernel and nbconvert | notebook execution |
| pytest | unit tests for the pipeline |

## Folder structure

```
.
├── README.md            this file
├── requirements.txt     pinned Python dependencies
├── make_submission.py   assembles the submission zip
├── conftest.py          puts the project root on sys.path for the tests
├── src/                 the reusable pipeline package
│   ├── data.py          ADFA-LD loading and n-gram helpers
│   ├── features.py      TF-IDF featuriser over syscall n-grams
│   ├── models.py        edge detectors and deep backends
│   └── evaluation.py    ranking metrics and operating points
├── scripts/
│   └── download_data.py fetches ADFA-LD into data/adfa-ld
├── tests/               pytest unit tests for the pipeline
├── notebook/            the executed end-to-end notebook
├── report/              report.pdf, report.md, results.json and figures/
└── slides/              the presentation deck
```

## Setup and run instructions

These steps assume a fresh copy of this folder and a working Python 3.12. Run them from the project root.

1. Create and activate a virtual environment. Plain venv works and uv works too if you have it (`uv venv .venv`).

   ```bash
   python -m venv .venv && source .venv/bin/activate
   ```

2. Install the dependencies.

   ```bash
   pip install -r requirements.txt
   ```

3. Register the Jupyter kernel the notebook expects. The notebook is pinned to a kernel named `syscall-anomaly`.

   ```bash
   python -m ipykernel install --user --name syscall-anomaly
   ```

4. Download the dataset. This fetches ADFA-LD into `data/adfa-ld`.

   ```bash
   python scripts/download_data.py
   ```

   The dataset is the ADFA-LD benchmark from UNSW, available at [https://research.unsw.edu.au/projects/adfa-ids-datasets](https://research.unsw.edu.au/projects/adfa-ids-datasets). It is not shipped with this folder and the script fetches it on demand.

5. Run the unit tests. All 21 should pass.

   ```bash
   pytest tests/
   ```

6. Execute the notebook end to end. This runs the whole pipeline and regenerates `report/figures` and `report/results.json`.

   ```bash
   jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=syscall-anomaly notebook/CS5100_syscall_anomaly_detection.ipynb
   ```

7. Open the written deliverables. The report is pre-rendered so you do not need to build it.

   ```bash
   open report/report.pdf
   open slides/CS5100_presentation.pptx
   ```

## Honest limitations

ADFA-LD is a small 2013 benchmark and it comes with no session grouping, so a trace is a single process rather than a full attack campaign. Under the unsupervised zero-day setting the numbers are modest by construction, since a detector that never sees an attack has to rely on how far a trace drifts from normal. The figures here are ranking metrics on one fixed benchmark and we claim no live-traffic accuracy. Treat them as a comparison between model families on a shared yardstick, not as a production detection rate.
