"""Standalone syscall anomaly-detection project.

Self-contained reimplementation of the offline detector: a data layer over the
ADFA-LD benchmark, TF-IDF n-gram features, one-class edge detectors
(Isolation Forest, One-Class SVM), deep backend scorers (a compact causal
Transformer LM and an LSTM sequence autoencoder), and a one-class zero-day
evaluation protocol. Everything here depends only on the standard scientific
Python stack (numpy, scipy, scikit-learn, torch) and nothing outside this
package.
"""

__all__ = ["data", "features", "models", "evaluation"]
