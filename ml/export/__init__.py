"""Serialization of the trained edge model to dependency-light formats.

The edge tier (TF-IDF n-gram featurizer + IsolationForest) is exported to plain
JSON so a downstream pure-Go scorer can load and evaluate it without a Python
runtime or sklearn. See :mod:`ml.export.edge_json`.
"""
