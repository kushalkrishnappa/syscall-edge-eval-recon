"""Python backend confirmer service (Part B).

Receives edge-flagged syscall sequences from the Go agent and re-scores them
with the trained deep backend model(s) as a high-precision confirmer, to
suppress edge false positives before emitting a final alert. See
:mod:`backend.confirmer` (decision core) and :mod:`backend.service` (HTTP layer).
"""
