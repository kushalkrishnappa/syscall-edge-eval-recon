"""Trace-replay harness (Part B).

Injects ADFA-LD traces at the ring-buffer-consumer boundary of the runtime path
-- edge gate (the exported JSON scorer, numerically identical to the deployed Go
scorer, see ml.export + agent/edge) -> backend confirmer -- so the deployed
two-tier pipeline can be exercised and timed offline, without a live host. See
:mod:`replay.harness`.
"""
