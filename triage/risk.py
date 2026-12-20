"""Risk of acting on a diagnosis.

Four components, each 0..1, combined with max() so one dangerous component
cannot be averaged away:

- blast_radius, irreversibility: fixed properties of the *action*, defined in
  code (actions.py), never estimated by the model.
- evidence_weakness: 1 - fraction of claims whose citations verified. Computed
  by code (verify.py), not self-reported by the model.
- severity: the agent's estimate of how bad the fault is (0..1), clamped. This
  is the only model-supplied number, and it can only push toward escalation
  when high.

Thresholds are not calibrated on real data. They are a starting point to be
tuned on a development split (see DESIGN.md).
"""
from __future__ import annotations

from .records import RiskAssessment


def clamp(x: float) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return 1.0  # unparseable numbers are treated as maximum risk
    if v != v:  # NaN
        return 1.0
    return max(0.0, min(1.0, v))


def assess(
    *,
    blast_radius: float,
    irreversibility: float,
    verified_fraction: float,
    severity: float,
    threshold: float,
    justification: str = "",
) -> RiskAssessment:
    br = clamp(blast_radius)
    irr = clamp(irreversibility)
    # verified_fraction is a GOOD quantity: an unusable value must mean "nothing verified" (weakness 1.0),
    # not clamp()'s "maximum" of 1.0, which would read as "everything verified" (weakness 0.0).
    try:
        vf = float(verified_fraction)
        vf = 0.0 if vf != vf else max(0.0, min(1.0, vf))
    except (TypeError, ValueError):
        vf = 0.0
    weak = 1.0 - vf
    sev = clamp(severity)
    return RiskAssessment(
        blast_radius=br,
        irreversibility=irr,
        evidence_weakness=weak,
        severity=sev,
        score=max(br, irr, weak, sev),
        threshold=clamp(threshold),
        justification=justification,
    )
