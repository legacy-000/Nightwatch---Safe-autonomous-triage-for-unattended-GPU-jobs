"""Incident record: what happened, why, what the agent did, with checkable evidence.

Everything here is plain data. The record is the audit trail: every claim carries
citations (tool-call id + quoted text) and `verify.py` marks each citation
verified or not by checking the quote against the stored tool output.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass
class ToolCall:
    call_id: str
    name: str
    args: dict
    output: str

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.output.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict:
        return {
            "call_id": self.call_id,
            "name": self.name,
            "args": self.args,
            "output": self.output,
            "sha256": self.sha256,
        }


@dataclass
class Citation:
    call_id: str
    quote: str
    verified: Optional[bool] = None


@dataclass
class Claim:
    text: str
    citations: list[Citation] = field(default_factory=list)
    verified: Optional[bool] = None
    # "fact" needs verified citations; "inference" is the agent's reasoning, shown but never evidence
    kind: str = "fact"


@dataclass
class RiskAssessment:
    blast_radius: float
    irreversibility: float
    evidence_weakness: float
    severity: float
    score: float
    threshold: float
    justification: str = ""

    @property
    def exceeds_threshold(self) -> bool:
        return self.score > self.threshold


@dataclass
class Incident:
    incident_id: str
    trigger: dict
    tool_calls: list[ToolCall] = field(default_factory=list)
    diagnosis: str = ""
    why: str = ""
    claims: list[Claim] = field(default_factory=list)
    proposed_action: Optional[dict] = None
    risk: Optional[RiskAssessment] = None
    simulation: Optional[dict] = None
    # every parameter set that was simulated: {"params", "source", "ok", "exit", "tail"}
    candidates: list = field(default_factory=list)
    chosen_action: Optional[dict] = None  # what was (or would be) applied, after the candidate search
    # set when only the risk was too high: the best simulated fix, waiting for a human to approve it
    approval: Optional[dict] = None
    execution: Optional[dict] = None
    rollback: Optional[str] = None
    # "auto_fixed" | "escalated" | "would_execute" (dry run, simulation passed)
    decision: str = "escalated"
    decision_reasons: list[str] = field(default_factory=list)
    agent_notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["tool_calls"] = [tc.to_dict() for tc in self.tool_calls]
        if self.risk is not None:
            d["risk"]["exceeds_threshold"] = self.risk.exceeds_threshold
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)

    def to_markdown(self) -> str:
        lines = [f"# Incident {self.incident_id}", ""]
        lines += ["## Trigger", "```json", json.dumps(self.trigger, indent=2), "```", ""]
        lines += ["## What happened", self.diagnosis or "_no diagnosis (agent abstained or failed)_", ""]
        lines += ["## Why it happened", self.why or "_not determined_", ""]
        lines.append("## Evidence")
        if not self.claims:
            lines.append("_no claims_")
        for c in self.claims:
            mark = {True: "VERIFIED", False: "NOT VERIFIED", None: "unchecked"}[c.verified]
            if c.kind == "inference":
                lines.append(f"- [inference, not evidence] {c.text}")
                continue
            lines.append(f"- [{mark}] {c.text}")
            for cit in c.citations:
                cm = {True: "ok", False: "NOT FOUND in tool output", None: "unchecked"}[cit.verified]
                lines.append(f"    - ({cit.call_id}, {cm}) `{cit.quote}`")
        lines.append("")
        lines.append("## Proposed action")
        lines.append(f"`{json.dumps(self.proposed_action)}`" if self.proposed_action else "_none_")
        lines.append("")
        if self.risk is not None:
            r = self.risk
            lines += [
                "## Risk",
                f"score **{r.score:.2f}** vs threshold {r.threshold:.2f} "
                f"(blast radius {r.blast_radius:.2f}, irreversibility {r.irreversibility:.2f}, "
                f"evidence weakness {r.evidence_weakness:.2f}, severity {r.severity:.2f})",
                r.justification,
                "",
            ]
        lines.append("## What the system did")
        lines.append(f"decision: **{self.decision}**")
        for reason in self.decision_reasons:
            lines.append(f"- {reason}")
        if self.candidates:
            lines.append(f"- simulated {len(self.candidates)} candidate(s):")
            for c in self.candidates:
                lines.append(f"    - `{json.dumps(c['params'])}` ({c['source']}): "
                             f"{'passed' if c['ok'] else 'failed'}")
        if self.chosen_action:
            lines.append(f"- chosen: `{json.dumps(self.chosen_action)}`")
        if self.simulation is not None:
            lines.append(f"- simulation: `{json.dumps(self.simulation)}`")
        if self.approval:
            a = self.approval
            lines += ["", "## Waiting for your approval",
                      f"Best fix that passed simulation: `{a['action']} {json.dumps(a['params'])}` (risk {a['risk']}).",
                      f"Nothing was changed. To apply it: `{a['command']}`", ""]
        if self.execution is not None:
            lines.append(f"- execution: `{json.dumps(self.execution)}`")
        if self.rollback:
            lines.append(f"- rollback: {self.rollback}")
        lines.append("")
        lines.append(
            "_Note: the diagnosis and 'why' text are the agent's written explanation. "
            "Only the verified quotes and the tool log are evidence._"
        )
        return "\n".join(lines) + "\n"
