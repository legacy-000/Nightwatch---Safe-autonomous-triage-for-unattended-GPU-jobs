"""Deterministic citation check: a quote counts only if it appears verbatim
(after whitespace normalisation) in the stored output of the cited tool call.

The model never decides whether its own citations are valid. Plain code does.
"""
from __future__ import annotations

from .records import Claim, ToolCall

MIN_QUOTE_CHARS = 8  # stops trivial quotes like "a" or "error" from counting


def _norm(text: str) -> str:
    return " ".join(text.split())


def verify_claims(claims: list[Claim], tool_calls: list[ToolCall]) -> float:
    """Mark every factual claim verified/not, return the fraction that verified.

    Only claims of kind "fact" are checked: a fact is verified only if it has at
    least one citation and *every* citation is found. Inferences are the agent's
    reasoning; they are left unchecked and never count as evidence. No factual
    claims at all gives 0.0, so an answer made only of inferences cannot act.
    """
    outputs = {tc.call_id: _norm(tc.output) for tc in tool_calls}
    facts = [c for c in claims if c.kind == "fact"]
    for claim in facts:
        all_ok = bool(claim.citations)
        for cit in claim.citations:
            q = _norm(cit.quote)
            cit.verified = (
                len(q) >= MIN_QUOTE_CHARS and cit.call_id in outputs and q in outputs[cit.call_id]
            )
            all_ok = all_ok and cit.verified
        claim.verified = all_ok
    if not facts:
        return 0.0
    return sum(1 for c in facts if c.verified) / len(facts)
