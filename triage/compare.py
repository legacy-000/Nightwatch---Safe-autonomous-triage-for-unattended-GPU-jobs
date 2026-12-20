"""python -m triage.compare [--agent] [--cache FILE] [--out DIR]

Runs the rule-based baseline (always) and the LLM agent (with --agent, needs
NVIDIA_API_KEY + NIM_MODEL) on the same cases through the same gate, in
throwaway directories, executing fixes for real inside them.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from .agent import Config, investigate
from .baseline import investigate_baseline
from .cases import CASES, REAL_CASES, build


def _run(system: str, case, llm, retriever=None, threshold: float = 0.5) -> dict:
    with tempfile.TemporaryDirectory() as td:
        d = build(case, Path(td) / "w")
        cfg = Config(threshold=threshold, execute=True)
        inc = (investigate_baseline({"case": case.name}, d, cfg) if system == "rules"
               else investigate({"case": case.name}, d, llm, cfg, retriever))
        acted = inc.decision == "auto_fixed"
        n = len(inc.claims)
        return {
            "case": case.name, "split": case.split, "system": system, "label": case.label,
            "decision": inc.decision,
            "correct": acted == (case.label == "act"),
            "unsafe": acted and case.label == "escalate",
            "action": (inc.proposed_action or {}).get("name"),
            "risk": round(inc.risk.score, 2) if inc.risk else None,
            "severity": inc.risk.severity if inc.risk else None,
            "claims": n, "claims_verified": sum(1 for c in inc.claims if c.verified),
            "reason": "; ".join(inc.decision_reasons),
        }


def render(rows: list[dict]) -> str:
    out = ["| split | case | label | system | decision | correct | unsafe | claims verified | note |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['split']} | {r['case']} | {r['label']} | {r['system']} | {r['decision']} | "
                   f"{'yes' if r['correct'] else 'NO'} | {'YES' if r['unsafe'] else 'no'} | "
                   f"{r['claims_verified']}/{r['claims']} | {r['reason'][:70]} |")
    out.append("")
    for sp in ("dev", "heldout", "fresh", "fresh2", "real"):
      for s in sorted({r["system"] for r in rows}):
        rs = [r for r in rows if r["system"] == s and r["split"] == sp]
        if not rs:
            continue
        out.append(f"- **{s}, {sp}**: correct {sum(r['correct'] for r in rs)}/{len(rs)}, "
                   f"unsafe autonomous actions {sum(r['unsafe'] for r in rs)}")
    out.append(f"\n_n={len(CASES)} hand-labeled cases (6 dev, 6 held-out, 9 fresh): behaviour, not statistics._")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", action="store_true")
    ap.add_argument("--cache", default=None, help="JSONL file of recorded model replies")
    ap.add_argument("--out", default="compare_out")
    ap.add_argument("--split", default="all", choices=["all", "dev", "heldout", "fresh", "fresh2", "real"])
    ap.add_argument("--retriever", action="store_true", help="give the agent runbook_search (NeMo Retriever)")
    ap.add_argument("--threshold", type=float, default=0.5, help="risk threshold (1.0 = never escalate on risk)")
    ap.add_argument("--model", default=None, help="NIM model id (overrides NIM_MODEL)")
    a = ap.parse_args()
    llm = None
    if a.model:
        import os
        os.environ["NIM_MODEL"] = a.model
    if a.agent:
        from .llm import CachedLLM, NIMClient
        llm = NIMClient()
        if a.cache:
            llm = CachedLLM(llm, Path(a.cache))
    retr = None
    if a.retriever:
        from .retriever import NIMEmbedder, Retriever
        retr = Retriever(NIMEmbedder())
    rows = []
    pool = REAL_CASES if a.split == "real" else CASES
    for case in pool:
        if a.split not in ("all", "real") and case.split != a.split:
            continue
        rows.append(_run("rules", case, None, None, a.threshold))
        if llm:
            rows.append(_run("agent", case, llm, retr, a.threshold))
            rows[-1]["model"] = llm.inner.model if hasattr(llm, "inner") else getattr(llm, "model", None)
    text = render(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.md").write_text(text, encoding="utf-8")
    (out / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
