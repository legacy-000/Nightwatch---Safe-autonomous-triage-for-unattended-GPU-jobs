"""python -m triage.cli --workdir DIR --alert "text" [--execute]

Uses NVIDIA NIM (needs NVIDIA_API_KEY and NIM_MODEL). Dry run unless --execute.
Writes incidents/<id>.json|md into the workdir (never overwritten) and delivers every
escalation to an inbox. Exit 0 = no human needed, 3 = escalated, 4 = escalated but delivery failed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from . import unattended
from .agent import Config
from .llm import NIMClient
from .watchdog_adapter import parse_alert


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--alert", required=True, help="watchdog output text or @file")
    ap.add_argument("--execute", action="store_true", help="actually apply low-risk fixes")
    ap.add_argument("--retriever", action="store_true", help="enable runbook_search (NeMo Retriever)")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--max-seconds", type=float, default=300.0)
    ap.add_argument("--inbox", help="escalation inbox (default: <workdir>/escalations.jsonl)")
    ap.add_argument("--notify-cmd", help="command that receives each escalation as JSON on stdin")
    a = ap.parse_args()
    try:
        text = Path(a.alert[1:]).read_text(encoding="utf-8") if a.alert.startswith("@") else a.alert
        trigger = parse_alert(text)
    except Exception as e:
        trigger = {"raw": f"unreadable alert: {type(e).__name__}"}
    retr = None
    if a.retriever:
        try:
            from .retriever import NIMEmbedder, Retriever
            retr = Retriever(NIMEmbedder())
        except Exception:
            retr = None  # runbook search is optional; the investigation can proceed without it
    inc, code = unattended.run(
        trigger, Path(a.workdir), lambda: NIMClient(timeout=90),
        Config(a.threshold, execute=a.execute, max_seconds=a.max_seconds), retr,
        unattended.Settings(inbox=Path(a.inbox) if a.inbox else None, notify_cmd=a.notify_cmd))
    print(f"{inc.incident_id}: {inc.decision}")
    for r in inc.decision_reasons:
        print(" -", r)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
