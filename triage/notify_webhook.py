"""Escalation -> webhook (Slack-style incoming webhook: POST {"text": ...}).

  set TRIAGE_WEBHOOK_URL in the environment (never in a file), then:
  python -m triage.watch ... --notify-cmd "python -m triage.notify_webhook"

Reads the escalation JSON on stdin. Exit 0 only if the endpoint answered 2xx; any failure exits 1 so the
caller reports it as an undelivered page (exit code 4 / heartbeat delivery_failures). The URL is never printed.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request


def clean(s, limit: int = 600) -> str:
    """Text that came from logs is data. Slack treats <!channel>, <@U123>, <http://x|y> as markup, so
    & < > are escaped, control characters dropped, and length bounded."""
    s = "".join(ch for ch in str(s) if ch == "\n" or (ch.isprintable() and ch not in "\u202e\u202d"))
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")[:limit]


def message(rec: dict) -> str:
    reasons = clean("; ".join(str(x) for x in (rec.get("reasons") or [])))
    tail = f"\naudit head: {clean(rec['audit_head'], 80)}" if rec.get("audit_head") else ""
    if isinstance(rec.get("approval"), dict):
        a = rec["approval"]
        tail = (f"\nAPPROVAL NEEDED: {clean(a.get('action'), 40)} {clean(a.get('params'), 120)} passed simulation; "
                f"apply with: {clean(a.get('command'), 200)}") + tail
    return (f":rotating_light: triage needs a human [{clean(rec.get('incident_id'), 40)}] in {clean(rec.get('workdir'), 200)}\n"
            f"{reasons}\nproposed: {clean(rec.get('proposed_action'), 200)}  risk: {clean(rec.get('risk'), 20)}{tail}")


def main() -> int:
    url = os.environ.get("TRIAGE_WEBHOOK_URL", "")
    if not url.startswith(("http://", "https://")):
        print("TRIAGE_WEBHOOK_URL is not set to an http(s) URL", file=sys.stderr)
        return 1
    try:
        rec = json.loads(sys.stdin.read())
        body = json.dumps({"text": message(rec)}).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return 0 if 200 <= r.status < 300 else 1
    except Exception as e:  # never echo the URL (it is a secret)
        print(f"webhook delivery failed: {type(e).__name__}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
