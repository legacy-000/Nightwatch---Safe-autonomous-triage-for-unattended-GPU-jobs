r"""The human side of escalation: list what is waiting, acknowledge it, and check the watcher is alive.

  python -m triage.inbox list  --inbox DIR\escalations.jsonl     unacknowledged escalations
  python -m triage.inbox ack   --inbox ... ID [ID ...] | --all
  python -m triage.inbox check --root DIR [--max-age 1800]       exit 2 if the watcher's heartbeat is stale
                                                                  (exit 4: stale AND the alert itself failed; use --notify-cmd)

`check` is the dead-man switch: run it from something independent of the watcher (Task Scheduler,
another machine, cron). If the watcher dies, the escalations stop arriving, and silence looks the
same as "all fine" unless something checks the heartbeat.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import time
from pathlib import Path


def _acks_path(inbox: Path) -> Path:
    return inbox.with_suffix(inbox.suffix + ".acks")


def read(inbox: Path) -> list[dict]:
    if not inbox.exists():
        return []
    out = []
    for line in inbox.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # a torn last line must not hide the others
    return out


def acked(inbox: Path) -> set[str]:
    p = _acks_path(inbox)
    return set(p.read_text(encoding="utf-8").split()) if p.exists() else set()


def ack(inbox: Path, ids: list[str]) -> None:
    with open(_acks_path(inbox), "a", encoding="utf-8") as f:
        for i in ids:
            f.write(i + "\n")


def pending(inbox: Path) -> list[dict]:
    """One row per unacknowledged incident (reminders collapse onto their incident)."""
    done = acked(inbox)
    seen: dict[str, dict] = {}
    for r in read(inbox):
        if r["incident_id"] not in done:
            seen.setdefault(r["incident_id"], r)
    return list(seen.values())


def delivery_failures(root: Path) -> int:
    try:
        return int(json.loads((root / "heartbeat.json").read_text(encoding="utf-8")).get("delivery_failures", 0))
    except Exception:
        return 0


def heartbeat_age(root: Path, now: float | None = None) -> float | None:
    try:
        t = json.loads((root / "heartbeat.json").read_text(encoding="utf-8"))["t"]
    except Exception:
        return None
    return (now if now is not None else time.time()) - float(t)


def _alert(a, msg: str) -> bool:
    """Page about an unhealthy watcher. True if no notifier is configured or it succeeded."""
    if not a.notify_cmd:
        return True
    try:
        cmd = a.notify_cmd if os.name == "nt" else shlex.split(a.notify_cmd)
        rec = {"incident_id": "deadman", "workdir": str(a.root), "reasons": [msg], "proposed_action": None, "risk": None}
        return subprocess.run(cmd, input=json.dumps(rec), text=True, capture_output=True, timeout=30).returncode == 0
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "ack", "check"])
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--inbox")
    ap.add_argument("--root")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--max-age", type=float, default=1800.0)
    ap.add_argument("--notify-cmd", help="for `check`: command that receives a JSON alert when the watcher is unhealthy")
    a = ap.parse_args()
    if a.cmd == "check":
        age = heartbeat_age(Path(a.root))
        if age is None or age > a.max_age:
            msg = f"WATCHER DEAD OR MISSING: heartbeat age {age}"
            print(msg)
            return 2 if _alert(a, msg) else 4
        bad = delivery_failures(Path(a.root))
        if bad:
            msg = f"WATCHER ALIVE BUT {bad} PAGE(S) REACHED NO CHANNEL: check the notifier / inbox path"
            print(msg)
            return 2 if _alert(a, msg) else 4
        print(f"watcher alive (heartbeat {age:.0f}s ago)")
        return 0
    inbox = Path(a.inbox)
    if a.cmd == "ack":
        ids = [r["incident_id"] for r in pending(inbox)] if a.all else a.ids
        ack(inbox, ids)
        print(f"acknowledged {len(ids)}")
        return 0
    rows = pending(inbox)
    for r in rows:
        print(f"{r['incident_id']}  {r['time']}  {r['workdir']}\n    {'; '.join(r['reasons'])[:200]}")
    print(f"{len(rows)} unacknowledged")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
