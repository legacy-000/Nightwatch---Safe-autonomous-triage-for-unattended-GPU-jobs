"""Fail-closed wrapper for running the agent with nobody watching.

Guarantees this module is responsible for (each has a test in tests/test_unattended.py):
  * it never raises: any error, timeout or crash becomes an ESCALATED incident;
  * every escalation is delivered (append-only inbox file, optional notify command);
    if delivery itself fails the exit code says so (4), it is never silent;
  * the kill switch is honoured before the model is even called;
  * one run per workdir at a time (lock file, stale locks expire);
  * a repeated alert shortly after an auto-fix escalates instead of fixing again
    (the first fix evidently did not resolve it);
  * every run leaves its own incident files (nothing is overwritten).

Exit codes: 0 = no human needed (auto_fixed or dry-run would_execute),
            3 = human needed (escalated, delivered), 4 = human needed AND delivery failed.
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
import traceback
import uuid
from dataclasses import dataclass
from pathlib import Path

from . import audit as audit_mod
from .agent import Config, investigate
from .records import Incident

LOCK_TTL = 900.0  # a lock older than this belongs to a dead run
COOLDOWN = 1800.0  # after an auto-fix, a repeat alert within this window escalates


@dataclass
class Settings:
    inbox: Path | None = None  # default: <workdir>/escalations.jsonl
    notify_cmd: str | None = None  # e.g. 'python send_mail.py'; gets the summary JSON on stdin
    audit: Path | None = None  # default: <workdir>/audit.jsonl (hash-chained, see audit.py)
    cooldown: float = COOLDOWN
    lock_ttl: float = LOCK_TTL


def _esc(trigger: dict, reason: str, note: str = "") -> Incident:
    inc = Incident(incident_id=uuid.uuid4().hex[:8], trigger=trigger)
    inc.decision = "escalated"
    inc.decision_reasons.append(reason)
    if note:
        inc.agent_notes.append(note[:2000])
    return inc


def _acquire(wd: Path, ttl: float, now: float) -> bool:
    lock = wd / ".triage.lock"
    for _ in range(6):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except PermissionError:
            time.sleep(0.01)  # Windows: the lock is being deleted by its holder right now; try again
            continue
        except FileExistsError:
            try:
                held = json.loads(lock.read_text(encoding="utf-8"))["t"]
            except Exception:
                held = 0.0  # unreadable lock: treat as stale
            if now - held < ttl:
                return False
            try:
                lock.unlink()
            except OSError:
                pass  # someone else removed or is removing it; the next attempt decides
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"pid": os.getpid(), "t": now}, f)
        return True
    return False


def _release(wd: Path) -> None:
    try:
        (wd / ".triage.lock").unlink()
    except OSError:
        pass


def _state_path(wd: Path) -> Path:
    return wd / ".triage_state.json"


def _last_autofix(wd: Path) -> float | None:
    try:
        return float(json.loads(_state_path(wd).read_text(encoding="utf-8"))["last_auto_fix"])
    except Exception:
        return None


def _summary(inc: Incident, wd: Path, files: list[str], audit_head: str | None = None) -> dict:
    risk = inc.risk
    return {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "incident_id": inc.incident_id,
        "workdir": str(wd),
        "decision": inc.decision,
        "reasons": inc.decision_reasons,
        "diagnosis": inc.diagnosis,
        "proposed_action": inc.proposed_action,
        "approval": inc.approval,
        "risk": None if risk is None else round(risk.score, 2),
        "notes": inc.agent_notes[-3:],
        "files": files,
        "audit_head": audit_head,
    }


def _deliver(inc: Incident, wd: Path, files: list[str], st: Settings, audit_head: str | None = None) -> bool:
    """Append to the inbox, then run the notify command. True only if every configured
    channel succeeded."""
    rec = _summary(inc, wd, files, audit_head)
    ok = True
    try:
        inbox = st.inbox or (wd / "escalations.jsonl")
        inbox.parent.mkdir(parents=True, exist_ok=True)
        with open(inbox, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())
    except Exception:
        ok = False
    if st.notify_cmd:
        try:
            cmd = st.notify_cmd if os.name == "nt" else shlex.split(st.notify_cmd)  # Windows parses the string itself
            r = subprocess.run(cmd, input=json.dumps(rec),
                               text=True, capture_output=True, timeout=30)
            ok = ok and r.returncode == 0
        except Exception:
            ok = False
    return ok


def _write_incident(inc: Incident, wd: Path) -> list[str]:
    files = []
    try:
        d = wd / "incidents"
        d.mkdir(exist_ok=True)
        for name, text in ((f"{inc.incident_id}.json", inc.to_json()), (f"{inc.incident_id}.md", inc.to_markdown())):
            (d / name).write_text(text, encoding="utf-8")
            files.append(str(d / name))
    except Exception:
        pass
    return files


def run(trigger: dict, workdir, llm_factory, cfg: Config | None = None, retriever=None,
        settings: Settings | None = None, now=time.time) -> tuple[Incident, int]:
    cfg, st, wd = cfg or Config(), settings or Settings(), Path(workdir)
    locked = False
    try:
        if not wd.is_dir():
            inc = _esc(trigger, f"workdir {str(wd)!r} does not exist or is not a directory")
        elif (wd / "KILL").exists():
            inc = _esc(trigger, "kill switch present: autonomy disabled")
        elif cfg.execute and (last := _last_autofix(wd)) is not None and now() - last < st.cooldown:
            inc = _esc(trigger, f"repeat alert {now() - last:.0f}s after an automatic fix: "
                                "that fix did not resolve it, a human should look")
        elif not _acquire(wd, st.lock_ttl, now()):
            inc = _esc(trigger, "another triage run holds this workdir; not running a second one")
        else:
            locked = True
            try:
                inc = investigate(trigger, wd, llm_factory(), cfg, retriever)
            except Exception as e:  # model outage, bad key, tool bug, anything
                inc = _esc(trigger, f"internal error, failing closed: {type(e).__name__}: {str(e)[:200]}",
                           traceback.format_exc())
            if inc.decision == "auto_fixed":
                try:
                    _state_path(wd).write_text(json.dumps({"last_auto_fix": now(), "incident": inc.incident_id}),
                                               encoding="utf-8")
                except OSError:
                    pass  # cooldown is best effort; the fix is already done and recorded below
    except Exception as e:  # the wrapper itself must not be the thing that fails
        inc = _esc(trigger, f"runner error, failing closed: {type(e).__name__}: {str(e)[:200]}",
                   traceback.format_exc())
    finally:
        if locked:
            _release(wd)
    files = _write_incident(inc, wd) if wd.is_dir() else []
    head, audit_ok = None, True
    try:  # the record of what was decided, chained so later edits are detectable
        head = audit_mod.append(st.audit or (wd / "audit.jsonl"), inc.incident_id, inc.decision,
                                Path(files[0]) if files else None)
    except Exception:
        audit_ok = False
    if inc.decision == "escalated":
        return inc, (3 if _deliver(inc, wd, files, st, head) and audit_ok else 4)
    return inc, (0 if audit_ok else 4)  # an action nobody can later prove was recorded needs a human too
