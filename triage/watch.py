"""Polling watcher: the thing that calls the agent when nobody is there.

  python -m triage.watch --root DIR [--interval 600] [--execute] [--notify-cmd CMD]

Every `interval` seconds it looks in each sub-folder of ROOT for error signatures in top-level
*.log files. A log whose content changed since it was last handled and shows a signature starts one
`unattended.run`. It then:
  * never handles the same log content twice (no re-paging every tick for a stale error);
  * re-pages an escalation nobody acknowledged, every `remind_after` seconds, up to `max_reminders`;
  * trips a circuit breaker if more than `max_runs_per_hour` investigations start in an hour
    (cost and alert-storm guard) and pages ONCE about it;
  * writes ROOT/heartbeat.json every tick, so `triage.inbox check` can notice if the watcher died;
  * survives any per-folder error (a crash in one folder is an escalation for that folder);
  * stops cleanly when ROOT/STOP exists.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import traceback
import uuid
from collections import deque
from datetime import datetime, timezone
from dataclasses import dataclass, field
from pathlib import Path

from . import checks
from . import cloud as cloud_mod
from . import inbox as inbox_mod
from . import unattended
from .agent import Config
from .records import Incident

SIGNATURES = re.compile(
    r"Traceback|\bError\b|out of memory|\bXid\s+\d+|Segmentation fault|SIGSEGV|No space left|"
    r"fallen off the bus|collective operation timeout|exited with signal|\bFATAL\b", re.IGNORECASE)


@dataclass
class WatchConfig:
    root: Path
    interval: float = 600.0
    max_runs_per_hour: int = 20
    remind_after: float = 4 * 3600.0
    max_reminders: int = 3
    execute: bool = True
    inbox: Path | None = None  # default ROOT/escalations.jsonl
    notify_cmd: str | None = None
    hang_after: float = 1800.0  # a RUNNING job whose log is silent this long is paged as hung
    max_runtime: float | None = None  # default budget for a RUNNING job (job.json max_runtime_seconds overrides)
    idle_pct: float = 5.0
    idle_after: float = 1800.0
    sampler: object = checks.gpu_util  # () -> GPU utilisation % or None (unknown is never "idle")
    alive: object = checks.pid_alive
    cloud: object = None  # cloud.CloudConfig to scan for orphaned/stale VMs (read-only), else off
    cloud_every: float = 3600.0
    cloud_runner: object = cloud_mod.aws_runner
    gap_factor: float = 3.0  # no scan for this many intervals = the monitor itself was down or asleep


@dataclass
class State:
    runs: deque = field(default_factory=deque)  # start times of investigations in the last hour
    tripped: bool = False
    ticks: int = 0
    errors: int = 0
    delivery_failures: int = 0  # pages that reached no configured channel (inbox or notifier)
    last_t: float | None = None
    last_cloud: float | None = None


def detect(wd: Path) -> tuple[str, str] | None:
    """(file name, content+mtime key) of the first top-level log showing a failure signature."""
    for f in sorted(wd.glob("*.log")):
        if f.name == "probe.log":
            continue
        text = f.read_text(encoding="utf-8", errors="replace")[-200_000:]
        if SIGNATURES.search(text):
            # content AND mtime: a restarted job that fails again with a byte-identical log is a new failure,
            # while an untouched stale log (same content, same mtime) is not re-handled
            return f.name, hashlib.sha256(text.encode("utf-8", "replace")).hexdigest() + f":{f.stat().st_mtime_ns}"
    return None


def detect_hang(wd: Path, t: float, hang_after: float) -> dict | None:
    """A job is 'running' only if its launcher left a RUNNING marker file (and removes it on exit).
    Without that contract a finished job and a hung job look identical, so no marker = no hang check.
    Hung = the newest top-level log (or the marker itself, if there is no log) is older than hang_after.
    Deterministic on purpose: there is no action to take on a hang, so no model is involved."""
    marker = wd / "RUNNING"
    if not marker.exists():
        return None
    logs = [f for f in wd.glob("*.log") if f.name != "probe.log"]
    ref = max(logs, key=lambda f: f.stat().st_mtime_ns) if logs else marker
    age = t - ref.stat().st_mtime
    if age < hang_after:
        return None
    tail = ""
    if logs:
        lines = ref.read_text(encoding="utf-8", errors="replace").splitlines()[-3:]
        tail = " / ".join(x[:120] for x in lines)
    gpu = ""
    try:
        from .tools import Toolbox
        gpu = Toolbox(wd).call("gpu_status", {}).output.strip().splitlines()[0][:120]
    except Exception:
        gpu = "gpu_status unavailable"
    return {"key": str(ref.stat().st_mtime_ns), "age": age, "file": ref.name, "tail": tail, "gpu": gpu}


def _hang_path(wd: Path) -> Path:
    return wd / ".triage_hang.json"


def _seen_path(wd: Path) -> Path:
    return wd / ".triage_seen.json"


def _load_seen(wd: Path) -> dict:
    try:
        return json.loads(_seen_path(wd).read_text(encoding="utf-8"))
    except Exception:
        return {}


def _page(cfg: WatchConfig, wd: Path, reason: str, incident_id: str | None = None) -> bool:
    inc = Incident(incident_id=incident_id or uuid.uuid4().hex[:8], trigger={"watcher": True})
    inc.decision, inc.decision_reasons = "escalated", [reason]
    st = unattended.Settings(inbox=cfg.inbox or cfg.root / "escalations.jsonl", notify_cmd=cfg.notify_cmd)
    return unattended._deliver(inc, wd, [], st)


def _load_json(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _remind(cfg, wd: Path, path: Path, s: dict, t: float, inbox_path: Path, out: dict) -> bool:
    """Re-page one unacknowledged escalation (failure or hang), up to max_reminders."""
    if s.get("paged_at") is None or s.get("reminders", 0) >= cfg.max_reminders:
        return False
    if s["incident"] in inbox_mod.acked(inbox_path) or t - s["paged_at"] < cfg.remind_after:
        return False
    out["delivery_failed"] += not _page(
        cfg, wd, f"REMINDER {s['reminders'] + 1}/{cfg.max_reminders}: escalation {s['incident']} is still unacknowledged",
        s["incident"])
    s["reminders"] += 1
    s["paged_at"] = t
    path.write_text(json.dumps(s), encoding="utf-8")
    out["reminders"] += 1
    return True


def _fpath(wd: Path, kind: str) -> Path:
    return wd / f".triage_{kind}.json"


def _finding(cfg, wd, f, state, t, llm_factory, retriever, settings, now, inbox_path, out) -> None:
    """One current finding. Once per episode; reminders until acknowledged.
    stale_marker goes to the agent, which may remove the marker itself if code verifies the process is dead.
    over_budget and idle_gpu have no safe action, so they are a deterministic page and no model is involved."""
    path = _fpath(wd, f.kind)
    s = _load_json(path)
    if s.get("key") == f.key:
        _remind(cfg, wd, path, s, t, inbox_path, out)
        return
    out["findings"] += 1
    if f.kind == "stale_marker":
        if len(state.runs) >= cfg.max_runs_per_hour:
            out["skipped_breaker"] += 1
            return  # not recorded as handled, so it is retried when the breaker resets
        state.runs.append(t)
        out["runs"] += 1
        inc, code = unattended.run({"raw": f"ALERT: {f.message}", "finding": f.kind}, wd, llm_factory,
                                   Config(execute=cfg.execute), retriever, settings, now=now)
        out["escalated"] += inc.decision == "escalated"
        out["delivery_failed"] += code == 4
        iid, paged = inc.incident_id, (t if inc.decision == "escalated" else None)
    else:
        iid = uuid.uuid4().hex[:8]
        out["delivery_failed"] += not _page(cfg, wd, f"{f.kind.upper()}: {f.message}", iid)
        paged = t
    path.write_text(json.dumps({"key": f.key, "incident": iid, "paged_at": paged, "reminders": 0}), encoding="utf-8")


def _cloud_scan(cfg, state, t: float, out: dict) -> None:
    if cfg.cloud is None or (state.last_cloud is not None and t - state.last_cloud < cfg.cloud_every):
        return
    state.last_cloud = t
    found = cloud_mod.scan(cfg.cloud, datetime.fromtimestamp(t, tz=timezone.utc), cfg.cloud_runner)
    for f in cloud_mod.due(found, cfg.root / ".triage_cloud.json", t, cfg.cloud.repeat_after):
        out["cloud"] += 1
        out["delivery_failed"] += not _page(cfg, cfg.root, f"{f.kind.upper()}: {f.message}")


def tick(cfg: WatchConfig, llm_factory, state: State, now=time.time, retriever=None) -> dict:
    """One scan. Never raises."""
    out = {"runs": 0, "escalated": 0, "reminders": 0, "skipped_breaker": 0, "errors": 0, "delivery_failed": 0, "hangs": 0,
           "findings": 0, "cloud": 0, "gaps": 0}
    t = now()
    state.ticks += 1
    prev = state.last_t
    if prev is None:  # after a restart, the last heartbeat says when monitoring last worked
        prev = _load_json(cfg.root / "heartbeat.json").get("t")
    state.last_t = t
    if isinstance(prev, (int, float)) and t - prev > cfg.gap_factor * cfg.interval:
        out["gaps"] += 1
        out["delivery_failed"] += not _page(
            cfg, cfg.root, f"MONITORING GAP: no scan for {(t - prev) / 60:.0f} min (interval {cfg.interval / 60:.0f} min). "
                           "The machine was asleep or off, or the watcher was down. Anything that failed in that "
                           "window was only noticed now.")
    while state.runs and t - state.runs[0] > 3600:
        state.runs.popleft()
    if len(state.runs) < cfg.max_runs_per_hour:
        state.tripped = False
    inbox_path = cfg.inbox or cfg.root / "escalations.jsonl"
    settings = unattended.Settings(inbox=inbox_path, notify_cmd=cfg.notify_cmd)
    try:
        dirs = sorted(p for p in cfg.root.iterdir() if p.is_dir())
    except Exception:
        dirs = []
    for wd in dirs:
        try:
            seen = _load_seen(wd)
            hit = detect(wd)
            if hit and hit[1] != seen.get("hash"):
                if len(state.runs) >= cfg.max_runs_per_hour:
                    out["skipped_breaker"] += 1
                    if not state.tripped:
                        state.tripped = True
                        out["delivery_failed"] += not _page(cfg, wd, f"alert storm: {cfg.max_runs_per_hour} investigations started in the "
                                       "last hour; automatic runs paused until the rate drops. Look at the logs.")
                    continue
                state.runs.append(t)
                out["runs"] += 1
                inc, code = unattended.run(
                    {"raw": f"ISSUE in: {hit[0]}", "issue_log": hit[0]}, wd, llm_factory,
                    Config(execute=cfg.execute), retriever, settings, now=now)
                _seen_path(wd).write_text(json.dumps({
                    "hash": hit[1], "incident": inc.incident_id, "decision": inc.decision,
                    "paged_at": t if inc.decision == "escalated" else None, "reminders": 0}), encoding="utf-8")
                out["escalated"] += inc.decision == "escalated"
                if code == 4:
                    out["delivery_failed"] += 1
            elif _remind(cfg, wd, _seen_path(wd), seen, t, inbox_path, out):
                pass
            found = checks.folder_findings(wd, t, max_runtime=cfg.max_runtime, idle_pct=cfg.idle_pct,
                                           idle_after=cfg.idle_after, sampler=cfg.sampler, alive=cfg.alive)
            kinds = {f.kind for f in found}
            for f in found:
                _finding(cfg, wd, f, state, t, llm_factory, retriever, settings, now, inbox_path, out)
            for kind in ("stale_marker", "over_budget", "idle_gpu"):
                if kind not in kinds:  # episode over: a later one pages again
                    try:
                        _fpath(wd, kind).unlink()
                    except OSError:
                        pass
            hs = _load_json(_hang_path(wd))
            hang = None if "stale_marker" in kinds else detect_hang(wd, t, cfg.hang_after)  # a dead job is not "hung"
            if hang and hang["key"] != hs.get("key"):
                iid = uuid.uuid4().hex[:8]
                out["hangs"] += 1
                out["delivery_failed"] += not _page(
                    cfg, wd, f"job appears HUNG: RUNNING marker present but {hang['file']} silent for "
                             f"{hang['age'] / 60:.0f} min (threshold {cfg.hang_after / 60:.0f}). "
                             f"last lines: {hang['tail'] or 'n/a'} | gpu: {hang['gpu']}", iid)
                _hang_path(wd).write_text(json.dumps(
                    {"key": hang["key"], "incident": iid, "paged_at": t, "reminders": 0}), encoding="utf-8")
            else:
                _remind(cfg, wd, _hang_path(wd), hs, t, inbox_path, out)
        except Exception as e:  # one broken folder must not stop the watcher or hide the others
            out["errors"] += 1
            state.errors += 1
            try:
                out["delivery_failed"] += not _page(cfg, wd, f"watcher error on this folder: {type(e).__name__}: {str(e)[:200]}")
            except Exception:
                pass
    try:
        _cloud_scan(cfg, state, t, out)
    except Exception as e:
        out["errors"] += 1
        out["delivery_failed"] += not _page(cfg, cfg.root, f"cloud scan error: {type(e).__name__}: {str(e)[:200]}")
    state.delivery_failures += out["delivery_failed"]
    try:
        (cfg.root / "heartbeat.json").write_text(json.dumps(
            {"t": t, "ticks": state.ticks, "errors": state.errors,
             "delivery_failures": state.delivery_failures}), encoding="utf-8")
    except Exception:
        pass
    return out


def loop(cfg: WatchConfig, llm_factory, retriever=None, max_ticks: int | None = None, sleep=time.sleep) -> State:
    state = State()
    while not (cfg.root / "STOP").exists():
        try:
            r = tick(cfg, llm_factory, state, retriever=retriever)
            print(time.strftime("%H:%M:%S"), r, flush=True)
        except Exception:
            traceback.print_exc()  # tick() should never raise; if it does, keep watching
        if max_ticks is not None and state.ticks >= max_ticks:
            break
        sleep(cfg.interval)
    return state


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--interval", type=float, default=600.0)
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--max-ticks", type=int)
    ap.add_argument("--max-runs-per-hour", type=int, default=20)
    ap.add_argument("--remind-after", type=float, default=4 * 3600.0)
    ap.add_argument("--inbox")
    ap.add_argument("--notify-cmd")
    ap.add_argument("--hang-after", type=float, default=1800.0,
                    help="seconds of log silence before a job with a RUNNING marker is paged as hung")
    ap.add_argument("--max-runtime", type=float, help="default budget (s) for a RUNNING job; job.json max_runtime_seconds overrides")
    ap.add_argument("--idle-pct", type=float, default=5.0)
    ap.add_argument("--idle-after", type=float, default=1800.0)
    ap.add_argument("--cloud", choices=["aws"], help="also scan for orphaned/stale VMs (read-only describe/metrics calls)")
    ap.add_argument("--regions", default="us-east-1", help="comma-separated")
    ap.add_argument("--rates", help="JSON file {instance_type: USD/hour}; without it costs are reported as unknown")
    ap.add_argument("--cloud-every", type=float, default=3600.0)
    ap.add_argument("--no-keepawake", action="store_true", help="do not ask Windows to stay awake while watching")
    a = ap.parse_args()
    from . import keepawake
    from .llm import NIMClient
    cc = cloud_mod.CloudConfig(regions=[r for r in a.regions.split(",") if r], rates=cloud_mod.load_rates(a.rates)) if a.cloud else None
    cfg = WatchConfig(Path(a.root), a.interval, a.max_runs_per_hour, a.remind_after, execute=a.execute, hang_after=a.hang_after,
                      inbox=Path(a.inbox) if a.inbox else None, notify_cmd=a.notify_cmd, max_runtime=a.max_runtime,
                      idle_pct=a.idle_pct, idle_after=a.idle_after, cloud=cc, cloud_every=a.cloud_every)
    held = False if a.no_keepawake else keepawake.keep_awake()
    try:
        loop(cfg, lambda: NIMClient(timeout=90), max_ticks=a.max_ticks)
    finally:
        if held:
            keepawake.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
