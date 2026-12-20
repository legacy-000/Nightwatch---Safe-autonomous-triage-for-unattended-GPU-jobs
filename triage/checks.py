"""Per-job resource checks for a folder whose launcher keeps a RUNNING marker.

Marker contract (the launcher writes it at start and deletes it on exit): any text containing the process id,
for example `pid 4242`, `4242`, or JSON `{"pid": 4242, "started": 1700000000}`. An empty marker still means
"running" but then the checks that need a pid or a start time fall back to the marker's modification time.

Findings (all deterministic, no model, no action beyond a page):
  stale_marker   marker says RUNNING but that process no longer exists (crashed job, marker never cleaned up)
  over_budget    running longer than max_runtime_seconds (job.json value wins over the watcher default)
  idle_gpu       GPU utilisation stayed at or below idle_pct for idle_after seconds while a job is RUNNING

Honest limits: GPU utilisation is read machine-wide from nvidia-smi (max over GPUs), not per job, so with
several jobs on one GPU one busy job hides an idle one. If nvidia-smi is missing or fails, utilisation is
UNKNOWN and nothing is paged: unknown is never treated as idle.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Finding:
    kind: str
    key: str  # same key = same episode, so the caller pages once
    message: str


def marker_info(wd: Path) -> dict | None:
    m = wd / "RUNNING"
    if not m.exists():
        return None
    mtime = m.stat().st_mtime
    info = {"pid": None, "started": None, "mtime": mtime}
    try:
        text = m.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return info
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            if isinstance(obj.get("pid"), int) and not isinstance(obj["pid"], bool):
                info["pid"] = obj["pid"]
            if isinstance(obj.get("started"), (int, float)) and not isinstance(obj["started"], bool):
                info["started"] = float(obj["started"])
            return info
        if isinstance(obj, int) and not isinstance(obj, bool):
            info["pid"] = obj
            return info
    except ValueError:
        pass
    mt = re.search(r"\b(\d{1,9})\b", text)
    if mt:
        info["pid"] = int(mt.group(1))
    return info


def pid_alive(pid: int | None) -> bool | None:
    """True/False, or None when it cannot be told (no pid, or the OS refused the question)."""
    if not pid or pid <= 0:
        return None
    if sys.platform == "win32":
        try:
            import ctypes
            k = ctypes.windll.kernel32
            h = k.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            if not h:
                return False if ctypes.GetLastError() == 87 else None  # 87 = invalid parameter = no such pid
            try:
                code = ctypes.c_ulong()
                if not k.GetExitCodeProcess(h, ctypes.byref(code)):
                    return None
                return code.value == 259  # STILL_ACTIVE
            finally:
                k.CloseHandle(h)
        except Exception:
            return None
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists, owned by someone else
    except Exception:
        return None


def gpu_util() -> float | None:
    """Highest GPU utilisation percent across GPUs, or None if it cannot be read."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=15, stdin=subprocess.DEVNULL)
        if r.returncode != 0:
            return None
        vals = [float(x) for x in r.stdout.split() if re.fullmatch(r"\d+(\.\d+)?", x)]
        return max(vals) if vals else None
    except Exception:
        return None


def _budget(wd: Path, default: float | None) -> float | None:
    try:
        v = json.loads((wd / "job.json").read_text(encoding="utf-8-sig")).get("max_runtime_seconds")
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
            return float(v)
    except Exception:
        pass
    return default if default and default > 0 else None


def folder_findings(wd: Path, t: float, *, max_runtime: float | None = None, idle_pct: float = 5.0,
                    idle_after: float = 1800.0, sampler=gpu_util, alive=pid_alive) -> list[Finding]:
    """All current findings for one folder. Keeps idle-episode state in wd/.triage_idle.json."""
    info = marker_info(wd)
    state_path = wd / ".triage_idle.json"
    if info is None:  # not running: forget any idle episode
        try:
            state_path.unlink()
        except OSError:
            pass
        return []
    out: list[Finding] = []
    pid = info["pid"]
    if alive(pid) is False:
        out.append(Finding("stale_marker", f"{pid}:{info['mtime']:.0f}",
                           f"RUNNING marker is stale: process {pid} no longer exists, so the job died without "
                           "cleaning up (or was killed). Nothing is running; check the log and restart or remove the marker."))
        return out  # a dead job is neither over budget nor idle
    started = info["started"] or info["mtime"]
    budget = _budget(wd, max_runtime)
    if budget and t - started > budget:
        out.append(Finding("over_budget", f"{started:.0f}",
                           f"job has been RUNNING for {(t - started) / 3600:.1f} h, over its budget of "
                           f"{budget / 3600:.1f} h. It may be stuck in a loop that still logs."))
    util = sampler()
    try:
        st = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        st = {}
    if util is None or util > idle_pct:
        st = {}  # unknown or busy: no idle episode in progress
    else:
        st.setdefault("since", t)
        if t - st["since"] >= idle_after:
            out.append(Finding("idle_gpu", f"{st['since']:.0f}",
                               f"GPU utilisation has been <= {idle_pct:.0f}% (now {util:.0f}%) for "
                               f"{(t - st['since']) / 60:.0f} min while this job is RUNNING. The machine-wide GPU is "
                               "idle: the job may be waiting on data, deadlocked, or finished without exiting."))
    try:
        if st:
            state_path.write_text(json.dumps(st), encoding="utf-8")
        elif state_path.exists():
            state_path.unlink()
    except OSError:
        pass
    return out
