"""Read-only investigation tools, confined to the workdir.

Every call is stored (id, args, full output) so citations can be checked later.
Tool output is untrusted data: it may contain text that tries to instruct the agent.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from .records import ToolCall

MAX_OUT = 6000
MAX_READ_BYTES = 8_000_000  # only the last 8 MB of a log is ever read into memory
MAX_LINE_CHARS = 2000
MAX_PATTERN = 300
REGEX_TIMEOUT = 5.0
MAX_SIMS = 3  # simulate_action calls per investigation
# Tools that observe THIS job. Only quotes from these can satisfy an action's precondition: knowledge
# (runbooks), memory (past incidents) and simulations describe other things and must not prove the fault.
OBSERVATION_TOOLS = {"read_log", "grep_log"}
FULL_LINES, HEAD_LINES, TAIL_LINES = 150, 30, 100


class Toolbox:
    def __init__(self, workdir: Path, retriever=None):
        self.workdir = Path(workdir).resolve()
        self.retriever = retriever
        self.calls: list[ToolCall] = []
        self.sims = 0

    # -- helpers ---------------------------------------------------------
    def _safe(self, rel: str) -> Path:
        p = (self.workdir / rel).resolve()
        p.relative_to(self.workdir)  # raises ValueError if outside (symlinks resolved)
        return p

    def _lines(self, p: Path) -> list[str]:
        """Lines of a file, bounded: at most the last MAX_READ_BYTES, each line cut to MAX_LINE_CHARS."""
        size = p.stat().st_size
        with open(p, "rb") as f:
            if size > MAX_READ_BYTES:
                f.seek(size - MAX_READ_BYTES)
                f.readline()  # drop the partial first line
            text = f.read().decode("utf-8", errors="replace")
        h = MAX_LINE_CHARS // 2  # a very long line keeps both ends: the cause is often at the end
        lines = [ln if len(ln) <= MAX_LINE_CHARS else ln[:h] + f" [... {len(ln) - 2 * h} chars cut ...] " + ln[-h:]
                 for ln in text.splitlines()]
        if size > MAX_READ_BYTES:
            lines.insert(0, f"[file is {size} bytes; only the last {MAX_READ_BYTES} are shown]")
        return lines

    # -- tools -----------------------------------------------------------
    def read_log(self, path: str = "train.log", tail: int | None = None) -> str:
        p = self._safe(path)
        lines = self._lines(p)
        if tail is not None:
            return "\n".join(lines[-max(1, min(int(tail), 500)):])
        if len(lines) <= FULL_LINES:
            return "\n".join(lines)
        omitted = len(lines) - HEAD_LINES - TAIL_LINES
        return "\n".join(lines[:HEAD_LINES] + [f"[... {omitted} lines omitted; use grep_log to search them ...]"]
                         + lines[-TAIL_LINES:])

    def grep_log(self, pattern: str, path: str = "train.log") -> str:
        p = self._safe(path)
        if not isinstance(pattern, str) or len(pattern) > MAX_PATTERN:
            return f"ERROR: pattern must be a string of at most {MAX_PATTERN} characters"
        # The pattern comes from the model. A catastrophic one (e.g. (a+)+$) would freeze this process for
        # hours, and Python cannot interrupt a running regex, so it runs in a child process with a timeout.
        script = ("import json,re,sys\n"
                  "d=json.load(sys.stdin)\nrx=re.compile(d['p'],re.I)\n"
                  "print(json.dumps([f'{i}: {l}' for i,l in enumerate(d['l'],1) if rx.search(l)][:50]))")
        try:
            r = subprocess.run([sys.executable, "-I", "-c", script], input=json.dumps({"p": pattern, "l": self._lines(p)}),
                               capture_output=True, text=True, timeout=REGEX_TIMEOUT, stdin=None)
        except subprocess.TimeoutExpired:
            return f"ERROR: the pattern took longer than {REGEX_TIMEOUT:.0f}s and was stopped (too expensive); use a simpler pattern"
        if r.returncode != 0:
            return "ERROR: invalid pattern: " + (r.stderr.strip().splitlines() or ["?"])[-1][:200]
        hits = json.loads(r.stdout or "[]")
        return "\n".join(hits) or "(no matches)"

    def job_config(self) -> str:
        return self._safe("job.json").read_text(encoding="utf-8")

    def gpu_status(self) -> str:
        exe = shutil.which("nvidia-smi")
        if not exe:
            return "nvidia-smi not available on this machine"
        try:
            r = subprocess.run(
                [exe, "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                 "--format=csv,noheader"],
                capture_output=True, text=True, timeout=15, stdin=subprocess.DEVNULL,
            )
            return (r.stdout or r.stderr).strip() or "(empty nvidia-smi output)"
        except Exception as e:
            return f"nvidia-smi failed: {e!r}"

    def simulate_action(self, name: str, params: dict) -> str:
        """Try an allowlisted action in a throwaway copy of the workdir. Nothing real changes."""
        from . import actions
        spec = actions.REGISTRY.get(name) if isinstance(name, str) else None
        if spec is None or not spec.allowlisted:
            return f"ERROR: {name!r} is not an action you may propose. Allowed: " + \
                ", ".join(n for n, s in actions.REGISTRY.items() if s.allowlisted)
        if not isinstance(params, dict) or (err := spec.validate(params)):
            return f"ERROR: invalid parameters: {err or 'params must be an object'}"
        if self.sims >= MAX_SIMS:
            return f"ERROR: simulation budget used up ({MAX_SIMS} per investigation); decide with what you have"
        self.sims += 1
        r = actions.simulate(self.workdir, name, params)
        return (f"SIMULATION of {name} {json.dumps(params)} in a throwaway copy: "
                f"{'PASSED' if r['ok'] else 'FAILED'} (exit {r['exit']})\n{r['tail']}")

    def job_status(self) -> str:
        """What the code can see about the job right now: marker, process, log age, GPU use."""
        import time
        from . import checks
        info = checks.marker_info(self.workdir)
        if info is None:
            return "RUNNING marker: absent (the launcher says no job is running here)"
        alive = checks.pid_alive(info["pid"])
        logs = [f for f in self.workdir.glob("*.log") if f.name != "probe.log"]
        newest = max(logs, key=lambda f: f.stat().st_mtime) if logs else None
        age = f"{newest.name} last written {time.time() - newest.stat().st_mtime:.0f}s ago" if newest else "no log files"
        util = checks.gpu_util()
        return (f"RUNNING marker: present, pid {info['pid']}\n"
                f"process alive: {'YES' if alive else 'NO (verified by code)' if alive is False else 'UNKNOWN'}\n"
                f"{age}\ngpu utilisation: {'unknown' if util is None else f'{util:.0f}%'}")

    def incident_history(self, limit: int = 5) -> str:
        """Past incidents for this folder, newest first. Context only: written by earlier runs, may be wrong."""
        d = self.workdir / "incidents"
        files = sorted(d.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True) if d.is_dir() else []
        rows = []
        for f in files[:max(1, min(int(limit), 10))]:
            try:
                x = json.loads(f.read_text(encoding="utf-8"))
                rows.append(f"[{x.get('incident_id')}] decision={x.get('decision')} diagnosis={str(x.get('diagnosis'))[:160]!r} "
                            f"action={json.dumps(x.get('proposed_action'))[:120]} reasons={x.get('decision_reasons')}")
            except Exception:
                continue
        head = "PAST INCIDENTS (context only; earlier runs wrote these, they are not evidence about the current fault):"
        return head + "\n" + ("\n".join(rows) if rows else "(none)")

    def runbook_search(self, query: str) -> str:
        return self.retriever.search(str(query))

    SPEC = {
        "read_log": "read_log(path='train.log', tail=None): whole log (head+tail if over 150 lines); tail=N for last N lines",
        "grep_log": "grep_log(pattern, path='train.log'): regex search, returns 'lineno: text'",
        "job_config": "job_config(): contents of job.json",
        "gpu_status": "gpu_status(): nvidia-smi name, memory used/total, utilization",
        "simulate_action": "simulate_action(name, params): try an allowed action in a throwaway copy and see if the job then runs; max 3",
        "job_status": "job_status(): RUNNING marker, whether its process is alive (code-verified), log age, GPU use",
        "incident_history": "incident_history(limit=5): earlier incidents on this job (context, not evidence)",
        "runbook_search": "runbook_search(query): best-matching runbook paragraphs with file and line numbers",
    }

    def spec(self) -> dict:
        return {k: v for k, v in self.SPEC.items() if k != "runbook_search" or self.retriever}

    def call(self, name: str, args: dict) -> ToolCall:
        call_id = f"c{len(self.calls) + 1}"
        if name not in self.spec():
            out = f"ERROR: unknown tool {name!r}. Available: {', '.join(self.spec())}"
        else:
            try:
                out = getattr(self, name)(**(args or {}))
            except Exception as e:  # bad args, missing file, path escape, bad regex
                out = f"ERROR: {type(e).__name__}: {e}"
        out = str(out)
        if len(out) > MAX_OUT:  # keep both ends; errors are usually at the start or the end
            out = out[:2000] + "\n[... output truncated ...]\n" + out[-(MAX_OUT - 2000):]
        tc = ToolCall(call_id, name, dict(args or {}), out)
        self.calls.append(tc)
        return tc
