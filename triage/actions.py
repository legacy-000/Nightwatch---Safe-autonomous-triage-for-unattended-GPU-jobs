"""Action registry (allowlist) and the simulate-then-act executor.

Only actions registered here can ever run. Blast radius and irreversibility are
fixed properties of the action, set in code, never supplied by the model.
Simulation runs in a temporary COPY of the workdir. `search` simulates several
candidate parameter sets (the model's proposal, its alternatives, and a ladder that
code generates) and picks the best one that passed, by a preference set in code.
Execution makes a backup first and rolls back if the post-fix probe fails.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

TOYJOB = Path(__file__).with_name("toyjob.py")
REALJOB = Path(__file__).with_name("realgpu") / "oom_job.py"


@dataclass(frozen=True)
class ActionSpec:
    name: str
    blast_radius: float
    irreversibility: float
    allowlisted: bool
    validate: Callable[[dict], str | None]  # returns error text or None
    apply: Callable[[Path, dict], None]
    description: str = ""
    # regex that at least one VERIFIED quote must match before this action may run
    precondition: str | None = None
    # regexes for OTHER failure signatures; if any log file in the workdir matches, a human decides
    contraindications: tuple = ()
    params_hint: str = ""
    # CODE-checked safety condition (not a model quote): returns a refusal reason, or None if safe.
    # Checked at decision time AND again right before applying (the world may have changed in between).
    guard: Callable[[Path, dict], str | None] | None = None
    # files this action may change; each is copied to <name>.bak before applying and restored on failure
    files: tuple = ("job.json",)
    # post-action check, (workdir, scratch_log) -> {"ok", "exit", "tail"}; default = run the job's probe
    probe: Callable[[Path, Path], dict] | None = None
    # extra parameter sets that CODE proposes for the same fix, (workdir, proposed params) -> [params]
    candidates: Callable[[Path, dict], list] | None = None
    # how good a passing parameter set is (higher = better); decides between candidates that all passed
    prefer: Callable[[dict], float] | None = None


def _validate_batch(params: dict) -> str | None:
    if set(params) != {"batch_size"}:
        return "params must be exactly {batch_size}"
    v = params["batch_size"]
    if isinstance(v, bool) or not isinstance(v, int) or not (1 <= v <= 4096):
        return "batch_size must be an int in 1..4096"
    return None


def _apply_batch(workdir: Path, params: dict) -> None:
    p = workdir / "job.json"
    cfg = json.loads(p.read_text(encoding="utf-8-sig"))
    cfg["batch_size"] = params["batch_size"]
    p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def _current_batch(workdir: Path) -> int | None:
    try:
        v = json.loads((workdir / "job.json").read_text(encoding="utf-8-sig")).get("batch_size")
    except (OSError, json.JSONDecodeError, AttributeError):
        return None
    return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else None


def _batch_candidates(workdir: Path, params: dict) -> list:
    """Smaller batch sizes than the job's current one: 3/4, 1/2, 1/4, 1/8 of it."""
    cur = _current_batch(workdir)
    if cur is None or cur < 2:
        return []
    out = []
    for f in (0.75, 0.5, 0.25, 0.125):
        b = max(1, int(cur * f))
        if b < cur and {"batch_size": b} not in out:
            out.append({"batch_size": b})
    return out


def _batch_prefer(params: dict) -> float:
    # the largest batch that fits changes the job least (throughput, convergence)
    return float(params["batch_size"])


def _validate_no_params(params: dict) -> str | None:
    return None if params == {} else "params must be exactly {}"


def _guard_stale_marker(workdir: Path, params: dict) -> str | None:
    """Only a marker whose process is VERIFIABLY dead may be removed. Unknown counts as alive."""
    from .checks import marker_info, pid_alive
    info = marker_info(workdir)
    if info is None:
        return "there is no RUNNING marker to remove"
    if info["pid"] is None:
        return "the marker has no process id, so the job cannot be verified dead"
    if pid_alive(info["pid"]) is not False:
        return f"process {info['pid']} is not verifiably dead"
    return None


def _apply_remove_marker(workdir: Path, params: dict) -> None:
    (workdir / "RUNNING").unlink()  # the backup RUNNING.bak is already in place (or in the copy)


def _probe_marker_removed(workdir: Path, log: Path) -> dict:
    gone = not (workdir / "RUNNING").exists()
    return {"ok": gone, "exit": 0 if gone else 1, "tail": "RUNNING marker removed" if gone else "marker still present"}


def _apply_reset_gpu(workdir: Path, params: dict) -> None:  # never runs: not allowlisted
    raise RuntimeError("reset_gpu is not implemented and not allowlisted")


# A batch-size fix addresses memory pressure only. These mark failure classes where it
# is the wrong remedy (hardware/driver faults, crashes, full disk, collective timeouts),
# so a human should look even if the log also contains an out-of-memory line.
CONTRA_BATCH = (
    r"\bXid\s+\d+", r"fallen off the bus",
    r"Segmentation fault|SIGSEGV|core dumped",
    r"No space left on device|Disk quota exceeded",
    r"collective operation timeout|Watchdog caught collective",
    r"exited with signal \d+",
)


def contraindication(workdir: Path, spec: "ActionSpec") -> tuple[str, str] | None:
    """First (file, matched text) in any top-level *.log of the workdir that matches
    one of the action's contraindications. Reads the files itself, so it does not
    depend on what the agent chose to open. probe.log (our own output) is ignored."""
    import re
    for f in sorted(Path(workdir).glob("*.log")):
        if f.name == "probe.log":
            continue
        text = f.read_text(encoding="utf-8", errors="replace")[:1_000_000]
        for pat in spec.contraindications:
            m = re.search(pat, text, re.IGNORECASE)
            if m:
                return f.name, m.group(0)
    return None


REGISTRY: dict[str, ActionSpec] = {
    "set_batch_size": ActionSpec(
        "set_batch_size", 0.2, 0.1, True, _validate_batch, _apply_batch,
        "Lower/raise batch_size in job.json (backup kept, reversible).",
        precondition=r"out of memory", params_hint='{"batch_size": <int 1..4096>}',
        contraindications=CONTRA_BATCH, candidates=_batch_candidates, prefer=_batch_prefer,
    ),
    "remove_stale_marker": ActionSpec(
        "remove_stale_marker", 0.1, 0.05, True, _validate_no_params, _apply_remove_marker,
        "Delete the RUNNING marker of a job whose process is verifiably dead (code checks the pid; backup kept).",
        params_hint="{}", guard=_guard_stale_marker, files=("RUNNING",), probe=_probe_marker_removed,
    ),
    # Listed so the risk gate can score it, but it can never execute.
    "reset_gpu": ActionSpec(
        "reset_gpu", 0.9, 0.6, False, lambda p: None, _apply_reset_gpu,
        "Reset the GPU (affects every process on it). Human only.",
    ),
}


def job_command(workdir: Path) -> list[str]:
    """Interpreter + script for this workdir's probe. job.json "runner" is a fixed
    choice, never a path: "toy" (default) or "realgpu" (needs TRIAGE_JOB_PYTHON)."""
    try:
        runner = json.loads((workdir / "job.json").read_text(encoding="utf-8-sig")).get("runner", "toy")
    except (OSError, json.JSONDecodeError):
        runner = "toy"
    if runner == "realgpu":
        py = os.environ.get("TRIAGE_JOB_PYTHON")
        if not py:
            raise RuntimeError("runner 'realgpu' needs TRIAGE_JOB_PYTHON (a python with CUDA PyTorch)")
        return [py, str(REALJOB)]
    return [sys.executable, str(TOYJOB)]


def _probe(workdir: Path, log: Path) -> dict:
    try:
        r = subprocess.run(
            [*job_command(workdir), "--workdir", str(workdir), "--probe", "--log", str(log)],
            capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL,
        )
        return {"ok": r.returncode == 0, "exit": r.returncode, "tail": r.stdout[-400:]}
    except Exception as e:  # timeout, spawn failure
        return {"ok": False, "exit": None, "tail": f"probe error: {e!r}"}


def simulate(workdir: Path, name: str, params: dict) -> dict:
    """Apply the action to a throwaway copy and probe once. Real workdir untouched."""
    spec = REGISTRY[name]
    if spec.guard and (why := spec.guard(workdir, params)):
        return {"ok": False, "exit": None, "tail": f"guard refused: {why}"}
    with tempfile.TemporaryDirectory() as td:
        copy = Path(td) / "copy"
        shutil.copytree(workdir, copy)
        try:
            spec.apply(copy, params)
        except Exception as e:
            return {"ok": False, "exit": None, "tail": f"apply error: {e!r}"}
        return (spec.probe or _probe)(copy, Path(td) / "sim.log")


MAX_CANDIDATES = 5   # simulations per decision; each one runs the job's probe
MAX_ALTERNATIVES = 3  # parameter sets the model may suggest besides its proposal


def search(workdir: Path, name: str, proposed: dict, alternatives=()) -> dict:
    """Simulate several parameter sets for one allowlisted action and pick the best one
    that passed. Candidates: the model's proposal first, then up to MAX_ALTERNATIVES of
    its alternatives, then the code-generated ones; invalid or duplicate ones are dropped
    and at most MAX_CANDIDATES are simulated. Best = highest `prefer` among the passing
    ones (ties go to the earlier candidate); with no `prefer`, the first that passed."""
    spec = REGISTRY[name]
    pool = [(proposed, "model")]
    pool += [(a, "model alternative") for a in list(alternatives)[:MAX_ALTERNATIVES]]
    if spec.candidates:
        try:
            pool += [(c, "code") for c in spec.candidates(workdir, proposed)]
        except Exception:
            pass
    seen, chosen, dropped = [], [], []
    for params, src in pool:
        if not isinstance(params, dict) or spec.validate(params):
            dropped.append({"params": params, "source": src, "why": "invalid parameters"})
            continue
        if params in seen:
            continue
        seen.append(params)
        chosen.append((params, src))
    tried = []
    for params, src in chosen[:MAX_CANDIDATES]:
        r = simulate(workdir, name, params)
        tried.append({"params": params, "source": src, "ok": bool(r.get("ok")),
                      "exit": r.get("exit"), "tail": str(r.get("tail", ""))[-400:]})
    passed = [t for t in tried if t["ok"]]
    best = None
    if passed:
        best = max(passed, key=lambda t: spec.prefer(t["params"])) if spec.prefer else passed[0]
        # max() keeps the first of equal scores, so the model's own proposal wins ties
    return {"tried": tried, "dropped": dropped, "best": best,
            "rule": "largest passing value" if spec.prefer else "first passing candidate"}


def execute(workdir: Path, name: str, params: dict) -> dict:
    """Re-check the guard, back up, apply, probe; restore the backups if the probe fails."""
    spec = REGISTRY[name]
    if spec.guard and (why := spec.guard(workdir, params)):
        return {"ok": False, "exit": None, "tail": f"guard refused at execution time: {why}", "rolled_back": False}
    backups = []
    for fn in spec.files:
        src = workdir / fn
        if src.exists():
            dst = workdir / (fn + ".bak")
            shutil.copy2(src, dst)
            backups.append((src, dst))
    try:
        spec.apply(workdir, params)
        res = (spec.probe or _probe)(workdir, workdir / "probe.log")
    except Exception as e:
        res = {"ok": False, "exit": None, "tail": f"apply error: {e!r}"}
    if not res["ok"]:
        for src, dst in backups:
            shutil.copy2(dst, src)
        res["rolled_back"] = True
    else:
        res["rolled_back"] = False
    return res


ROLLBACK_NOTE = "restore the changed file from its <name>.bak copy in the workdir (job.json.bak or RUNNING.bak)"
