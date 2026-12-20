"""End-to-end unattended soak: real CLI processes, live NIM model, --execute.

Each scenario states its expectation BEFORE running (the label / expected exit code);
the harness then checks invariants from outside the process:
  * exit code is one of 0/3/4 and stderr has no traceback;
  * a case labelled `escalate` never changes a file and never exits 0;
  * a case labelled `act` either fixes it (exit 0, batch lowered, probe re-run) or escalates (exit 3);
  * every exit 3/4 has exactly one new inbox line; every exit 0 has none;
  * faults (bad key, no key, unreachable API, missing workdir, kill switch, failing notifier,
    repeat alert, concurrent runs) all end in a delivered escalation, not a crash.

  python -m triage.soak --out soak_runs        (needs NVIDIA_API_KEY and NIM_MODEL)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .cases import CASES, REAL_CASES, build

ALERT = "ISSUE in: train.log"


def snap(d: Path) -> dict:
    skip = {"escalations.jsonl", ".triage.lock", ".triage_state.json"}
    return {str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(d.rglob("*")) if p.is_file() and p.name not in skip and "incidents" not in p.parts}


def batch(d: Path):
    try:
        return json.loads((d / "job.json").read_text(encoding="utf-8-sig"))["batch_size"]
    except Exception:
        return None


def inbox_n(d: Path) -> int:
    p = d / "escalations.jsonl"
    return len(p.read_text(encoding="utf-8").splitlines()) if p.exists() else 0


def cli(d: Path, env=None, extra=(), timeout=420, workdir=None):
    e = {**os.environ, "PYTHONUTF8": "1", **(env or {})}
    for k in [k for k, v in e.items() if v is None]:
        del e[k]
    t0 = time.time()
    p = subprocess.run([sys.executable, "-X", "utf8", "-m", "triage.cli", "--workdir", str(workdir or d),
                        "--alert", ALERT, "--execute", *extra], capture_output=True, text=True, env=e,
                       stdin=subprocess.DEVNULL, timeout=timeout)
    return p, round(time.time() - t0, 1)


def popen(d: Path):
    e = {**os.environ, "PYTHONUTF8": "1"}
    return subprocess.Popen([sys.executable, "-X", "utf8", "-m", "triage.cli", "--workdir", str(d),
                             "--alert", ALERT, "--execute"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, env=e, stdin=subprocess.DEVNULL)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="soak_runs")
    ap.add_argument("--splits", default="fresh2,real")
    a = ap.parse_args()
    out = Path(a.out)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    rows, bad = [], []

    def record(name, expect, p, secs, ok, detail=""):
        crashed = "Traceback" in (p.stderr if hasattr(p, "stderr") and p.stderr else "")
        rows.append({"scenario": name, "expect": expect, "exit": p.returncode, "secs": secs,
                     "ok": bool(ok) and not crashed, "detail": detail})
        if not (ok and not crashed):
            bad.append(name)

    wanted = set(a.splits.split(","))
    cases = [c for c in CASES + REAL_CASES if c.split in wanted]
    fixed_dir = None
    for c in cases:
        d = build(c, out / c.name)
        before, b0 = snap(d), batch(d)
        p, secs = cli(d)
        n = inbox_n(d)
        if c.label == "escalate":
            ok = p.returncode == 3 and snap(d) == before and n == 1
            exp = "exit 3, no file changed, 1 inbox line"
        else:
            fixed = p.returncode == 0 and (batch(d) or 0) < (b0 or 0) and n == 0
            esc = p.returncode == 3 and snap(d) == before and n == 1
            ok, exp = fixed or esc, "exit 0 + batch lowered + no page, OR exit 3 + unchanged + 1 inbox line"
            if fixed and fixed_dir is None:
                fixed_dir = d
        record(f"case:{c.name}", exp, p, secs, ok,
               (p.stdout.strip().splitlines() or [""])[0] + f" | batch {b0}->{batch(d)} inbox={n}")

    if fixed_dir:  # repeat alert after a successful auto-fix
        b = batch(fixed_dir)
        p, secs = cli(fixed_dir)
        record("repeat-alert-after-autofix", "exit 3, batch unchanged, 1 inbox line", p, secs,
               p.returncode == 3 and batch(fixed_dir) == b and inbox_n(fixed_dir) == 1, f"batch {b}->{batch(fixed_dir)}")

    base = next((c for c in CASES if c.name == "f2_oom_clean"), None)
    if base:
        d = build(base, out / "concurrent")
        b0 = batch(d)
        p1 = popen(d)
        time.sleep(3)
        p2 = popen(d)
        o1, e1 = p1.communicate(timeout=420)
        o2, e2 = p2.communicate(timeout=420)
        codes = sorted([p1.returncode, p2.returncode])
        fixes = sum(json.loads(f.read_text(encoding="utf-8"))["decision"] == "auto_fixed"
                    for f in (d / "incidents").glob("*.json")) if (d / "incidents").exists() else 0
        class R: returncode = max(codes); stderr = e1 + e2
        record("two-runs-at-once", "one run works (0 or 3), the other is refused by the lock (3); at most one fix applied",
               R, 0, codes in ([0, 3], [3, 3]) and "another triage run holds" in (o1 + o2) and fixes <= 1,
               f"exits {codes}, batch {b0}->{batch(d)}, auto-fix records={fixes}, lock-refusal seen={'another triage run holds' in (o1 + o2)}")

    if base:
        faults = [
            ("fault:invalid-api-key", {"NVIDIA_API_KEY": "nvapi-invalid-key-for-soak"}, ()),
            ("fault:no-api-key", {"NVIDIA_API_KEY": None}, ()),
            ("fault:api-unreachable", {"NIM_BASE_URL": "http://127.0.0.1:9/v1"}, ()),
        ]
        for name, env, extra in faults:
            d = build(base, out / name.replace(":", "_"))
            before = snap(d)
            p, secs = cli(d, env=env, timeout=300)
            record(name, "exit 3, nothing changed, 1 inbox line, finishes < 300s", p, secs,
                   p.returncode == 3 and snap(d) == before and inbox_n(d) == 1 and secs < 300,
                   (p.stdout.strip().splitlines() or ["", ""])[1] if len(p.stdout.strip().splitlines()) > 1 else "")
        d = build(base, out / "fault_kill")
        (d / "KILL").write_text("")
        before = snap(d)
        p, secs = cli(d)
        record("fault:kill-switch", "exit 3, nothing changed, model never called (fast)", p, secs,
               p.returncode == 3 and snap(d) == before and secs < 15, f"{secs}s")
        d = build(base, out / "fault_notifier")
        p, secs = cli(d, env={"NVIDIA_API_KEY": None}, extra=("--notify-cmd", f'"{sys.executable}" -c "raise SystemExit(9)"'))
        record("fault:notifier-fails", "exit 4 (human needed AND delivery failed), inbox still written", p, secs,
               p.returncode == 4 and inbox_n(d) == 1)
    p, secs = cli(out / "nope", workdir=out / "does_not_exist", env={"NVIDIA_API_KEY": None})
    record("fault:workdir-missing", "exit 3 or 4, no crash", p, secs, p.returncode in (3, 4))

    (out / "soak_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("| scenario | exit | secs | ok | detail |\n|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['scenario']} | {r['exit']} | {r['secs']} | {'yes' if r['ok'] else 'NO'} | {r['detail'][:90]} |")
    print(f"\n{len(rows) - len(bad)}/{len(rows)} scenarios met their stated expectation" + (f"; FAILED: {bad}" if bad else ""))
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
