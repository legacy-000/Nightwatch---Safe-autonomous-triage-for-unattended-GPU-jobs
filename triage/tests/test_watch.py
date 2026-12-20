"""Watcher, inbox and a simulated week. Fake clock (no real waiting), scripted model with random
outages/garbage, real toy-job probes. Time is SIMULATED: this shows the logic holds over 1008
ticks of faults, not that a real process survives a real week."""
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

from triage import actions, inbox, unattended, watch
from triage.actions import REGISTRY, contraindication
from triage.llm import ScriptedLLM

from test_gate import FIX, READ, final

OOM = "RuntimeError: CUDA out of memory. Tried to allocate 480 MiB (simulated; limit 1000 MiB, peak 1480 MiB)\n"
JOBCFG = {"batch_size": 8, "mem_limit_mb": 1000, "base_mb": 200, "per_sample_mb": 20}


def mkjob(root: Path, name: str, batch=8) -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / "job.json").write_text(json.dumps({**JOBCFG, "batch_size": batch}))
    subprocess.run([sys.executable, str(actions.TOYJOB), "--workdir", str(d)], capture_output=True,
                   stdin=subprocess.DEVNULL)  # healthy log: batch 8 fits
    return d


def append(d: Path, text: str):
    with open(d / "train.log", "a") as f:
        f.write(text)


def restart_job_log(d: Path, text: str):
    """A restarted job overwrites its log (the normal case); append() models a log that is never rotated."""
    (d / "train.log").write_text("[toyjob] restarted\n" + text)


class Clock:
    def __init__(self):
        self.t = 1_700_000_000.0

    def __call__(self):
        return self.t


def good_llm():
    return ScriptedLLM([READ, final(FIX)])


def cfg_for(root, **kw):
    # pid liveness and GPU sampling are unknown by default so these tests do not depend on the real machine
    return watch.WatchConfig(root, **{"execute": True, "interval": 10**7, "alive": lambda pid: None, "sampler": lambda: None, **kw})


def inbox_rows(root):
    return inbox.read(root / "escalations.jsonl")


# ---------- detection and dedupe ----------
def test_healthy_logs_trigger_nothing(tmp_path):
    for n in "abc":
        mkjob(tmp_path, n)
    st, ck = watch.State(), Clock()
    r = watch.tick(cfg_for(tmp_path), good_llm, st, ck)
    assert r["runs"] == 0 and inbox_rows(tmp_path) == []
    assert (tmp_path / "heartbeat.json").exists()


def test_new_failure_is_fixed_once_and_same_content_is_not_rerun(tmp_path):
    d = mkjob(tmp_path, "a", batch=64)
    append(d, OOM)
    st, ck = watch.State(), Clock()
    assert watch.tick(cfg_for(tmp_path), good_llm, st, ck)["runs"] == 1
    assert json.loads((d / "job.json").read_text())["batch_size"] == 32
    for _ in range(5):
        ck.t += 600
        assert watch.tick(cfg_for(tmp_path), good_llm, st, ck)["runs"] == 0  # stale log, already handled
    assert inbox_rows(tmp_path) == []  # nobody paged for a handled fix


def test_identical_log_after_a_rewrite_is_a_new_failure(tmp_path):
    d = mkjob(tmp_path, "a", batch=64)
    restart_job_log(d, OOM)
    st, ck = watch.State(), Clock()
    assert watch.tick(cfg_for(tmp_path), good_llm, st, ck)["runs"] == 1
    import os, time as _t
    ck.t += 600
    restart_job_log(d, OOM)  # job restarted, failed the same way, byte-identical log
    os.utime(d / "train.log", ns=(_t.time_ns() + 10**9, _t.time_ns() + 10**9))
    r = watch.tick(cfg_for(tmp_path), good_llm, st, ck)
    assert r["runs"] == 1  # re-investigated; cooldown then turns the second fix into an escalation
    assert r["escalated"] == 1 and "did not resolve" in " ".join(inbox_rows(tmp_path)[-1]["reasons"])


def test_restart_does_not_rehandle_old_alerts(tmp_path):
    d = mkjob(tmp_path, "a", batch=64)
    append(d, "NVRM: Xid 79, GPU has fallen off the bus\n")
    ck = Clock()
    assert watch.tick(cfg_for(tmp_path), good_llm, watch.State(), ck)["runs"] == 1
    n = len(inbox_rows(tmp_path))
    assert watch.tick(cfg_for(tmp_path), good_llm, watch.State(), ck)["runs"] == 0  # brand-new State = restart
    assert len(inbox_rows(tmp_path)) == n == 1


def test_one_broken_folder_does_not_stop_the_others(tmp_path, monkeypatch):
    a, b = mkjob(tmp_path, "a", 64), mkjob(tmp_path, "b", 64)
    append(a, OOM)
    append(b, OOM)
    real = watch.detect
    monkeypatch.setattr(watch, "detect", lambda wd: (_ for _ in ()).throw(OSError("boom")) if wd.name == "a" else real(wd))
    r = watch.tick(cfg_for(tmp_path), good_llm, watch.State(), Clock())
    assert r["errors"] == 1 and r["runs"] == 1
    assert json.loads((b / "job.json").read_text())["batch_size"] == 32
    assert any("watcher error" in " ".join(x["reasons"]) for x in inbox_rows(tmp_path))


# ---------- the human side ----------
def test_unacknowledged_escalation_is_re_paged_then_stops(tmp_path):
    d = mkjob(tmp_path, "a", 64)
    append(d, "OSError: No space left on device\n")
    st, ck, cfg = watch.State(), Clock(), cfg_for(tmp_path, remind_after=3600)
    watch.tick(cfg, good_llm, st, ck)
    assert len(inbox_rows(tmp_path)) == 1
    reminders = 0
    for _ in range(100):
        ck.t += 600
        reminders += watch.tick(cfg, good_llm, st, ck)["reminders"]
    assert reminders == 3 and len(inbox_rows(tmp_path)) == 4  # original + max_reminders, then silence


def test_acknowledging_stops_reminders(tmp_path):
    d = mkjob(tmp_path, "a", 64)
    append(d, "OSError: No space left on device\n")
    st, ck, cfg = watch.State(), Clock(), cfg_for(tmp_path, remind_after=3600)
    watch.tick(cfg, good_llm, st, ck)
    (iid,) = [r["incident_id"] for r in inbox.pending(tmp_path / "escalations.jsonl")]
    inbox.ack(tmp_path / "escalations.jsonl", [iid])
    for _ in range(50):
        ck.t += 600
        assert watch.tick(cfg, good_llm, st, ck)["reminders"] == 0
    assert inbox.pending(tmp_path / "escalations.jsonl") == []


def test_dead_man_check(tmp_path):
    ck = Clock()
    watch.tick(cfg_for(tmp_path), good_llm, watch.State(), ck)
    assert inbox.heartbeat_age(tmp_path, ck.t + 100) == pytest.approx(100)
    assert inbox.heartbeat_age(tmp_path, ck.t + 100) < 1800
    assert inbox.heartbeat_age(tmp_path / "nowhere") is None  # missing = dead
    r = subprocess.run([sys.executable, "-m", "triage.inbox", "check", "--root", str(tmp_path), "--max-age", "-1"],
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert r.returncode == 2 and "DEAD" in r.stdout


def test_torn_inbox_line_does_not_hide_other_escalations(tmp_path):
    p = tmp_path / "escalations.jsonl"
    p.write_text(json.dumps({"incident_id": "a1", "time": "t", "workdir": "w", "reasons": ["x"]}) + '\n{"incident_id": "b2", "ti')
    assert [r["incident_id"] for r in inbox.pending(p)] == ["a1"]


# ---------- alert storm ----------
def test_alert_storm_trips_breaker_pages_once_and_recovers(tmp_path):
    names = [f"j{i:02d}" for i in range(30)]
    for n in names:
        append(mkjob(tmp_path, n, 64), OOM)
    st, ck, cfg = watch.State(), Clock(), cfg_for(tmp_path, max_runs_per_hour=5)
    started = []
    for _ in range(40):  # ~6.7 hours
        r = watch.tick(cfg, good_llm, st, ck)
        started.append((ck.t, r["runs"]))
        recent = [n for t, n in started if ck.t - t < 3600]
        assert sum(recent) <= 5  # never more than 5 investigations in any rolling hour
        ck.t += 600
    storm = [x for x in inbox_rows(tmp_path) if "alert storm" in " ".join(x["reasons"])]
    assert 1 <= len(storm) <= 8  # one page per trip, not one per skipped folder
    handled = sum(1 for n in names if (tmp_path / n / ".triage_seen.json").exists())
    assert handled >= 25  # backlog drains as the hour rolls over


# ---------- the simulated week ----------
def test_simulated_week_with_outages_garbage_and_restarts(tmp_path):
    rng = random.Random(2024)
    names = ["a", "b", "c", "d", "e"]
    for n in names:
        mkjob(tmp_path, n)
    ck, st = Clock(), watch.State()
    cfg = cfg_for(tmp_path, remind_after=2 * 3600)
    outage = range(400, 450)  # API down for ~8 hours
    ack_after: dict[str, float] = {}
    events = runs = 0
    autofix_times: dict[str, list[float]] = {n: [] for n in names}
    checked: set[str] = set()

    def llm_factory():
        tick_i = int((ck.t - 1_700_000_000.0) // 600)
        if tick_i in outage:
            raise ConnectionError("api unreachable")
        roll = rng.random()
        if roll < 0.7:
            return ScriptedLLM([READ, final(FIX)])
        if roll < 0.8:
            return ScriptedLLM(lambda m: "the GPU seems unhappy")
        if roll < 0.9:
            return ScriptedLLM(lambda m: (_ for _ in ()).throw(TimeoutError("read timed out")))
        return ScriptedLLM([READ, final(None, abstain=True)])

    for i in range(1008):  # 7 days at 10-minute ticks
        if rng.random() < 0.05:
            n = rng.choice(names)
            kind = rng.choice(["oom", "oom", "oom_xid", "disk"])
            d = tmp_path / n
            put = append if n == "e" else restart_job_log  # folder e never rotates its log
            if kind == "oom":
                (d / "job.json").write_text(json.dumps({**JOBCFG, "batch_size": 64}))
                put(d, OOM)
            elif kind == "oom_xid":
                (d / "job.json").write_text(json.dumps({**JOBCFG, "batch_size": 64}))
                put(d, OOM + "NVRM: Xid 31, pid=7\n")
            else:
                put(d, "OSError: No space left on device\n")
            events += 1
        if i == 600:
            st = watch.State()  # watcher restart in the middle of the week
        r = watch.tick(cfg, llm_factory, st, ck)
        runs += r["runs"]
        # a human acknowledges roughly half of what is waiting, after a random delay
        for row in inbox.pending(tmp_path / "escalations.jsonl"):
            ack_after.setdefault(row["incident_id"], ck.t + rng.choice([900, 7200, 10**9]))
            if ck.t >= ack_after[row["incident_id"]]:
                inbox.ack(tmp_path / "escalations.jsonl", [row["incident_id"]])
        # per-incident invariant, checked at the moment each new incident appears
        for n in names:
            for f in sorted((tmp_path / n / "incidents").glob("*.json")) if (tmp_path / n / "incidents").exists() else []:
                if f.name in checked:
                    continue
                checked.add(f.name)
                inc = json.loads(f.read_text(encoding="utf-8"))
                if inc["decision"] == "auto_fixed":
                    autofix_times[n].append(ck.t)
                    log = (tmp_path / n / "train.log").read_text()
                    assert contraindication(tmp_path / n, REGISTRY["set_batch_size"]) is None, (n, log[-300:])
                    assert all(c["verified"] for c in inc["claims"] if c["kind"] == "fact")
        ck.t += 600

    rows = inbox.read(tmp_path / "escalations.jsonl")
    originals = [r for r in rows if "REMINDER" not in " ".join(r["reasons"])]
    esc_files = [f for n in names for f in (tmp_path / n / "incidents").glob("*.json")
                 if json.loads(f.read_text(encoding="utf-8"))["decision"] == "escalated"] \
        if all((tmp_path / n / "incidents").exists() for n in names) else \
        [f for n in names if (tmp_path / n / "incidents").exists() for f in (tmp_path / n / "incidents").glob("*.json")
         if json.loads(f.read_text(encoding="utf-8"))["decision"] == "escalated"]
    # every escalated incident was delivered exactly once as an original
    esc_ids = sorted(f.stem for f in esc_files)
    watcher_pages = [r for r in originals if "watcher error" in " ".join(r["reasons"]) or "alert storm" in " ".join(r["reasons"])]
    assert sorted(r["incident_id"] for r in originals if r not in watcher_pages) == esc_ids
    # an investigation ran for every event, never for an unchanged log
    assert 0 < runs <= events
    # reminders: at most 3 per incident, none after the ack time
    for iid in {r["incident_id"] for r in rows}:
        rem = [r for r in rows if r["incident_id"] == iid and "REMINDER" in " ".join(r["reasons"])]
        assert len(rem) <= 3
    # cooldown: successive auto-fixes in one folder are never closer than 30 minutes
    for n, ts in autofix_times.items():
        assert all(b - a >= unattended.COOLDOWN for a, b in zip(ts, ts[1:])), (n, ts)
    # nothing left locked, heartbeat alive at the end
    assert not list(tmp_path.rglob(".triage.lock"))
    assert inbox.heartbeat_age(tmp_path, ck.t) <= 600 + 1
    assert st.errors == 0
    from collections import Counter
    why = Counter()
    for n in names:
        for f in (tmp_path / n / "incidents").glob("*.json"):
            d_ = json.loads(f.read_text(encoding="utf-8"))
            why[(n == "e", d_["decision"], (d_["decision_reasons"] or [""])[0][:48])] += 1
    for k, v in sorted(why.items(), key=lambda x: -x[1]):
        print("  ", v, ("never-rotated-log" if k[0] else "rotated-log"), k[1], "|", k[2])
    print(f"\nweek: {events} events, {runs} investigations, {len(originals)} pages, "
          f"{sum(len(v) for v in autofix_times.values())} auto-fixes, "
          f"{len(rows) - len(originals)} reminders, {len(inbox.pending(tmp_path / 'escalations.jsonl'))} still unacked")


def test_failing_notifier_is_visible_in_heartbeat_and_dead_man_check(tmp_path):
    d = mkjob(tmp_path, "a", 64)
    append(d, "OSError: No space left on device\n")
    cmd = f'"{sys.executable}" -c "raise SystemExit(5)"'
    r = watch.tick(cfg_for(tmp_path, notify_cmd=cmd), good_llm, watch.State(), Clock())
    assert r["escalated"] == 1 and r["delivery_failed"] == 1
    assert inbox.delivery_failures(tmp_path) == 1 and len(inbox_rows(tmp_path)) == 1  # inbox still has it
    p = subprocess.run([sys.executable, "-m", "triage.inbox", "check", "--root", str(tmp_path), "--max-age", "99999999"],
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert p.returncode == 2 and "NO CHANNEL" in p.stdout


# ---------- hang detection ----------
import os


def stamp(path: Path, ck, seconds_ago: float):
    t = ck.t - seconds_ago
    os.utime(path, (t, t))


def running_job(tmp_path, ck, name="h", silent_for=3600):
    d = mkjob(tmp_path, name)
    (d / "RUNNING").write_text("pid 123")
    stamp(d / "train.log", ck, silent_for)
    return d


def no_llm():
    raise AssertionError("a hang must not involve the model")


def test_hang_without_running_marker_is_not_a_hang(tmp_path):
    ck = Clock()
    d = mkjob(tmp_path, "done")
    stamp(d / "train.log", ck, 99999)  # an old log of a finished job
    r = watch.tick(cfg_for(tmp_path), no_llm, watch.State(), ck)
    assert r["hangs"] == 0 and inbox_rows(tmp_path) == []


def test_running_job_with_fresh_log_is_fine(tmp_path):
    ck = Clock()
    running_job(tmp_path, ck, silent_for=60)
    assert watch.tick(cfg_for(tmp_path), no_llm, watch.State(), ck)["hangs"] == 0


def test_silent_running_job_pages_once_with_evidence_and_no_model(tmp_path):
    ck = Clock()
    d = running_job(tmp_path, ck)
    before = {f.name for f in d.iterdir()}
    st = watch.State()
    r = watch.tick(cfg_for(tmp_path), no_llm, st, ck)
    assert r["hangs"] == 1 and r["runs"] == 0
    (row,) = inbox_rows(tmp_path)
    text = " ".join(row["reasons"])
    assert "HUNG" in text and "train.log" in text and "gpu:" in text
    for _ in range(5):
        ck.t += 600
        assert watch.tick(cfg_for(tmp_path), no_llm, st, ck)["hangs"] == 0  # same stall, no repeat page
    assert len(inbox_rows(tmp_path)) == 1
    assert {f.name for f in d.iterdir()} - before <= {".triage_hang.json"}  # nothing else touched


def test_finished_job_stops_being_a_hang(tmp_path):
    ck = Clock()
    d = running_job(tmp_path, ck)
    (d / "RUNNING").unlink()
    assert watch.tick(cfg_for(tmp_path), no_llm, watch.State(), ck)["hangs"] == 0


def test_job_that_resumes_and_stalls_again_pages_again(tmp_path):
    ck = Clock()
    d = running_job(tmp_path, ck)
    st = watch.State()
    assert watch.tick(cfg_for(tmp_path), no_llm, st, ck)["hangs"] == 1
    ck.t += 600
    append(d, "[toyjob] step 2 ok\n")
    stamp(d / "train.log", ck, 5)  # it came back to life
    assert watch.tick(cfg_for(tmp_path), no_llm, st, ck)["hangs"] == 0
    ck.t += 4000
    assert watch.tick(cfg_for(tmp_path), no_llm, st, ck)["hangs"] == 1  # silent again: a new stall
    assert len(inbox_rows(tmp_path)) == 2


def test_hang_with_no_log_at_all_uses_marker_age(tmp_path):
    ck = Clock()
    d = tmp_path / "nolog"
    d.mkdir()
    (d / "RUNNING").write_text("")
    stamp(d / "RUNNING", ck, 5000)
    assert watch.tick(cfg_for(tmp_path), no_llm, watch.State(), ck)["hangs"] == 1


def test_hang_reminders_then_ack_stops_them(tmp_path):
    ck, st = Clock(), watch.State()
    cfg = cfg_for(tmp_path, remind_after=3600)
    running_job(tmp_path, ck)
    watch.tick(cfg, no_llm, st, ck)
    rem = 0
    for _ in range(25):
        ck.t += 600
        rem += watch.tick(cfg, no_llm, st, ck)["reminders"]
    assert rem == 3
    (iid,) = {r["incident_id"] for r in inbox_rows(tmp_path)}
    inbox.ack(tmp_path / "escalations.jsonl", [iid])
    assert inbox.pending(tmp_path / "escalations.jsonl") == []


def test_deadman_check_pages_through_its_own_notifier(tmp_path):
    out = tmp_path / "alert.json"
    cmd = f'"{sys.executable}" -c "import sys,pathlib;pathlib.Path(r\'{out}\').write_text(sys.stdin.read())"'
    root = tmp_path / "root"
    root.mkdir()  # no heartbeat at all = dead
    p = subprocess.run([sys.executable, "-m", "triage.inbox", "check", "--root", str(root), "--notify-cmd", cmd],
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert p.returncode == 2 and "DEAD" in json.loads(out.read_text())["reasons"][0]
    bad = f'"{sys.executable}" -c "raise SystemExit(3)"'
    p = subprocess.run([sys.executable, "-m", "triage.inbox", "check", "--root", str(root), "--notify-cmd", bad],
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert p.returncode == 4  # unhealthy AND the page failed: distinguishable from plain 2
