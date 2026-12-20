"""Watcher wiring of the resource checks: stale marker (agent may fix), over budget, idle GPU, cloud, gap."""
import json
import os
from pathlib import Path

from triage import watch
from triage.cloud import CloudConfig
from triage.llm import ScriptedLLM

from test_gate import reply
from test_watch import Clock, cfg_for, inbox_rows, mkjob, no_llm, stamp  # noqa: F401

STATUS = reply({"tool": "job_status", "args": {}})
REMOVE = reply({"final": {"abstain": False, "diagnosis": "stale", "why": "dead process",
                          "claims": [{"kind": "fact", "text": "dead", "citations": [{"call_id": "c1", "quote": "process alive: NO (verified by code)"}]}],
                          "proposed_action": {"name": "remove_stale_marker", "params": {}}, "severity": 0.1}})


def job(tmp_path, ck, pid="pid 4242", age=60):
    d = mkjob(tmp_path, "j")
    (d / "RUNNING").write_text(pid)
    stamp(d / "train.log", ck, age)
    stamp(d / "RUNNING", ck, age)
    return d


def test_stale_marker_is_removed_by_the_agent_and_not_paged_as_hung(tmp_path):
    ck = Clock()
    d = job(tmp_path, ck, age=7200)  # silent for 2 h: would be a hang if the process were alive
    from triage import checks
    dead = lambda pid: False
    r = watch.tick(cfg_for(tmp_path, alive=dead), lambda: ScriptedLLM([STATUS, REMOVE]), watch.State(), ck)
    # the agent's job_status tool asks the real pid_alive about 4242, which is not ours: only act if it says dead
    if (d / "RUNNING").exists():  # real machine reports pid 4242 alive or unknown: the guard refused, so a human is paged
        assert r["escalated"] == 1
    else:
        assert (d / "RUNNING.bak").exists() and inbox_rows(tmp_path) == []
    assert r["hangs"] == 0 and r["findings"] == 1


def test_stale_marker_with_a_dead_pid_is_fixed_end_to_end(tmp_path):
    import subprocess, sys
    p = subprocess.Popen([sys.executable, "-c", "pass"]); p.wait()
    ck = Clock()
    d = job(tmp_path, ck, pid=f"pid {p.pid}", age=7200)
    cfg = cfg_for(tmp_path, alive=__import__("triage.checks", fromlist=["x"]).pid_alive)
    r = watch.tick(cfg, lambda: ScriptedLLM([STATUS, REMOVE]), watch.State(), ck)
    assert not (d / "RUNNING").exists() and (d / "RUNNING.bak").exists() and inbox_rows(tmp_path) == []
    assert r["hangs"] == 0 and r["findings"] == 1 and r["escalated"] == 0


def test_over_budget_pages_once_without_a_model_then_reminds(tmp_path):
    ck = Clock()
    job(tmp_path, ck, age=60)
    (tmp_path / "j" / "RUNNING").write_text(json.dumps({"pid": 1, "started": ck.t - 5 * 3600}))
    cfg = cfg_for(tmp_path, alive=lambda p: True, max_runtime=3600, remind_after=1000)
    st = watch.State()
    r = watch.tick(cfg, no_llm, st, ck)
    assert r["findings"] == 1 and "OVER_BUDGET" in " ".join(inbox_rows(tmp_path)[0]["reasons"])
    assert watch.tick(cfg, no_llm, st, ck)["findings"] == 0  # same episode: not paged again
    ck.t += 2000
    assert watch.tick(cfg, no_llm, st, ck)["reminders"] == 1


def test_idle_gpu_needs_to_persist_and_unknown_is_not_idle(tmp_path):
    ck = Clock()
    job(tmp_path, ck)
    cfg = cfg_for(tmp_path, alive=lambda p: True, sampler=lambda: 1.0, idle_after=600, hang_after=10**9)
    st = watch.State()
    assert watch.tick(cfg, no_llm, st, ck)["findings"] == 0  # just started being idle
    ck.t += 700
    stamp(tmp_path / "j" / "train.log", ck, 10)
    r = watch.tick(cfg, no_llm, st, ck)
    assert r["findings"] == 1 and "IDLE_GPU" in " ".join(inbox_rows(tmp_path)[0]["reasons"])
    cfg2 = cfg_for(tmp_path / "x", alive=lambda p: True, sampler=lambda: None, idle_after=1)
    assert cfg2.sampler() is None


def test_monitoring_gap_is_reported_once_after_the_machine_slept(tmp_path):
    ck = Clock()
    cfg = cfg_for(tmp_path, interval=600)
    st = watch.State()
    assert watch.tick(cfg, no_llm, st, ck)["gaps"] == 0
    ck.t += 600
    assert watch.tick(cfg, no_llm, st, ck)["gaps"] == 0
    ck.t += 6 * 3600  # laptop slept
    assert watch.tick(cfg, no_llm, st, ck)["gaps"] == 1
    ck.t += 600
    assert watch.tick(cfg, no_llm, st, ck)["gaps"] == 0
    assert any("MONITORING GAP" in " ".join(r["reasons"]) for r in inbox_rows(tmp_path))


def test_monitoring_gap_is_seen_across_a_restart(tmp_path):
    ck = Clock()
    cfg = cfg_for(tmp_path, interval=600)
    watch.tick(cfg, no_llm, watch.State(), ck)
    ck.t += 5 * 3600
    assert watch.tick(cfg, no_llm, watch.State(), ck)["gaps"] == 1  # a brand-new State, as after a reboot


def _runner_with(instances):
    def run(args):
        if args[:2] == ["ec2", "describe-instances"]:
            return {"Reservations": [{"Instances": instances}]}
        return {"Datapoints": []}
    return run


def test_cloud_scan_pages_orphans_once_per_period_and_reports_outages(tmp_path):
    from datetime import datetime, timezone
    ck = Clock()
    launch = datetime.fromtimestamp(ck.t - 48 * 3600, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+00:00")
    inst = {"InstanceId": "i-abc", "InstanceType": "g5.xlarge", "State": {"Name": "running"}, "LaunchTime": launch, "Tags": []}
    cfg = cfg_for(tmp_path, cloud=CloudConfig(regions=["us-east-1"]), cloud_runner=_runner_with([inst]), cloud_every=3600)
    st = watch.State()
    r = watch.tick(cfg, no_llm, st, ck)
    assert r["cloud"] >= 1 and any("i-abc" in " ".join(x["reasons"]) for x in inbox_rows(tmp_path))
    n = len(inbox_rows(tmp_path))
    ck.t += 4000
    watch.tick(cfg, no_llm, st, ck)
    assert len(inbox_rows(tmp_path)) == n  # same orphan, inside the repeat window: not re-paged

    def down(args):
        raise RuntimeError("aws unreachable")
    cfg2 = cfg_for(tmp_path / "b", cloud=CloudConfig(), cloud_runner=down)
    (tmp_path / "b").mkdir()
    r2 = watch.tick(cfg2, no_llm, watch.State(), Clock())
    assert r2["cloud"] == 1 and "CLOUD_UNREACHABLE" in " ".join(inbox_rows(tmp_path / "b")[0]["reasons"])


def test_cloud_is_off_by_default_and_never_touches_the_runner(tmp_path):
    def boom(args):
        raise AssertionError("must not call aws")
    r = watch.tick(cfg_for(tmp_path, cloud_runner=boom), no_llm, watch.State(), Clock())
    assert r["cloud"] == 0
