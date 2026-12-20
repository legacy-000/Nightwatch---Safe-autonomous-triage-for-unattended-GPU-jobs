"""Per-job resource checks: stale marker, runtime budget, idle GPU. Injected sampler / pid probe / clock."""
import json
import subprocess
import sys
from pathlib import Path

from triage import checks
from triage.checks import folder_findings, marker_info, pid_alive

T0 = 1_700_000_000.0


def job(tmp_path, marker=None, budget=None):
    d = tmp_path / "j"
    d.mkdir()
    (d / "job.json").write_text(json.dumps({"batch_size": 8, **({"max_runtime_seconds": budget} if budget else {})}))
    if marker is not None:
        (d / "RUNNING").write_text(marker)
    return d


def kinds(fs):
    return [f.kind for f in fs]


# ---- marker contract ----
def test_marker_formats(tmp_path):
    for text, pid, started in [("pid 4242", 4242, None), ("4242", 4242, None), ("", None, None),
                               ('{"pid": 77, "started": 1700000000}', 77, 1700000000.0),
                               ('{"pid": true}', None, None), ("started at noon", None, None)]:
        d = tmp_path / f"m{abs(hash(text))}"
        d.mkdir()
        (d / "RUNNING").write_text(text)
        i = marker_info(d)
        assert (i["pid"], i["started"]) == (pid, started), text
    assert marker_info(tmp_path) is None  # no marker, not running


def test_pid_alive_real_processes():
    assert pid_alive(None) is None and pid_alive(0) is None and pid_alive(-5) is None
    import os
    assert pid_alive(os.getpid()) is True
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    assert pid_alive(p.pid) is False  # a process that has finished and been reaped


# ---- stale marker ----
def test_stale_marker_only_when_process_is_known_dead(tmp_path):
    d = job(tmp_path, "pid 4242")
    quiet = dict(sampler=lambda: 90.0)
    assert kinds(folder_findings(d, T0, alive=lambda p: False, **quiet)) == ["stale_marker"]
    assert folder_findings(d, T0, alive=lambda p: True, **quiet) == []
    assert folder_findings(d, T0, alive=lambda p: None, **quiet) == []  # cannot tell: never page


def test_dead_job_is_not_also_reported_idle_or_over_budget(tmp_path):
    d = job(tmp_path, "pid 1", budget=60)
    fs = folder_findings(d, T0 + 99999, alive=lambda p: False, sampler=lambda: 0.0, idle_after=0)
    assert kinds(fs) == ["stale_marker"]


# ---- runtime budget ----
def test_over_budget_uses_started_then_mtime_and_job_json_wins(tmp_path):
    d = job(tmp_path, json.dumps({"pid": 1, "started": T0}))
    a = dict(alive=lambda p: True, sampler=lambda: 90.0)
    assert folder_findings(d, T0 + 3000, max_runtime=3600, **a) == []
    assert kinds(folder_findings(d, T0 + 4000, max_runtime=3600, **a)) == ["over_budget"]
    assert folder_findings(d, T0 + 99999, max_runtime=None, **a) == []  # no budget anywhere = no check
    (d / "job.json").write_text(json.dumps({"max_runtime_seconds": 100}))  # per-job value beats the default
    assert kinds(folder_findings(d, T0 + 200, max_runtime=10**9, **a)) == ["over_budget"]
    k1 = folder_findings(d, T0 + 200, max_runtime=10**9, **a)[0].key
    assert folder_findings(d, T0 + 300, max_runtime=10**9, **a)[0].key == k1  # same episode, same key


def test_budget_falls_back_to_marker_mtime(tmp_path):
    d = job(tmp_path, "")
    import os
    os.utime(d / "RUNNING", (T0, T0))
    assert kinds(folder_findings(d, T0 + 7200, max_runtime=3600, alive=lambda p: True, sampler=lambda: 90.0)) == ["over_budget"]


# ---- idle GPU ----
def test_idle_gpu_needs_sustained_idleness_and_pages_one_episode_once_keyed(tmp_path):
    d = job(tmp_path, "pid 1")
    a = dict(alive=lambda p: True, idle_after=1800, idle_pct=5)
    assert folder_findings(d, T0, sampler=lambda: 1.0, **a) == []           # episode starts
    assert folder_findings(d, T0 + 1000, sampler=lambda: 2.0, **a) == []    # not long enough
    f = folder_findings(d, T0 + 1900, sampler=lambda: 0.0, **a)
    assert kinds(f) == ["idle_gpu"] and "RUNNING" in f[0].message
    again = folder_findings(d, T0 + 2500, sampler=lambda: 0.0, **a)
    assert again[0].key == f[0].key                                          # same episode: caller dedupes
    assert folder_findings(d, T0 + 2600, sampler=lambda: 80.0, **a) == []    # busy again: episode ends
    assert folder_findings(d, T0 + 2700, sampler=lambda: 0.0, **a) == []    # a new episode starts from scratch
    g = folder_findings(d, T0 + 2700 + 1900, sampler=lambda: 0.0, **a)
    assert kinds(g) == ["idle_gpu"] and g[0].key != f[0].key                 # second episode, new key


def test_unknown_gpu_reading_is_never_idle(tmp_path):
    d = job(tmp_path, "pid 1")
    a = dict(alive=lambda p: True, idle_after=10)
    folder_findings(d, T0, sampler=lambda: 0.0, **a)
    assert folder_findings(d, T0 + 99999, sampler=lambda: None, **a) == []   # nvidia-smi failed: unknown
    assert folder_findings(d, T0 + 100001, sampler=lambda: 0.0, **a) == []   # and it reset the episode


def test_not_running_clears_idle_state_and_reports_nothing(tmp_path):
    d = job(tmp_path, "pid 1")
    a = dict(alive=lambda p: True, idle_after=10, sampler=lambda: 0.0)
    folder_findings(d, T0, **a)
    assert (d / ".triage_idle.json").exists()
    (d / "RUNNING").unlink()
    assert folder_findings(d, T0 + 99999, **a) == [] and not (d / ".triage_idle.json").exists()


def test_gpu_util_returns_none_or_a_number():
    v = checks.gpu_util()
    assert v is None or 0.0 <= v <= 100.0
