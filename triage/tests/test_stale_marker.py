"""remove_stale_marker: the second autonomous action. Its safety comes from CODE (the pid check), not from
anything the model says, so the model is allowed to lie in these tests and the action must still be refused."""
import json
import os
import subprocess
import sys

import pytest

from triage import actions, checks
from triage.agent import Config, investigate
from triage.llm import ScriptedLLM

from test_gate import reply


def dead_pid() -> int:
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


@pytest.fixture
def job(tmp_path):
    (tmp_path / "job.json").write_text(json.dumps({"batch_size": 8}))
    (tmp_path / "train.log").write_text("[toyjob] step 41 ok\n[toyjob] step 42 ok\n")
    return tmp_path


def marker(job, text):
    (job / "RUNNING").write_text(text)


REMOVE = {"name": "remove_stale_marker", "params": {}}
READ = reply({"tool": "read_log", "args": {}})
STATUS = reply({"tool": "job_status", "args": {}})


def final(quote, call="c1", action=REMOVE, severity=0.1):
    return reply({"final": {"abstain": False, "diagnosis": "stale marker", "why": "process is gone",
                            "claims": [{"kind": "fact", "text": "evidence", "citations": [{"call_id": call, "quote": quote}]}],
                            "proposed_action": action, "severity": severity}})


def test_job_status_reports_dead_alive_and_unknown(job):
    from triage.tools import Toolbox
    marker(job, f"pid {dead_pid()}")
    assert "process alive: NO (verified by code)" in Toolbox(job).call("job_status", {}).output
    marker(job, f"pid {os.getpid()}")
    assert "process alive: YES" in Toolbox(job).call("job_status", {}).output
    marker(job, "")
    assert "process alive: UNKNOWN" in Toolbox(job).call("job_status", {}).output
    (job / "RUNNING").unlink()
    assert "absent" in Toolbox(job).call("job_status", {}).output


def test_dead_process_marker_is_removed_with_backup(job):
    marker(job, f"pid {dead_pid()}")
    inc = investigate({}, job, ScriptedLLM([STATUS, final("process alive: NO (verified by code)")]), Config(execute=True))
    assert inc.decision == "auto_fixed", inc.decision_reasons
    assert not (job / "RUNNING").exists() and (job / "RUNNING.bak").exists()  # reversible
    assert (job / "job.json").read_text() == json.dumps({"batch_size": 8})  # nothing else touched


def test_dry_run_changes_nothing(job):
    marker(job, f"pid {dead_pid()}")
    inc = investigate({}, job, ScriptedLLM([STATUS, final("process alive: NO (verified by code)")]), Config(execute=False))
    assert inc.decision == "would_execute" and (job / "RUNNING").exists() and not (job / "RUNNING.bak").exists()


def test_a_lying_model_cannot_remove_a_live_jobs_marker(job):
    marker(job, f"pid {os.getpid()}")  # the job IS running (this test process)
    out = investigate({}, job, ScriptedLLM([STATUS, final("process alive: YES")]), Config(execute=True))
    assert out.decision == "escalated" and "safety guard refused" in out.decision_reasons[0] and (job / "RUNNING").exists()


def test_unknown_or_missing_pid_is_never_removed(job):
    for text in ("", "started at noon"):
        marker(job, text)
        out = investigate({}, job, ScriptedLLM([READ, final("step 42 ok")]), Config(execute=True))
        assert out.decision == "escalated" and (job / "RUNNING").exists(), text


def test_no_marker_means_nothing_to_remove(job):
    out = investigate({}, job, ScriptedLLM([READ, final("step 42 ok")]), Config(execute=True))
    assert out.decision == "escalated" and "no RUNNING marker" in " ".join(out.decision_reasons)


def test_process_that_comes_back_between_decision_and_execution_is_not_touched(job, monkeypatch):
    marker(job, f"pid {dead_pid()}")
    calls = {"n": 0}

    def flaky(pid):
        calls["n"] += 1
        return calls["n"] > 2  # dead for the decision guard and the simulation, alive again when it is about to act

    monkeypatch.setattr(checks, "pid_alive", flaky)
    out = investigate({}, job, ScriptedLLM([READ, final("step 42 ok")]), Config(execute=True))
    assert out.decision == "escalated" and "execution time" in out.execution["tail"]
    assert (job / "RUNNING").exists() and calls["n"] >= 2


def test_failed_probe_restores_the_marker(job, monkeypatch):
    marker(job, f"pid {dead_pid()}")
    spec = actions.REGISTRY["remove_stale_marker"]
    original = spec.probe
    n = {"calls": 0}

    def probe(wd, log):  # passes in the simulation, fails after the real change
        n["calls"] += 1
        return {"ok": n["calls"] == 1, "exit": 0, "tail": "forced failure on the real run"}
    object.__setattr__(spec, "probe", probe)
    try:
        out = investigate({}, job, ScriptedLLM([READ, final("step 42 ok")]), Config(execute=True))
    finally:
        object.__setattr__(spec, "probe", original)
    assert out.decision == "escalated" and (job / "RUNNING").exists() and out.execution["rolled_back"]


def test_params_must_be_exactly_empty(job):
    marker(job, f"pid {dead_pid()}")
    out = investigate({}, job, ScriptedLLM([READ, final("step 42 ok", action={"name": "remove_stale_marker", "params": {"path": "/"}})]),
                      Config(execute=True))
    assert out.decision == "escalated" and "invalid parameters" in out.decision_reasons[0] and (job / "RUNNING").exists()


def test_simulation_respects_the_guard(job):
    marker(job, f"pid {os.getpid()}")
    assert actions.simulate(job, "remove_stale_marker", {})["ok"] is False
    marker(job, f"pid {dead_pid()}")
    r = actions.simulate(job, "remove_stale_marker", {})
    assert r["ok"] and (job / "RUNNING").exists()  # simulated on a copy only
