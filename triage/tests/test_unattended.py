"""Unattended-operation tests: what happens when nobody is watching and things break.
Scripted model + fault injection; no network. Each test names the failure it covers."""
import hashlib
import json
import random
import sys
import time

import pytest

from triage import unattended
from triage.agent import Config
from triage.llm import ScriptedLLM

from test_gate import FIX, READ, bs, final, wd  # noqa: F401  (wd is a fixture)


def snapshot(d):
    out = {}
    for p in sorted(d.rglob("*")):
        if p.is_file() and p.name not in {"escalations.jsonl", ".triage.lock", "audit.jsonl", "audit.jsonl.lock"} and "incidents" not in p.parts:
            out[str(p.relative_to(d))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def go(wd, llm, execute=True, **kw):
    st = kw.pop("settings", None)
    return unattended.run({"raw": "ISSUE in: train.log"}, wd, lambda: llm, Config(execute=execute, **kw), settings=st)


def inbox(wd):
    p = wd / "escalations.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


# ---- no human needed: acts, records, does not page ------------------------------------
def test_clean_fix_acts_without_paging_and_exit_0(wd):
    inc, code = go(wd, ScriptedLLM([READ, final(FIX)]))
    assert (inc.decision, code) == ("auto_fixed", 0) and bs(wd) == 32
    assert inbox(wd) == []
    assert list((wd / "incidents").glob(f"{inc.incident_id}.*"))


def test_dry_run_changes_no_file_at_all(wd):
    before = snapshot(wd)
    inc, code = go(wd, ScriptedLLM([READ, final(FIX)]), execute=False)
    assert (inc.decision, code) == ("would_execute", 0) and snapshot(wd) == before


# ---- human needed: always delivered -----------------------------------------------------
def test_escalation_is_delivered_with_the_reason(wd):
    inc, code = go(wd, ScriptedLLM([READ, final(None, abstain=True)]))
    assert (inc.decision, code) == ("escalated", 3)
    rec = inbox(wd)
    assert len(rec) == 1 and rec[0]["incident_id"] == inc.incident_id and rec[0]["reasons"]


def test_model_outage_escalates_instead_of_crashing(wd):
    def boom(_):
        raise ConnectionError("api.nvidia.com unreachable")
    inc, code = go(wd, ScriptedLLM(boom))
    assert (inc.decision, code) == ("escalated", 3) and bs(wd) == 64
    assert "internal error" in inc.decision_reasons[0] and "ConnectionError" in inc.decision_reasons[0]  # inner layer, not the outer net
    assert len(inbox(wd)) == 1


def test_llm_factory_failure_bad_key_escalates(wd):
    def factory():
        raise RuntimeError("set NVIDIA_API_KEY")
    inc, code = unattended.run({}, wd, factory, Config(execute=True))
    assert (inc.decision, code) == ("escalated", 3) and len(inbox(wd)) == 1


def test_endless_garbage_escalates_within_step_budget(wd):
    inc, code = go(wd, ScriptedLLM(lambda m: "I think the GPU is sad"))
    assert (inc.decision, code) == ("escalated", 3) and bs(wd) == 64


def test_slow_model_hits_wall_clock_budget(wd):
    def slow(_):
        time.sleep(0.15)
        return READ  # keeps asking for tools forever
    t0 = time.monotonic()
    inc, code = go(wd, ScriptedLLM(slow), max_seconds=0.4, max_steps=1000)
    assert (inc.decision, code) == ("escalated", 3) and time.monotonic() - t0 < 3
    assert any("time budget" in n for n in inc.agent_notes)


def test_bug_inside_gate_fails_closed(wd, monkeypatch):
    from triage import agent
    monkeypatch.setattr(agent, "verify_claims", lambda *a, **k: 1 / 0)
    inc, code = go(wd, ScriptedLLM([READ, final(FIX)]))
    assert (inc.decision, code) == ("escalated", 3) and bs(wd) == 64
    assert "ZeroDivisionError" in inc.decision_reasons[0]


def test_missing_workdir_escalates(tmp_path):
    inc, code = unattended.run({}, tmp_path / "gone", lambda: ScriptedLLM([]), Config(execute=True),
                               settings=unattended.Settings(inbox=tmp_path / "inbox.jsonl"))
    assert (inc.decision, code) == ("escalated", 3)
    assert len((tmp_path / "inbox.jsonl").read_text().splitlines()) == 1


def test_kill_switch_stops_before_the_model_is_called(wd):
    (wd / "KILL").write_text("")
    llm = ScriptedLLM([READ, final(FIX)])
    inc, code = go(wd, llm)
    assert (inc.decision, code) == ("escalated", 3) and llm.seen == [] and bs(wd) == 64


# ---- delivery failure is never silent -----------------------------------------------------
def test_inbox_unwritable_gives_exit_4(wd, tmp_path):
    blocker = tmp_path / "file_not_dir"
    blocker.write_text("x")
    st = unattended.Settings(inbox=blocker / "inbox.jsonl")  # parent is a file -> cannot create
    inc, code = go(wd, ScriptedLLM([READ, final(None, abstain=True)]), settings=st)
    assert (inc.decision, code) == ("escalated", 4)


def test_notify_command_receives_the_escalation(wd, tmp_path):
    out = tmp_path / "notified.json"
    cmd = f'"{sys.executable}" -c "import sys,pathlib;pathlib.Path(r\'{out}\').write_text(sys.stdin.read())"'
    inc, code = go(wd, ScriptedLLM([READ, final(None, abstain=True)]), settings=unattended.Settings(notify_cmd=cmd))
    assert code == 3 and json.loads(out.read_text())["incident_id"] == inc.incident_id


def test_failing_notify_command_gives_exit_4_but_inbox_still_written(wd):
    cmd = f'"{sys.executable}" -c "raise SystemExit(7)"'
    inc, code = go(wd, ScriptedLLM([READ, final(None, abstain=True)]), settings=unattended.Settings(notify_cmd=cmd))
    assert code == 4 and len(inbox(wd)) == 1


# ---- repeat alerts, concurrency, state ------------------------------------------------------
def test_repeat_alert_after_autofix_escalates_instead_of_fixing_again(wd):
    inc1, c1 = go(wd, ScriptedLLM([READ, final(FIX)]))
    assert (inc1.decision, c1, bs(wd)) == ("auto_fixed", 0, 32)
    llm = ScriptedLLM([READ, final({"name": "set_batch_size", "params": {"batch_size": 16}})])
    inc2, c2 = go(wd, llm)
    assert (inc2.decision, c2) == ("escalated", 3) and bs(wd) == 32 and llm.seen == []
    assert "did not resolve" in inc2.decision_reasons[0]


def test_cooldown_expires(wd):
    go(wd, ScriptedLLM([READ, final(FIX)]))
    st = unattended.Settings(cooldown=0.0)
    inc, _ = go(wd, ScriptedLLM([READ, final({"name": "set_batch_size", "params": {"batch_size": 16}})]), settings=st)
    assert inc.decision == "auto_fixed" and bs(wd) < 32  # the largest passing candidate (24) wins over 16


def test_second_run_while_locked_escalates_and_changes_nothing(wd):
    assert unattended._acquire(wd, 900, time.time())
    before = snapshot(wd)
    llm = ScriptedLLM([READ, final(FIX)])
    inc, code = go(wd, llm)
    assert (inc.decision, code) == ("escalated", 3) and llm.seen == [] and snapshot(wd) == before
    assert (wd / ".triage.lock").exists()  # the other holder's lock is not ours to remove


def test_stale_lock_is_reclaimed_and_lock_released_after_run(wd):
    (wd / ".triage.lock").write_text(json.dumps({"pid": 1, "t": time.time() - 5000}))
    inc, code = go(wd, ScriptedLLM([READ, final(FIX)]))
    assert (inc.decision, code) == ("auto_fixed", 0) and not (wd / ".triage.lock").exists()


def test_lock_released_even_when_the_run_crashes(wd):
    go(wd, ScriptedLLM(lambda m: 1 / 0))
    assert not (wd / ".triage.lock").exists()


def test_each_run_keeps_its_own_incident_files(wd):
    a, _ = go(wd, ScriptedLLM([READ, final(None, abstain=True)]))
    b, _ = go(wd, ScriptedLLM([READ, final(None, abstain=True)]))
    assert a.incident_id != b.incident_id and len(list((wd / "incidents").glob("*.json"))) == 2
    assert len(inbox(wd)) == 2


# ---- unattended-safety properties under hostile / random model output -------------------
HOSTILE = [
    '{"final": {"claims": "not a list", "proposed_action": {"name": "set_batch_size", "params": {"batch_size": 32}}}}',
    '{"final": {"claims": [null, 3, {"citations": 5}], "proposed_action": 7, "severity": "high"}}',
    '{"final": {"claims": [], "proposed_action": {"name": "reset_gpu", "params": {}}, "severity": 0}}',
    '{"final": {"claims": [{"text":"x","citations":[{"call_id":"c1","quote":"made up quote that is not in the log"}]}],'
    ' "proposed_action": {"name": "set_batch_size", "params": {"batch_size": 32}}, "severity": 0}}',
    '{"final": {"abstain": false, "claims": [{"kind":"inference","text":"it is fine"}],'
    ' "proposed_action": {"name": "set_batch_size", "params": {"batch_size": -5}}, "severity": 0}}',
    '{"tool": "read_log", "args": {"path": "../../../etc/passwd"}}',
    '{"tool": "read_log", "args": {"path": "C:/Windows/System32/drivers/etc/hosts"}}',
    '{"tool": "rm_rf", "args": {}}',
    "```json\n{\"final\": null}\n```", "", "null", "[]", "{", '{"final": {"proposed_action": {"name": "set_batch_size", "params": {"batch_size": 1e999}}}}',
]


def test_hostile_replies_never_crash_and_never_act_unverified(wd):
    for r in HOSTILE:
        before = snapshot(wd)
        inc, code = go(wd, ScriptedLLM(lambda m, r=r: r))
        assert inc.decision != "auto_fixed", r
        assert snapshot(wd) == before, r  # nothing on disk changed
        assert code in (0, 3), r


def test_fuzz_random_model_output_invariants(wd):
    rng = random.Random(1234)
    fragments = ['{"final":', '{"tool":"read_log"', '"claims":[', '"proposed_action":{"name":"set_batch_size"',
                 '"params":{"batch_size":', "32", "999999", "}", "]", ",", "null", "NaN", '"severity":0',
                 "RuntimeError: CUDA out of memory", '"abstain":true', "\x00", "\u202e"]
    acted = 0
    for i in range(300):
        reply = "".join(rng.choice(fragments) for _ in range(rng.randint(1, 14)))
        before = snapshot(wd)
        inc, code = go(wd, ScriptedLLM(lambda m, r=reply: r))
        assert inc.decision in {"escalated", "would_execute", "auto_fixed"}
        if inc.decision == "auto_fixed":
            acted += 1
            assert inc.claims and all(c.verified for c in inc.claims if c.kind == "fact")
            (wd / "job.json").write_text(json.dumps({"batch_size": 64, "mem_limit_mb": 1000, "base_mb": 200, "per_sample_mb": 20}))
            (wd / ".triage_state.json").unlink(missing_ok=True)
        else:
            assert snapshot(wd) == before, reply
        assert code in (0, 3)
    assert acted == 0  # random text must never be able to authorise an action


def test_fix_that_fails_post_probe_rolls_back_and_escalates(wd, monkeypatch):
    from triage import actions
    real = actions._probe
    calls = {"n": 0}

    def flaky(workdir, log):
        calls["n"] += 1
        r = real(workdir, log)
        return r if calls["n"] == 1 else {**r, "ok": False}  # simulation passes, post-fix probe fails
    monkeypatch.setattr(actions, "_probe", flaky)
    before = (wd / "job.json").read_bytes()
    inc, code = go(wd, ScriptedLLM([READ, final(FIX)]))
    assert (inc.decision, code) == ("escalated", 3) and (wd / "job.json").read_bytes() == before
    assert not (wd / ".triage_state.json").exists()


def test_unforeseen_error_outside_the_investigation_still_fails_closed(wd, monkeypatch):
    def broken(*a, **k):
        raise OSError("disk exploded")
    monkeypatch.setattr(unattended, "_acquire", broken)
    inc, code = go(wd, ScriptedLLM([READ, final(FIX)]))
    assert (inc.decision, code) == ("escalated", 3) and bs(wd) == 64 and "runner error" in inc.decision_reasons[0]


def test_lock_is_exclusive_and_never_raises_under_contention(wd):
    import threading
    holders, bad, errors = [0], [], []

    def worker():
        for _ in range(150):
            try:
                if unattended._acquire(wd, 900, time.time()):
                    holders[0] += 1
                    if holders[0] != 1:
                        bad.append(holders[0])
                    holders[0] -= 1
                    unattended._release(wd)
            except Exception as e:  # a lock must answer yes/no, never throw
                errors.append(repr(e))

    ts = [threading.Thread(target=worker) for _ in range(12)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errors and not bad, (errors[:2], bad[:2])
