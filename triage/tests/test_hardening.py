"""Attacks on the tools, the notifier and the record: each test is an attack that used to work or would work."""
import json
import os
import time

from triage import audit, unattended
from triage.agent import Config
from triage.llm import ScriptedLLM
from triage.notify_webhook import clean, message
from triage.tools import MAX_PATTERN, Toolbox

from test_gate import FIX, READ, bs, final, wd  # noqa: F401


# ---- regex denial of service (the pattern comes from the model) ----
def test_catastrophic_regex_is_stopped_not_hung(wd):
    (wd / "train.log").write_text("a" * 40 + "!\n" * 3)
    t0 = time.time()
    out = Toolbox(wd).call("grep_log", {"pattern": "(a+)+$"}).output
    assert time.time() - t0 < 12 and "took longer" in out


def test_grep_still_works_and_reports_bad_patterns(wd):
    tb = Toolbox(wd)
    assert "CUDA out of memory" in tb.call("grep_log", {"pattern": "out of memory"}).output
    assert tb.call("grep_log", {"pattern": "zzz-nothing"}).output == "(no matches)"
    assert "invalid pattern" in tb.call("grep_log", {"pattern": "("}).output
    assert "at most" in tb.call("grep_log", {"pattern": "a" * (MAX_PATTERN + 1)}).output
    assert tb.call("grep_log", {"pattern": 5}).output.startswith("ERROR")


# ---- huge or hostile log files ----
def test_huge_log_is_bounded_in_time_and_memory(wd):
    big = wd / "big.log"
    with open(big, "w") as f:
        for _ in range(400_000):
            f.write("x" * 99 + "\n")  # ~40 MB
        f.write("RuntimeError: CUDA out of memory (the only real line, at the end)\n")
    t0 = time.time()
    out = Toolbox(wd).call("read_log", {"path": "big.log"}).output
    assert time.time() - t0 < 10 and "only the last" in out and "CUDA out of memory" in out
    assert "CUDA out of memory" in Toolbox(wd).call("grep_log", {"pattern": "out of memory", "path": "big.log"}).output


def test_giant_single_line_and_binary_garbage_do_not_break_the_tools(wd):
    (wd / "line.log").write_text("y" * 5_000_000 + "\n")
    out = Toolbox(wd).call("read_log", {"path": "line.log"}).output
    assert len(out) < 7000 and "chars cut" in out
    (wd / "bin.log").write_bytes(os.urandom(200_000))
    assert not Toolbox(wd).call("read_log", {"path": "bin.log"}).output.startswith("ERROR: Unicode")


# ---- notification text built from log content ----
def test_slack_markup_from_logs_is_neutralised():
    nasty = "<!channel> <!here> <@U12345> <http://evil.example|click> & \u202etxt.exe\x00\x1b[31m"
    s = clean(nasty)
    assert "<" not in s and ">" not in s and "\u202e" not in s and "\x00" not in s and "\x1b" not in s
    assert "&lt;!channel&gt;" in s and "&amp;" in s
    assert len(clean("z" * 10_000)) == 600


def test_message_built_from_hostile_record_has_no_live_markup():
    m = message({"incident_id": "<!everyone>", "workdir": "/jobs/<@U1>", "reasons": ["last lines: <!channel> go"],
                 "proposed_action": {"name": "<!here>"}, "risk": 0.5, "audit_head": "<x>"})
    assert "<!" not in m and "<@" not in m and "&lt;!channel&gt;" in m


# ---- the audit trail is part of every run ----
def go(wd, llm, **kw):
    return unattended.run({"raw": "ISSUE in: train.log"}, wd, lambda: llm, Config(execute=True), **kw)


def test_every_run_is_recorded_and_the_head_travels_with_the_page(wd):
    inc, code = go(wd, ScriptedLLM([READ, final(None, abstain=True)]))
    assert code == 3
    ok, problems, head, n = audit.verify(wd / "audit.jsonl", wd / "incidents")
    assert ok and n == 1, problems
    rec = json.loads((wd / "escalations.jsonl").read_text().splitlines()[0])
    assert rec["audit_head"] == head
    inc2, code2 = go(wd, ScriptedLLM([READ, final(FIX)]))  # a fix is recorded too, with no page
    assert code2 == 0 and audit.verify(wd / "audit.jsonl", wd / "incidents")[2:] != (head, 1)
    assert audit.verify(wd / "audit.jsonl", wd / "incidents")[3] == 2


def test_editing_an_incident_after_the_fact_is_caught(wd):
    inc, _ = go(wd, ScriptedLLM([READ, final(FIX)]))
    f = wd / "incidents" / f"{inc.incident_id}.json"
    data = json.loads(f.read_text())
    data["decision"] = "escalated"  # someone rewrites what the agent did
    f.write_text(json.dumps(data))
    ok, problems, *_ = audit.verify(wd / "audit.jsonl", wd / "incidents")
    assert not ok and any("changed after it was recorded" in p for p in problems)


def test_a_run_that_cannot_be_recorded_is_not_silent(wd):
    (wd / "audit.jsonl").mkdir()  # the audit file cannot be written
    inc, code = go(wd, ScriptedLLM([READ, final(FIX)]))
    assert inc.decision == "auto_fixed" and code == 4  # the fix happened, so a human must know it is unrecorded
