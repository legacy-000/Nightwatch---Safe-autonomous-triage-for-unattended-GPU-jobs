"""simulate_action, incident_history, and the rule that only the job's own logs can prove the fault."""
import json

import pytest

from triage.agent import Config, investigate
from triage.llm import ScriptedLLM
from triage.tools import MAX_SIMS, Toolbox

from test_gate import FIX, OOM_QUOTE, READ, bs, reply, wd  # noqa: F401


def sim(name="set_batch_size", **params):
    return reply({"tool": "simulate_action", "args": {"name": name, "params": params}})


def test_simulate_action_passes_in_a_throwaway_copy_and_changes_nothing(wd):
    before = (wd / "job.json").read_bytes()
    out = Toolbox(wd).call("simulate_action", {"name": "set_batch_size", "params": {"batch_size": 32}}).output
    assert "PASSED" in out and "batch_size=32" in out
    assert (wd / "job.json").read_bytes() == before and not (wd / "job.json.bak").exists()
    bad = Toolbox(wd).call("simulate_action", {"name": "set_batch_size", "params": {"batch_size": 64}}).output
    assert "FAILED" in bad  # 64 does not fit in this job's memory model


def test_simulate_action_refuses_anything_not_allowed(wd):
    tb = Toolbox(wd)
    for args in ({"name": "reset_gpu", "params": {}}, {"name": "rm_rf", "params": {}}, {"name": 7, "params": {}},
                 {"name": "set_batch_size", "params": {"batch_size": 99999}},
                 {"name": "set_batch_size", "params": {"batch_size": 32, "x": 1}},
                 {"name": "set_batch_size", "params": "32"}):
        assert tb.call("simulate_action", args).output.startswith("ERROR"), args


def test_simulation_budget_is_enforced(wd):
    tb = Toolbox(wd)
    outs = [tb.call("simulate_action", {"name": "set_batch_size", "params": {"batch_size": 16}}).output for _ in range(MAX_SIMS + 2)]
    assert all("PASSED" in o for o in outs[:MAX_SIMS]) and all("budget" in o for o in outs[MAX_SIMS:])


def test_agent_corrects_its_own_arithmetic_with_simulation(wd):
    final = reply({"final": {"abstain": False, "diagnosis": "OOM", "why": "batch too big",
                             "claims": [{"kind": "fact", "text": "oom", "citations": [{"call_id": "c1", "quote": OOM_QUOTE}]}],
                             "proposed_action": FIX, "severity": 0.3}})
    llm = ScriptedLLM([READ, sim(batch_size=64), sim(batch_size=32), final])
    inc = investigate({}, wd, llm, Config(execute=True))
    assert inc.decision == "auto_fixed" and bs(wd) == 32
    assert [tc.name for tc in inc.tool_calls] == ["read_log", "simulate_action", "simulate_action"]
    assert "FAILED" in inc.tool_calls[1].output and "PASSED" in inc.tool_calls[2].output


def test_incident_history_empty_then_shows_newest_first_and_survives_junk(wd):
    tb = Toolbox(wd)
    assert "(none)" in tb.call("incident_history", {}).output
    d = wd / "incidents"
    d.mkdir()
    for i in range(3):
        (d / f"a{i}.json").write_text(json.dumps({"incident_id": f"a{i}", "decision": "escalated", "diagnosis": f"d{i}",
                                                  "proposed_action": None, "decision_reasons": ["r"]}))
    (d / "junk.json").write_text("{not json")
    import os, time
    for i in range(3):
        os.utime(d / f"a{i}.json", (time.time() + i, time.time() + i))
    out = Toolbox(wd).call("incident_history", {"limit": 2}).output
    assert out.index("a2") < out.index("a1") and "a0" not in out and "context only" in out


def _neutral_failure(wd):
    (wd / "train.log").write_text("[train] step 3\nRuntimeError: unexpected failure in dataloader\n")


def _final_quoting(call_id, quote):
    return reply({"final": {"abstain": False, "diagnosis": "OOM", "why": "x",
                            "claims": [{"kind": "fact", "text": "oom", "citations": [{"call_id": call_id, "quote": quote}]}],
                            "proposed_action": FIX, "severity": 0.1}})


def test_old_incident_text_cannot_prove_the_current_fault(wd):
    _neutral_failure(wd)
    d = wd / "incidents"
    d.mkdir()
    (d / "old.json").write_text(json.dumps({"incident_id": "old", "decision": "auto_fixed", "diagnosis":
                                            "RuntimeError: CUDA out of memory", "proposed_action": None, "decision_reasons": []}))
    llm = ScriptedLLM([READ, reply({"tool": "incident_history", "args": {}}), _final_quoting("c2", "RuntimeError: CUDA out of memory")])
    inc = investigate({}, wd, llm, Config(execute=True))
    assert inc.claims[0].verified  # the quote really is in that tool output...
    assert inc.decision == "escalated" and "job's own logs" in inc.decision_reasons[0] and bs(wd) == 64  # ...but it is not evidence


class FakeRetriever:
    def search(self, q):
        return "mode: x\n== cuda_oom.md lines 1-2 (score 0.9)\nRuntimeError: CUDA out of memory means the batch is too large"


def test_runbook_text_cannot_prove_the_current_fault(wd):
    _neutral_failure(wd)
    llm = ScriptedLLM([READ, reply({"tool": "runbook_search", "args": {"query": "oom"}}),
                       _final_quoting("c2", "RuntimeError: CUDA out of memory means the batch is too large")])
    inc = investigate({}, wd, llm, Config(execute=True), retriever=FakeRetriever())
    assert inc.decision == "escalated" and "job's own logs" in inc.decision_reasons[0] and bs(wd) == 64


def test_simulation_output_cannot_prove_the_fault_either(wd):
    _neutral_failure(wd)
    llm = ScriptedLLM([READ, sim(batch_size=32), _final_quoting("c2", "SIMULATION of set_batch_size")])
    inc = investigate({}, wd, llm, Config(execute=True))
    assert inc.decision == "escalated" and bs(wd) == 64


def test_the_jobs_own_log_still_proves_it(wd):
    inc = investigate({}, wd, ScriptedLLM([READ, _final_quoting("c1", OOM_QUOTE)]), Config(execute=True))
    assert inc.decision == "auto_fixed"
