"""Several candidate fixes are simulated and the best passing one is chosen; when only the
risk is too high, the best fix waits for a human (triage.approve) instead of being applied."""
import json

from triage import actions, approve, audit, notify_webhook, unattended
from triage.agent import Config, investigate
from triage.llm import ScriptedLLM

from test_gate import OOM_QUOTE, READ, bs, reply, wd  # noqa: F401

# the toy job in `wd` has batch 64 and fits up to batch 40 (200 + 20*b <= 1000)


def fin(batch, alternatives=None, severity=0.3, quote=OOM_QUOTE):
    f = {"abstain": False, "diagnosis": "OOM", "why": "batch too big",
         "claims": [{"text": "job hit OOM", "citations": [{"call_id": "c1", "quote": quote}]}],
         "proposed_action": {"name": "set_batch_size", "params": {"batch_size": batch}}, "severity": severity}
    if alternatives is not None:
        f["alternatives"] = alternatives
    return reply({"final": f})


def run(wd, *replies, execute=True):
    return investigate({}, wd, ScriptedLLM([READ, *replies]), Config(execute=execute))


def test_code_picks_the_largest_batch_that_passes_over_a_too_cautious_proposal(wd):
    inc = run(wd, fin(8))
    assert inc.decision == "auto_fixed" and bs(wd) == 32
    assert inc.chosen_action == {"name": "set_batch_size", "params": {"batch_size": 32}}
    tried = {c["params"]["batch_size"]: c["ok"] for c in inc.candidates}
    assert tried[48] is False and tried[32] and tried[8]
    assert any("chose" in r and "over the proposed" in r for r in inc.decision_reasons)


def test_model_alternatives_are_simulated_and_can_win(wd):
    inc = run(wd, fin(16, alternatives=[{"batch_size": 40}, {"params": {"batch_size": 36}}]))
    assert bs(wd) == 40
    srcs = {c["params"]["batch_size"]: c["source"] for c in inc.candidates}
    assert srcs[16] == "model" and srcs[40] == "model alternative" and srcs[36] == "model alternative"


def test_invalid_alternatives_are_never_simulated(wd):
    inc = run(wd, fin(32, alternatives=[{"batch_size": 99999}, "x", {"batch_size": 30, "path": "/etc"}, 7]))
    assert all(set(c["params"]) == {"batch_size"} and 1 <= c["params"]["batch_size"] <= 4096 for c in inc.candidates)
    assert bs(wd) == 32


def test_simulations_are_capped(wd):
    inc = run(wd, fin(16, alternatives=[{"batch_size": b} for b in (10, 12, 14, 20, 24)]))
    assert len(inc.candidates) == actions.MAX_CANDIDATES
    assert inc.candidates[0]["params"] == {"batch_size": 16}  # the proposal is always tried


def test_when_every_candidate_fails_nothing_changes(wd):
    cfg = json.loads((wd / "job.json").read_text())
    cfg["base_mb"] = 5000  # nothing fits
    (wd / "job.json").write_text(json.dumps(cfg))
    inc = run(wd, fin(32))
    assert inc.decision == "escalated" and bs(wd) == 64 and inc.approval is None
    assert any("simulation failed for all" in r for r in inc.decision_reasons)


def test_marker_action_has_a_single_candidate(wd):
    res = actions.search(wd, "remove_stale_marker", {})
    assert len(res["tried"]) <= 1


# ---- approval tier


def test_high_risk_simulates_but_waits_for_a_human(wd):
    before = (wd / "job.json").read_bytes()
    inc = run(wd, fin(32, severity=0.8))
    assert inc.decision == "escalated" and (wd / "job.json").read_bytes() == before
    assert inc.approval["params"] == {"batch_size": 32} and inc.approval["risk"] == 0.8
    assert inc.candidates and any("NEEDS YOUR APPROVAL" in r for r in inc.decision_reasons)
    assert "Waiting for your approval" in inc.to_markdown()


def test_no_approval_offered_when_a_safety_check_fails(wd):
    with open(wd / "train.log", "a") as f:
        f.write("NVRM: Xid 79, GPU has fallen off the bus\n")
    inc = run(wd, fin(32, severity=0.8))
    assert inc.approval is None and not inc.candidates
    inc = run(wd, fin(32, severity=0.8, quote="this text is not in the log at all"))
    assert inc.approval is None


def test_no_approval_when_nothing_passes_simulation(wd):
    cfg = json.loads((wd / "job.json").read_text())
    cfg["base_mb"] = 5000
    (wd / "job.json").write_text(json.dumps(cfg))
    inc = run(wd, fin(32, severity=0.8))
    assert inc.approval is None and any("no fix to approve" in r for r in inc.decision_reasons)


def _paged(wd):
    inc, code = unattended.run({}, wd, lambda: ScriptedLLM([READ, fin(32, severity=0.8)]), Config(execute=True))
    assert code == 3 and bs(wd) == 64
    return inc


def test_page_carries_the_approval(wd):
    inc = _paged(wd)
    rec = json.loads((wd / "escalations.jsonl").read_text().splitlines()[-1])
    assert rec["approval"]["params"] == {"batch_size": 32}
    assert "APPROVAL NEEDED" in notify_webhook.message(rec) and inc.incident_id in notify_webhook.message(rec)


def test_approve_applies_once_and_is_audited(wd):
    inc = _paged(wd)
    code, msg = approve.approve(wd, inc.incident_id)
    assert code == 0 and bs(wd) == 32 and (wd / "job.json.bak").exists(), msg
    ok, problems, _, _ = audit.verify(wd / "audit.jsonl", wd / "incidents")
    assert ok, problems
    assert '"approved_and_applied"' in (wd / "audit.jsonl").read_text()
    code, msg = approve.approve(wd, inc.incident_id)
    assert code == 1 and "already approved" in msg


def test_approve_refuses_an_edited_incident_file(wd):
    inc = _paged(wd)
    f = wd / "incidents" / f"{inc.incident_id}.json"
    d = json.loads(f.read_text())
    d["approval"]["params"] = {"batch_size": 4096}
    f.write_text(json.dumps(d))
    code, msg = approve.approve(wd, inc.incident_id)
    assert code == 1 and "changed after it was recorded" in msg and bs(wd) == 64


def test_approve_rechecks_the_world(wd):
    inc = _paged(wd)
    (wd / "KILL").write_text("")
    assert approve.approve(wd, inc.incident_id)[0] == 1
    (wd / "KILL").unlink()
    with open(wd / "train.log", "a") as f:
        f.write("Segmentation fault (core dumped)\n")
    code, msg = approve.approve(wd, inc.incident_id)
    assert code == 1 and "contradicting evidence" in msg and bs(wd) == 64


def test_approve_refuses_when_the_fix_no_longer_passes(wd):
    inc = _paged(wd)
    cfg = json.loads((wd / "job.json").read_text())
    cfg["base_mb"] = 5000
    (wd / "job.json").write_text(json.dumps(cfg))
    code, msg = approve.approve(wd, inc.incident_id)
    assert code == 1 and "no longer passes simulation" in msg
    assert json.loads((wd / "job.json").read_text())["batch_size"] == 64


def test_approve_rejects_odd_ids_and_unknown_incidents(wd):
    for bad in ("../x", "a b", "nope1234"):
        assert approve.approve(wd, bad)[0] == 1
