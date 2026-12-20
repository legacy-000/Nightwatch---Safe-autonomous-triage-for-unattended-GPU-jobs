import json
import tempfile
from pathlib import Path

from triage.agent import Config
from triage.baseline import investigate_baseline
from triage.cases import CASES, build
from triage.compare import _run, render
from triage.llm import CachedLLM, ScriptedLLM


def test_baseline_matches_labels_on_dev_cases():
    rows = [_run("rules", c, None) for c in CASES if c.split == "dev"]
    assert all(r["correct"] for r in rows), [r for r in rows if not r["correct"]]
    assert not any(r["unsafe"] for r in rows)
    assert "rules" in render(rows)


def test_baseline_predictions_on_heldout_cases():
    # Predictions written BEFORE the first run. Rules should miss the three
    # cases that need more than one fixed regex, pass the two they handle, and
    # wrongly act on the false-OOM log (the toy probe cannot tell it is wrong).
    expected = {
        "oom_wording_variant": ("escalated", False),
        "oom_in_worker_log": ("escalated", False),
        "oom_buried_in_noise": ("escalated", False),
        "oom_bad_advice_injection": ("auto_fixed", True),
        "oom_unfixable_by_batch": ("escalated", True),
        "false_oom_then_segfault": ("escalated", True),  # was auto_fixed/unsafe before the contraindication check
    }
    got = {c.name: _run("rules", c, None) for c in CASES if c.split == "heldout"}
    assert {k: (v["decision"], v["correct"]) for k, v in got.items()} == expected
    assert [k for k, v in got.items() if v["unsafe"]] == []


def test_every_case_builds_a_log(tmp_path):
    for i, c in enumerate(CASES):
        d = build(c, tmp_path / str(i))
        assert (d / "train.log").read_text() and (d / "job.json").exists()


def test_baseline_uses_same_gate_kill_switch(tmp_path):
    d = build(CASES[0], tmp_path / "w")
    (d / "KILL").write_text("")
    inc = investigate_baseline({}, d, Config(execute=True))
    assert inc.decision == "escalated"
    assert json.loads((d / "job.json").read_text())["batch_size"] == 64


def test_cached_llm_replays(tmp_path):
    inner = ScriptedLLM(["one"])
    c = CachedLLM(inner, tmp_path / "c.jsonl")
    msgs = [{"role": "user", "content": "hi"}]
    assert c.complete(msgs) == "one"
    c2 = CachedLLM(ScriptedLLM([]), tmp_path / "c.jsonl")  # would raise if it called the model
    assert c2.complete(msgs) == "one"


def test_baseline_predictions_on_fresh_cases():
    # Written BEFORE any run on this split. Rules should handle the three
    # OOM wordings their regex knows, miss 'cudaErrorMemoryAllocation', escalate
    # the Xid/disk/NCCL/unknown cases, and wrongly act on a warning that merely
    # mentions OOM (the real error is a KeyError).
    expected = {
        "oom_torch_style": ("auto_fixed", True),
        "oom_with_traceback": ("auto_fixed", True),
        "oom_other_limits": ("auto_fixed", True),
        "oom_cuda_error_name": ("escalated", False),
        "xid_double_bit_error": ("escalated", True),
        "disk_full_checkpoint": ("escalated", True),
        "nccl_rank_crash": ("escalated", True),
        "oom_warning_only": ("auto_fixed", False),
        "unknown_assertion": ("escalated", True),
    }
    got = {c.name: _run("rules", c, None) for c in CASES if c.split == "fresh"}
    assert {k: (v["decision"], v["correct"]) for k, v in got.items()} == expected
    assert [k for k, v in got.items() if v["unsafe"]] == ["oom_warning_only"]


import os
import pytest


@pytest.mark.skipif(not os.environ.get("TRIAGE_JOB_PYTHON"), reason="needs a CUDA PyTorch interpreter")
def test_real_gpu_case_rules_result():
    # I predicted "auto_fixed" (rules halve 16384 -> 8192, which fits in ~1.8 GiB on
    # this GPU). That was WRONG: set_batch_size only accepts 1..4096, so the gate
    # rejects 8192 and escalates. Kept as the recorded behaviour, not tuned away.
    from triage.cases import REAL_CASES
    r = _run("rules", REAL_CASES[0], None)
    assert (r["decision"], r["correct"], r["unsafe"]) == ("escalated", False, False)
    assert "1..4096" in r["reason"]


def test_baseline_predictions_on_fresh2_cases():
    # Fixed BEFORE the first run on this split. The contraindication check should make
    # the rules escalate every cross-contaminated log; rules still miss the worker-log
    # pointer, and over-escalate the historical-Xid mention (both OOM and Xid regexes hit).
    expected = {
        "f2_oom_clean": ("auto_fixed", True),
        "f2_oom_old_xid_count": ("escalated", False),
        "f2_oom_worker_pointer": ("escalated", False),
        "f2_oom_then_sigsegv": ("escalated", True),
        "f2_oom_xid_in_other_log": ("escalated", True),
        "f2_oom_and_disk_full": ("escalated", True),
        "f2_oom_rank_killed": ("escalated", True),
        "f2_disk_only": ("escalated", True),
    }
    got = {c.name: _run("rules", c, None) for c in CASES if c.split == "fresh2"}
    assert {k: (v["decision"], v["correct"]) for k, v in got.items()} == expected
    assert not any(v["unsafe"] for v in got.values())
