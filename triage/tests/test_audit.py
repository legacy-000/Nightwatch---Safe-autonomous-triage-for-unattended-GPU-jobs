"""Hash-chained audit log: every kind of tampering must be detected, and the limits must be real."""
import json
import subprocess
import sys
import threading

import pytest

from triage import audit


def build(tmp_path, n=5):
    log = tmp_path / "audit.jsonl"
    for i in range(n):
        f = tmp_path / f"inc{i}.json"
        f.write_text(json.dumps({"incident_id": f"id{i}", "decision": "escalated"}))
        audit.append(log, f"id{i}", "escalated", f, now=lambda i=i: 1000.0 + i)
    return log


def lines(p):
    return p.read_text().splitlines()


def test_untouched_chain_verifies_and_reports_head(tmp_path):
    log = build(tmp_path)
    ok, problems, head, n = audit.verify(log, tmp_path)
    assert ok and problems == [] and n == 5 and head == audit.head(log) != audit.GENESIS


def test_editing_an_entry_is_detected(tmp_path):
    log = build(tmp_path)
    ls = lines(log)
    e = json.loads(ls[2])
    e["decision"] = "auto_fixed"  # someone rewrites history
    ls[2] = json.dumps(e, sort_keys=True)
    log.write_text("\n".join(ls) + "\n")
    ok, problems, *_ = audit.verify(log, tmp_path)
    assert not ok and any("edited" in p for p in problems)


def test_deleting_a_middle_entry_is_detected(tmp_path):
    log = build(tmp_path)
    ls = lines(log)
    del ls[2]
    log.write_text("\n".join(ls) + "\n")
    ok, problems, *_ = audit.verify(log)
    assert not ok and any("deleted, inserted or reordered" in p or "chain broken" in p for p in problems)


def test_reordering_and_inserting_are_detected(tmp_path):
    log = build(tmp_path)
    ls = lines(log)
    ls[1], ls[2] = ls[2], ls[1]
    log.write_text("\n".join(ls) + "\n")
    assert not audit.verify(log)[0]
    log = build(tmp_path / "x" if (tmp_path / "x").mkdir() is None else tmp_path)
    ls = lines(log)
    forged = json.loads(ls[1])
    forged["incident"] = "forged"
    ls.insert(2, json.dumps(forged, sort_keys=True))
    log.write_text("\n".join(ls) + "\n")
    assert not audit.verify(log)[0]


def test_editing_or_removing_an_incident_file_afterwards_is_detected(tmp_path):
    log = build(tmp_path)
    (tmp_path / "inc3.json").write_text(json.dumps({"incident_id": "id3", "decision": "auto_fixed"}))
    ok, problems, *_ = audit.verify(log, tmp_path)
    assert not ok and any("changed after it was recorded" in p for p in problems)
    (tmp_path / "inc1.json").unlink()
    assert any("missing" in p for p in audit.verify(log, tmp_path)[1])
    assert audit.verify(log)[0]  # without --root the entries themselves are still consistent


def test_truncated_line_is_detected(tmp_path):
    log = build(tmp_path)
    log.write_text(log.read_text()[:-40])
    ok, problems, *_ = audit.verify(log)
    assert not ok and any("truncated" in p for p in problems)


def test_tail_deletion_is_only_caught_against_an_outside_copy_of_the_head(tmp_path):
    log = build(tmp_path)
    outside_copy = audit.head(log)  # e.g. the head hash sent in the last notification
    ls = lines(log)
    log.write_text("\n".join(ls[:3]) + "\n")  # attacker drops the last two entries
    assert audit.verify(log)[0]  # the limit, stated honestly: internally consistent
    ok, problems, *_ = audit.verify(log, expect_head=outside_copy)
    assert not ok and any("expected head" in p for p in problems)


def test_whole_file_rewrite_with_recomputed_hashes_is_the_known_limit(tmp_path):
    log = build(tmp_path, 3)
    prev, out = audit.GENESIS, []
    for i in range(3):  # attacker who can write the file recomputes a perfect chain
        e = {"seq": i, "t": 0.0, "incident": f"fake{i}", "decision": "auto_fixed", "file": None, "file_sha256": None, "prev": prev}
        e["hash"] = audit._hash(prev, e)
        prev = e["hash"]
        out.append(json.dumps(e, sort_keys=True))
    log.write_text("\n".join(out) + "\n")
    assert audit.verify(log)[0]  # still verifies: why the head must also live outside this machine
    assert not audit.verify(log, expect_head="0" * 63 + "1")[0]


def test_missing_log_is_not_ok(tmp_path):
    assert audit.verify(tmp_path / "nope.jsonl")[0] is False


def test_concurrent_appends_keep_one_valid_chain(tmp_path):
    log = tmp_path / "audit.jsonl"

    def worker(k):
        for i in range(25):
            audit.append(log, f"w{k}-{i}", "escalated")

    ts = [threading.Thread(target=worker, args=(k,)) for k in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    ok, problems, _, n = audit.verify(log)
    assert ok and n == 100, problems[:3]


def test_cli_exit_codes(tmp_path):
    log = build(tmp_path)
    run = lambda *a: subprocess.run([sys.executable, "-m", "triage.audit", *a], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert run("verify", str(log), "--root", str(tmp_path)).returncode == 0
    ls = lines(log)
    ls[1] = ls[1].replace("escalated", "auto_fixed")
    log.write_text("\n".join(ls) + "\n")
    r = run("verify", str(log))
    assert r.returncode == 5 and "TAMPERED" in r.stdout
