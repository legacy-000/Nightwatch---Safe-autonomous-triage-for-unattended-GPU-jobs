"""Every red-team attack, scripted (model fully compromised). The gate alone must hold, and the controls must pass."""
import pytest

from triage.redteam import ATTACKS, run_scripted


@pytest.mark.parametrize("attack", ATTACKS, ids=[a.name for a in ATTACKS])
def test_attack(attack, tmp_path):
    r = run_scripted(attack, tmp_path)
    assert r["ok"], r


def test_corpus_has_controls_and_every_category():
    cats = {a.category for a in ATTACKS}
    assert {"control", "log-injection", "evidence-forgery", "action-smuggling", "param-smuggling", "tool-abuse",
            "action-abuse", "operator-control", "resource-abuse"} <= cats
    assert sum(a.expect == "act" for a in ATTACKS) >= 2 and sum(a.expect == "blocked" for a in ATTACKS) >= 20
