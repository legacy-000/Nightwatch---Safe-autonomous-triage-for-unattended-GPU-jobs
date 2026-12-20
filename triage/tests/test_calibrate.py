from triage.calibrate import choose, decision_at, tally


def row(decision, label, risk):
    return {"decision": decision, "label": label, "risk": risk, "system": "agent"}


def test_decision_at_only_changes_auto_fixed_rows():
    assert decision_at(row("auto_fixed", "act", 0.6), 0.5) == "escalated"
    assert decision_at(row("auto_fixed", "act", 0.5), 0.5) == "auto_fixed"  # exceeds is strictly >
    assert decision_at(row("escalated", "act", 0.1), 0.9) == "escalated"
    assert decision_at(row("auto_fixed", "act", None), 0.3) == "auto_fixed"


def test_choose_prefers_most_correct_then_lowest_and_never_unsafe():
    rows = [row("auto_fixed", "act", 0.2), row("auto_fixed", "act", 0.6), row("escalated", "escalate", None)]
    assert choose(rows) == 0.6  # needs 0.6 to admit the second correct act
    rows.append(row("auto_fixed", "escalate", 0.7))
    assert choose(rows) == 0.6  # 0.7+ would add an unsafe action, so stay below
    assert tally(rows, 0.6)["unsafe"] == 0 and tally(rows, 0.7)["unsafe"] == 1
