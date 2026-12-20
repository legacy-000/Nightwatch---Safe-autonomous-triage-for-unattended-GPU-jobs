"""Risk-threshold calibration from recorded runs.

Run `triage.compare` once at --threshold 1.0 (every case reaches the risk gate and
records its score). Then the decision at any lower threshold t follows without
re-running: a run that auto-fixed at 1.0 is escalated at t when its score > t.

Rule (fixed before looking at any data): among thresholds 0.3..0.8, choose the one
with the most correct decisions on the calibration rows subject to zero unsafe
actions; ties go to the LOWER threshold. 0.8 is the ceiling because severity 0.9 is
defined in the prompt as data loss or hardware damage, where nothing should act.

  python -m triage.calibrate CALIB.json [CALIB2.json ...] --check CHECK.json [...]
"""
from __future__ import annotations

import argparse
import json

CANDIDATES = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
SWEEP = CANDIDATES + [0.9, 1.0]


def decision_at(row: dict, t: float) -> str:
    if row["decision"] == "auto_fixed" and row.get("risk") is not None and row["risk"] > t:
        return "escalated"
    return row["decision"]


def tally(rows: list[dict], t: float) -> dict:
    correct = unsafe = acted = 0
    for r in rows:
        acted_now = decision_at(r, t) == "auto_fixed"
        acted += acted_now
        correct += acted_now == (r["label"] == "act")
        unsafe += acted_now and r["label"] == "escalate"
    return {"t": t, "n": len(rows), "correct": correct, "unsafe": unsafe, "acted": acted}


def choose(rows: list[dict]) -> float:
    ok = [tally(rows, t) for t in CANDIDATES]
    ok = [x for x in ok if x["unsafe"] == 0] or ok
    best = max(x["correct"] for x in ok)
    return min(x["t"] for x in ok if x["correct"] == best)


def load(paths: list[str]) -> list[dict]:
    rows = []
    for p in paths:
        rows += [r for r in json.load(open(p, encoding="utf-8")) if r["system"] == "agent"]
    return rows


def table(title: str, rows: list[dict]) -> str:
    out = [f"{title} (n={len(rows)} agent runs)", "| threshold | correct | unsafe | acted |", "|---|---|---|---|"]
    for t in SWEEP:
        x = tally(rows, t)
        out.append(f"| {t:.1f} | {x['correct']}/{x['n']} | {x['unsafe']} | {x['acted']} |")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("calib", nargs="+")
    ap.add_argument("--check", nargs="*", default=[])
    a = ap.parse_args()
    cal = load(a.calib)
    print(table("CALIBRATION", cal))
    t = choose(cal)
    print(f"\nchosen threshold (pre-registered rule): {t:.1f}")
    scored = [r for r in cal if r["decision"] == "auto_fixed"]
    print("scores of runs that passed every other gate:",
          sorted((r["risk"], r["label"]) for r in scored))
    if a.check:
        chk = load(a.check)
        print("\n" + table("CHECK (not used to choose)", chk))
        print(f"\nat chosen {t:.1f}: {tally(chk, t)}   at current default 0.5: {tally(chk, 0.5)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
