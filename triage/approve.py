"""Apply a fix that Nightwatch simulated but did not apply because its risk was too high.

    python -m triage.approve --workdir <job folder> --incident <id>

The human is the one deciding here, so this does not re-run the model. It re-checks
everything code can check, because the world (and the files) may have changed since:
  * the incident file is the one the audit log recorded (hash match), so an edited file
    cannot smuggle in different parameters;
  * the incident has not been approved before;
  * no kill switch; the action is still allowlisted and its parameters valid;
  * no contradicting evidence in the logs now, and the action's code guard still passes;
  * a fresh simulation passes.
Then it applies the fix with a backup and probe (rolled back on failure) and records the
outcome in the audit log. Exit 0 = applied, 1 = refused or failed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import actions, audit, unattended


def _audit_entries(path: Path) -> list[dict]:
    out = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    except OSError:
        pass
    return out


def check(workdir: Path, incident_id: str, audit_path: Path) -> tuple[dict | None, str | None]:
    """(approval, None) if it may be applied, else (None, reason)."""
    if not all(c.isalnum() for c in incident_id):
        return None, "incident id must be letters and digits"
    f = workdir / "incidents" / f"{incident_id}.json"
    if not f.is_file():
        return None, f"no incident file {f.name} in {workdir / 'incidents'}"
    entries = [e for e in _audit_entries(audit_path) if e.get("incident") == incident_id]
    recorded = [e for e in entries if e.get("file") == f.name]
    if not recorded:
        return None, "the audit log has no record of this incident"
    if recorded[0].get("file_sha256") != audit.file_sha(f):
        return None, "the incident file changed after it was recorded in the audit log"
    if any(str(e.get("decision", "")).startswith("approved") for e in entries):
        return None, "this incident was already approved"
    try:
        appr = json.loads(f.read_text(encoding="utf-8")).get("approval")
    except (OSError, json.JSONDecodeError):
        return None, "incident file is unreadable"
    if not isinstance(appr, dict):
        return None, "this incident has no fix waiting for approval"
    if (workdir / "KILL").exists():
        return None, "kill switch present"
    spec = actions.REGISTRY.get(appr.get("action"))
    if spec is None or not spec.allowlisted:
        return None, f"action {appr.get('action')!r} is not allowlisted"
    params = appr.get("params")
    if not isinstance(params, dict) or (err := spec.validate(params)):
        return None, "invalid parameters"
    if hit := actions.contraindication(workdir, spec):
        return None, f"contradicting evidence now in {hit[0]}: {hit[1]!r}"
    if spec.guard and (why := spec.guard(workdir, params)):
        return None, f"safety guard refused: {why}"
    return appr, None


def approve(workdir: Path, incident_id: str, audit_path: Path | None = None, now=time.time) -> tuple[int, str]:
    workdir = Path(workdir)
    audit_path = Path(audit_path) if audit_path else workdir / "audit.jsonl"
    if not unattended._acquire(workdir, unattended.Settings().lock_ttl, now()):
        return 1, "another triage run holds this workdir; try again shortly"
    try:
        appr, why = check(workdir, incident_id, audit_path)
        if appr is None:
            return 1, f"refused: {why}"
        sim = actions.simulate(workdir, appr["action"], appr["params"])
        if not sim["ok"]:
            audit.append(audit_path, incident_id, "approved_not_applied_simulation_failed")
            return 1, "refused: the fix no longer passes simulation; nothing was changed"
        res = actions.execute(workdir, appr["action"], appr["params"])
        decision = "approved_and_applied" if res["ok"] else "approved_apply_failed_rolled_back"
        head = audit.append(audit_path, incident_id, decision)
        if not res["ok"]:
            return 1, f"applied but the post-fix probe failed, so it was rolled back (audit head {head[:12]})"
        return 0, (f"applied {appr['action']} {json.dumps(appr['params'])}; backup kept; "
                   f"{actions.ROLLBACK_NOTE} (audit head {head[:12]})")
    finally:
        unattended._release(workdir)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--incident", required=True)
    ap.add_argument("--audit", help="audit log (default: <workdir>/audit.jsonl)")
    ap.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    a = ap.parse_args()
    wd = Path(a.workdir)
    appr, why = check(wd, a.incident, Path(a.audit) if a.audit else wd / "audit.jsonl")
    if appr is None:
        print(f"refused: {why}")
        return 1
    print(f"Incident {a.incident}: apply {appr['action']} {json.dumps(appr['params'])} "
          f"(risk {appr.get('risk')}) to {wd}?")
    if not a.yes:
        try:
            if input("Type 'apply' to confirm: ").strip() != "apply":
                print("not applied")
                return 1
        except EOFError:
            print("not applied (no confirmation)")
            return 1
    code, msg = approve(wd, a.incident, Path(a.audit) if a.audit else None)
    print(msg)
    return code


if __name__ == "__main__":
    sys.exit(main())
