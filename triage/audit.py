r"""Tamper-evident record of what the system decided.

Each line of audit.jsonl commits to the previous one:
    hash = sha256(prev_hash + canonical_json(entry without hash))
and records the sha256 of the incident file it describes. Editing any line, deleting one, inserting one,
reordering, truncating the middle, or editing an incident file afterwards makes `verify` fail.

  python -m triage.audit verify audit.jsonl [--root DIR] [--expect-head HASH]    exit 0 ok, 5 tampered

Honest limits: this is tamper-EVIDENT, not tamper-proof. Someone who can rewrite the whole file and every
incident file can recompute a perfect new chain. Two things reduce that: (1) the current head hash is sent
with every escalation notification, so an independent copy (Slack, email) exists outside this machine, and
`--expect-head` checks the file against it; (2) deleting the TAIL of the file is only detectable against such
an outside copy of the head. Without one, a truncated-at-the-end log still verifies.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

GENESIS = "0" * 64


def _canon(d: dict) -> str:
    return json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _hash(prev: str, entry: dict) -> str:
    return hashlib.sha256((prev + _canon(entry)).encode("utf-8")).hexdigest()


def file_sha(path: Path | None) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None
    except OSError:
        return None


class _Lock:
    """Cross-process append lock (the watcher and a CLI run may append at the same moment)."""

    def __init__(self, path: Path, wait: float = 10.0, stale: float = 60.0):
        self.p, self.wait, self.stale = Path(str(path) + ".lock"), wait, stale

    def __enter__(self):
        end = time.time() + self.wait
        while True:
            try:
                os.close(os.open(self.p, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                return self
            except (FileExistsError, PermissionError):
                # Windows reports PermissionError (not FileExistsError) while another thread is deleting the file
                try:
                    if time.time() - self.p.stat().st_mtime > self.stale:
                        self.p.unlink()
                        continue
                except OSError:
                    pass
                if time.time() > end:
                    raise TimeoutError("audit log is locked")
                time.sleep(0.02)

    def __exit__(self, *a):
        try:
            self.p.unlink()
        except OSError:
            pass


def _last(path: Path) -> tuple[int, str]:
    """(next seq, previous hash) from the last complete line."""
    if not path.exists():
        return 0, GENESIS
    last = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            last = line
    if last is None:
        return 0, GENESIS
    d = json.loads(last)
    return int(d["seq"]) + 1, str(d["hash"])


def append(path: Path, incident_id: str, decision: str, incident_file: Path | None = None, now=time.time) -> str:
    """Add one entry and return the new head hash. Raises if the log cannot be extended."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _Lock(path):
        seq, prev = _last(path)
        entry = {"seq": seq, "t": round(now(), 3), "incident": incident_id, "decision": decision,
                 "file": incident_file.name if incident_file else None, "file_sha256": file_sha(incident_file),
                 "prev": prev}
        entry["hash"] = _hash(prev, entry)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
    return entry["hash"]


def head(path: Path) -> str:
    try:
        return _last(Path(path))[1]
    except Exception:
        return GENESIS


def verify(path: Path, root: Path | None = None, expect_head: str | None = None) -> tuple[bool, list[str], str, int]:
    """(ok, problems, head, entries). `root` = folder holding the incident files named in the entries."""
    path, problems, prev, n = Path(path), [], GENESIS, 0
    if not path.exists():
        return False, ["audit file is missing"], GENESIS, 0
    lines = path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if not line.strip():
            problems.append(f"line {i + 1}: blank line")
            continue
        try:
            e = json.loads(line)
            claimed = e.pop("hash")
        except Exception:
            problems.append(f"line {i + 1}: unreadable or truncated entry")
            continue
        if e.get("seq") != n:
            problems.append(f"line {i + 1}: sequence is {e.get('seq')}, expected {n} (entry deleted, inserted or reordered)")
        if e.get("prev") != prev:
            problems.append(f"line {i + 1}: does not follow the previous entry (chain broken)")
        if _hash(str(e.get("prev")), e) != claimed:
            problems.append(f"line {i + 1}: contents do not match their hash (entry edited)")
        if root is not None and e.get("file"):
            actual = file_sha(Path(root) / e["file"])
            if actual is None:
                problems.append(f"line {i + 1}: incident file {e['file']} is missing")
            elif actual != e.get("file_sha256"):
                problems.append(f"line {i + 1}: incident file {e['file']} was changed after it was recorded")
        prev, n = claimed, n + 1
    if expect_head and prev != expect_head:
        problems.append("head does not match the expected head (entries removed from the end, or a different log)")
    return not problems, problems, prev, n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["verify", "head"])
    ap.add_argument("file")
    ap.add_argument("--root")
    ap.add_argument("--expect-head")
    a = ap.parse_args()
    if a.cmd == "head":
        print(head(Path(a.file)))
        return 0
    ok, problems, h, n = verify(Path(a.file), Path(a.root) if a.root else None, a.expect_head)
    print(f"{'OK' if ok else 'TAMPERED'}: {n} entries, head {h}")
    for p in problems:
        print(" -", p)
    return 0 if ok else 5


if __name__ == "__main__":
    raise SystemExit(main())
