"""Turn watchdog output (check_v61.sh style lines) into a trigger dict.

Only the line shapes seen in that script are recognised; anything else is kept
as raw text. This is a convenience parser, not a spec of the watchdog.
"""
from __future__ import annotations

import re

_PATTERNS = {
    "issue_log": re.compile(r"ISSUE in:\s*(\S+)"),
    "stalled": re.compile(r"STALLED"),
    "slow": re.compile(r"SLOW"),
    "no_chain": re.compile(r"chains alive:\s*NONE"),
}


def parse_alert(text: str) -> dict:
    out: dict = {"raw": text[-1500:]}
    for key, rx in _PATTERNS.items():
        m = rx.search(text)
        if m:
            out[key] = m.group(1) if m.groups() else True
    return out
