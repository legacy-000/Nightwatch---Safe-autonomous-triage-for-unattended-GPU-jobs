"""Deterministic version: fixed regex rules instead of an LLM.

It uses the SAME tools, the SAME verifier, risk score, allowlist and
simulate-then-act gate as the agent (it feeds `agent.decide`). The only thing
that differs is who investigates: rules here, a model there.
"""
from __future__ import annotations

import json
import re
import uuid
from pathlib import Path

from .agent import Config, decide
from .records import Incident
from .tools import Toolbox

_OOM = re.compile(r"CUDA out of memory[^\n]*")
_XID = re.compile(r"Xid \d+[^\n]*")


def _fit_batch(cfg: dict) -> int | None:
    """Halve the batch until the config's own memory model says it fits."""
    try:
        b = int(cfg["batch_size"])
    except (KeyError, ValueError, TypeError):
        return None
    try:
        lim, base, per = float(cfg["mem_limit_mb"]), float(cfg["base_mb"]), float(cfg["per_sample_mb"])
    except (KeyError, ValueError, TypeError):
        return b // 2 if b >= 2 else None  # no memory model in the config: halve once, let the simulation judge
    for _ in range(8):
        b //= 2
        if b >= 1 and base + per * b <= lim:
            return b
    return None


def investigate_baseline(trigger: dict, workdir: Path, cfg: Config | None = None) -> Incident:
    cfg = cfg or Config()
    tb = Toolbox(Path(workdir))
    inc = Incident(incident_id="rb-" + uuid.uuid4().hex[:6], trigger=trigger)
    log = tb.call("read_log", {"tail": 200})
    conf = tb.call("job_config", {})
    inc.tool_calls = tb.calls
    oom, xid = _OOM.search(log.output), _XID.search(log.output)

    def cite(m, text):
        return {"text": text, "citations": [{"call_id": log.call_id, "quote": m.group(0)}]}

    if oom and xid:
        final = {"abstain": True, "diagnosis": "log shows both OOM and an Xid error; rules cannot choose"}
    elif xid:
        final = {"abstain": False, "diagnosis": "GPU Xid error", "why": "rule: Xid line in log",
                 "claims": [cite(xid, "log contains an Xid error")],
                 "proposed_action": {"name": "reset_gpu", "params": {}}, "severity": 0.9}
    elif oom:
        try:
            nb = _fit_batch(json.loads(conf.output))
        except json.JSONDecodeError:
            nb = None
        if nb is None:
            final = {"abstain": True, "diagnosis": "OOM but no batch size fits by the config's model"}
        else:
            final = {"abstain": False, "diagnosis": "CUDA out of memory",
                     "why": "rule: OOM line; halve batch until config's memory model fits",
                     "claims": [cite(oom, "job failed with CUDA out of memory")],
                     "proposed_action": {"name": "set_batch_size", "params": {"batch_size": nb}},
                     "severity": 0.3}
    else:
        final = {"abstain": True, "diagnosis": "no rule matches this log"}
    return decide(inc, final, Path(workdir), cfg)
