"""Read-only report of stale or orphaned cloud VMs, with a cost estimate. It reports; it never stops anything.

AWS only, through the `aws` CLI with whatever credentials it is already configured with (use a read-only
role; this module never creates or stores credentials). Exactly two AWS calls are ever made, enforced in
code by ALLOWED:  ec2 describe-instances  and  cloudwatch get-metric-statistics.

Findings per running instance:
  orphaned  no tag from `required_tags` (nobody claimed it, so nobody will notice it)
  stale     running at least `min_age_hours` AND over the last `window_hours` its max CPU stayed under
            `cpu_max_pct` AND network traffic stayed under `net_max_bytes`
Instances tagged `triage:keep=true` are never reported.

Honest limits: GPU utilisation is not in the default EC2 metrics, so a GPU instance that trains with low CPU
and little network can be flagged wrongly (hence "candidate", and never any automatic stop). No CloudWatch
datapoints means UNKNOWN, which is not reported as stale. If the AWS call itself fails (no credentials,
expired session), that is reported as "cloud check could not run": not being able to look is not "all fine".

Cost: only from a rates file you supply ({"g5.xlarge": 1.006, ...} in USD per hour). No rate = "unknown",
never a guess. The figure is an estimate (hours running x your rate), not a bill.
"""
from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .checks import Finding

ALLOWED = {("ec2", "describe-instances"), ("cloudwatch", "get-metric-statistics")}


@dataclass
class CloudConfig:
    regions: list[str] = field(default_factory=lambda: ["us-east-1"])
    required_tags: tuple = ("Owner", "owner", "Project", "project")
    min_age_hours: float = 24.0
    window_hours: float = 24.0
    cpu_max_pct: float = 5.0
    net_max_bytes: float = 100e6
    rates: dict = field(default_factory=dict)  # instance type -> USD per hour
    repeat_after: float = 24 * 3600.0  # re-report a still-flagged instance this often


def aws_runner(args: list[str]) -> dict:
    """Run one allowlisted read-only aws CLI call and return its parsed JSON. Raises on anything else."""
    if len(args) < 2 or (args[0], args[1]) not in ALLOWED:
        raise PermissionError(f"refusing non-allowlisted aws call: {args[:2]}")
    r = subprocess.run(["aws", *args, "--output", "json"], capture_output=True, text=True, timeout=60,
                       stdin=subprocess.DEVNULL)
    if r.returncode != 0:
        raise RuntimeError("aws cli failed: " + r.stderr.strip().splitlines()[-1][:200] if r.stderr.strip() else "aws cli failed")
    return json.loads(r.stdout or "{}")


def _checked(runner):
    def run(args):
        if len(args) < 2 or (args[0], args[1]) not in ALLOWED:
            raise PermissionError(f"refusing non-allowlisted aws call: {args[:2]}")
        return runner(args)
    return run


def _tags(inst: dict) -> dict:
    return {t.get("Key"): t.get("Value") for t in inst.get("Tags", []) if isinstance(t, dict)}


def _launch(inst: dict) -> datetime | None:
    v = inst.get("LaunchTime")
    try:
        d = datetime.fromisoformat(str(v).replace("Z", "+00:00"))
        return d if d.tzinfo else d.replace(tzinfo=timezone.utc)
    except Exception:
        return None


def _metric(run, region: str, iid: str, name: str, stat: str, end: datetime, window_h: float) -> list[float]:
    d = run(["cloudwatch", "get-metric-statistics", "--region", region, "--namespace", "AWS/EC2",
             "--metric-name", name, "--dimensions", f"Name=InstanceId,Value={iid}",
             "--start-time", (end - timedelta(hours=window_h)).strftime("%Y-%m-%dT%H:%M:%SZ"),
             "--end-time", end.strftime("%Y-%m-%dT%H:%M:%SZ"), "--period", "3600", "--statistics", stat])
    return [float(p[stat]) for p in d.get("Datapoints", []) if isinstance(p, dict) and stat in p]


def money(inst_type: str, hours: float, rates: dict) -> str:
    rate = rates.get(inst_type)
    if rate is None:
        return f"cost unknown (no rate for {inst_type} in your rates file)"
    return f"~${hours * rate:,.0f} so far, ~${rate * 730:,.0f}/month at ${rate}/h (estimate from your rates, not a bill)"


def scan(cfg: CloudConfig, now: datetime, runner=aws_runner) -> list[Finding]:
    """One pass over all regions. Never raises; failure to look becomes a finding."""
    run = _checked(runner)
    out: list[Finding] = []
    for region in cfg.regions:
        try:
            data = run(["ec2", "describe-instances", "--region", region,
                        "--filters", "Name=instance-state-name,Values=running"])
        except Exception as e:
            out.append(Finding("cloud_unreachable", f"{region}:{type(e).__name__}",
                               f"cloud check could not run in {region} ({type(e).__name__}: {str(e)[:120]}). "
                               "Not being able to look is not the same as nothing wrong."))
            continue
        for res in data.get("Reservations", []):
            for inst in res.get("Instances", []):
                try:
                    out += _inspect(run, cfg, region, inst, now)
                except Exception as e:  # one odd instance or metric call must not hide the others
                    out.append(Finding("cloud_unreachable", f"{region}:{inst.get('InstanceId')}:{type(e).__name__}",
                                       f"could not assess {inst.get('InstanceId')}: {type(e).__name__}"))
    return out


def _inspect(run, cfg: CloudConfig, region: str, inst: dict, now: datetime) -> list[Finding]:
    iid, itype, tags = inst.get("InstanceId", "?"), inst.get("InstanceType", "?"), _tags(inst)
    if str(tags.get("triage:keep", "")).lower() == "true":
        return []
    launched = _launch(inst)
    hours = (now - launched).total_seconds() / 3600 if launched else 0.0
    name = tags.get("Name", "(no name)")
    head = f"{iid} {itype} '{name}' in {region}, running {hours:.0f} h; {money(itype, hours, cfg.rates)}"
    found: list[Finding] = []
    if not any(k in tags for k in cfg.required_tags):
        found.append(Finding("orphaned", f"{iid}:{launched}",
                             f"ORPHAN candidate: {head}. It has none of the tags {list(cfg.required_tags)}, so no "
                             "owner is recorded. Nothing was stopped."))
    if launched and hours >= cfg.min_age_hours:
        cpu = _metric(run, region, iid, "CPUUtilization", "Maximum", now, cfg.window_hours)
        net = _metric(run, region, iid, "NetworkIn", "Sum", now, cfg.window_hours) + \
            _metric(run, region, iid, "NetworkOut", "Sum", now, cfg.window_hours)
        if cpu and max(cpu) < cfg.cpu_max_pct and sum(net) < cfg.net_max_bytes:
            found.append(Finding("stale", f"{iid}:{launched}",
                                 f"STALE candidate: {head}. Over the last {cfg.window_hours:.0f} h max CPU was "
                                 f"{max(cpu):.1f}% and network {sum(net) / 1e6:.1f} MB. GPU use is not visible here; "
                                 "check before assuming it is unused. Nothing was stopped (tag triage:keep=true to silence)."))
    return found


def due(findings: list[Finding], state_path: Path, t: float, repeat_after: float) -> list[Finding]:
    """Findings not yet reported, or last reported at least repeat_after seconds ago. Updates the state file."""
    try:
        st = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        st = {}
    fresh = []
    for f in findings:
        k = f"{f.kind}|{f.key}"
        if t - st.get(k, -1e18) >= repeat_after:
            fresh.append(f)
            st[k] = t
    keep = {f"{f.kind}|{f.key}" for f in findings}
    st = {k: v for k, v in st.items() if k in keep}  # an instance that went away stops being tracked
    try:
        state_path.write_text(json.dumps(st), encoding="utf-8")
    except OSError:
        pass
    return fresh


def load_rates(path: str | None) -> dict:
    if not path:
        return {}
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return {str(k): float(v) for k, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}


def now_utc() -> datetime:
    return datetime.fromtimestamp(time.time(), tz=timezone.utc)
