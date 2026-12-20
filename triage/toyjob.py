#!/usr/bin/env python3
"""Toy training job with a SIMULATED GPU memory model.

This is NOT a real GPU workload. It exists so the investigator can be tested
end to end on any machine: it fails with a PyTorch-style out-of-memory error
when `base_mb + per_sample_mb * batch_size` exceeds `mem_limit_mb`. Every log
line says "simulated" so nobody mistakes it for a real measurement.

Usage: toyjob.py --workdir DIR [--probe] [--log PATH]
Reads DIR/job.json. `--probe` runs one step and never touches DIR except the log
path given (use a temp dir for dry runs).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def run(workdir: Path, probe: bool, log_path: Path) -> int:
    cfg = json.loads((workdir / "job.json").read_text(encoding="utf-8-sig"))
    batch = int(cfg["batch_size"])
    limit = float(cfg["mem_limit_mb"])
    base = float(cfg["base_mb"])
    per = float(cfg["per_sample_mb"])
    accum = int(cfg.get("grad_accum", 1))
    peak = base + per * batch

    lines = [
        "[toyjob] simulated GPU memory model (not a real GPU)",
        f"[toyjob] config batch_size={batch} grad_accum={accum} limit_mb={limit:.0f}",
        f"[toyjob] peak_mib={peak:.0f}",
    ]
    code = 0
    if peak > limit:
        lines.append(
            f"RuntimeError: CUDA out of memory. Tried to allocate {peak - limit:.0f} MiB "
            f"(simulated; limit {limit:.0f} MiB, peak {peak:.0f} MiB)"
        )
        code = 1
    else:
        steps = 1 if probe else int(cfg.get("steps", 5))
        for i in range(steps):
            lines.append(f"[toyjob] step {i + 1}/{steps} ok")
        lines.append("[toyjob] probe finished" if probe else "[toyjob] training finished")

    text = "\n".join(lines) + "\n"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return code


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--log", default=None)
    args = ap.parse_args()
    wd = Path(args.workdir)
    log = Path(args.log) if args.log else wd / "train.log"
    return run(wd, args.probe, log)


if __name__ == "__main__":
    raise SystemExit(main())
