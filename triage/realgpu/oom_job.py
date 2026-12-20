#!/usr/bin/env python3
"""Real GPU job: one training-like step on the CUDA device at job.json's batch_size.

Needs PyTorch with CUDA (run it with the interpreter in TRIAGE_JOB_PYTHON).
The process is capped to `gpu_fraction` of device memory (default 0.5) so a
failure cannot starve the desktop. On a genuine torch.cuda.OutOfMemoryError it
prints the real PyTorch message and exits 1. Nothing here is simulated.

Usage: oom_job.py --workdir DIR [--probe] [--log PATH]
"""
import argparse
import json
import sys
import traceback
from pathlib import Path


def main() -> int:
    for s in (sys.stdout, sys.stderr):  # tracebacks can hold non-ASCII paths; never crash on print
        s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--log", default=None)
    a = ap.parse_args()
    wd = Path(a.workdir)
    log = Path(a.log) if a.log else wd / "train.log"
    cfg = json.loads((wd / "job.json").read_text(encoding="utf-8-sig"))
    batch, width = int(cfg["batch_size"]), int(cfg.get("width", 4096))
    lines = []

    def out(s: str) -> None:
        lines.append(s)
        print(s)

    code = 0
    try:
        import torch

        torch.cuda.set_per_process_memory_fraction(float(cfg.get("gpu_fraction", 0.5)))
        dev = torch.device("cuda")
        out(f"[realjob] device={torch.cuda.get_device_name(0)} batch_size={batch} width={width}")
        model = torch.nn.Sequential(*[torch.nn.Linear(width, width) for _ in range(int(cfg.get("layers", 6)))]).to(dev)
        opt = torch.optim.SGD(model.parameters(), lr=1e-3)
        steps = 1 if a.probe else int(cfg.get("steps", 3))
        for i in range(steps):
            x = torch.randn(batch, width, device=dev)
            loss = model(x).square().mean()
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            out(f"[realjob] step {i + 1}/{steps} ok, peak_allocated_mib={torch.cuda.max_memory_allocated() / 2**20:.0f}")
        out("[realjob] probe finished" if a.probe else "[realjob] training finished")
    except Exception:
        out(traceback.format_exc().rstrip())
        code = 1
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    sys.exit(main())
