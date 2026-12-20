"""python -m triage.make_demo DIR  -> creates a failing toy-job folder (simulated OOM)."""
import json
import subprocess
import sys
from pathlib import Path

from .actions import TOYJOB


def make(d: Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "job.json").write_text(json.dumps(
        {"batch_size": 64, "mem_limit_mb": 1000, "base_mb": 200, "per_sample_mb": 20}, indent=2))
    subprocess.run([sys.executable, str(TOYJOB), "--workdir", str(d)],
                   capture_output=True, stdin=subprocess.DEVNULL)


if __name__ == "__main__":
    make(Path(sys.argv[1]))
    print("created", sys.argv[1], "- train.log has a simulated CUDA OOM")
