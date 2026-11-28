"""Result files: one JSON per bench run, with the environment recorded alongside the numbers."""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def environment() -> dict:
    import torch
    import transformers

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    free_mb = torch.cuda.mem_get_info()[0] // 2**20 if torch.cuda.is_available() else None
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = None
    return {
        "host": platform.node(),
        "gpu": gpu,
        "gpu_free_mb_at_start": free_mb,  # other jobs on a shared GPU perturb timings
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "commit": commit,
    }


def write(bench: str, payload: dict, out_dir: Path) -> Path:
    out_dir = out_dir / bench
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = out_dir / f"{stamp}.json"
    doc = {"bench": bench, "time": stamp, "env": environment(), **payload}
    path.write_text(json.dumps(doc, indent=2))
    return path
