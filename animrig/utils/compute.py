"""Compute accounting for the rubric: peak VRAM, wall-clock time, GPU-hours, 16 GB cap."""
from __future__ import annotations

import contextlib
import json
import os
import time

import torch


def cap_gpu_memory(gb: float = 16.0, device: int = 0):
    """Limit this process to `gb` GB even on a bigger GPU (rubric: free-hardware limit)."""
    if torch.cuda.is_available():
        total = torch.cuda.get_device_properties(device).total_memory / 1024 ** 3
        if total > gb:
            torch.cuda.set_per_process_memory_fraction(gb / total, device)
        return total
    return 0.0


@contextlib.contextmanager
def measure(record: dict, key: str = "compute"):
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.time()
    yield
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.time() - t0
    record[key] = {
        "wall_s": dt,
        "peak_vram_gb": (torch.cuda.max_memory_allocated() / 1024 ** 3) if torch.cuda.is_available() else 0.0,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "gpu_hours": dt / 3600 if torch.cuda.is_available() else 0.0,
    }


def write_json(path: str, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=float)
    os.replace(tmp, path)  # atomic: a crash never leaves a half-written metrics.json
