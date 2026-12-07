"""Opt-in per-layer timing for CPU/GPU expert placement calibration.

``KT_GPU_EXPERTS_TIMING_DIR=/path`` appends one JSON line per event to
``/path/rank{R}.jsonl``:

* ``cpu_fwd`` / ``cpu_bwd`` (rank 0): wall time from CPU submission to the
  completed sync, with the CPU routed-row count;
* ``gpu_fwd`` / ``gpu_bwd`` (every rank with GPU experts): wall time of the
  GPU expert work including its synchronous copies, experts and rows.

These are host wall times around synchronous sections, not kernel-only times.
"""

from __future__ import annotations

import json
import os
import time

_DIR = os.environ.get("KT_GPU_EXPERTS_TIMING_DIR")
_files: dict[int, object] = {}
_marks: dict[tuple[int, str], float] = {}
_step = [0]


def enabled() -> bool:
    return bool(_DIR)


def mark(layer_idx: int, key: str) -> None:
    if _DIR:
        _marks[(layer_idx, key)] = time.perf_counter()


def since(layer_idx: int, key: str) -> float | None:
    t0 = _marks.pop((layer_idx, key), None)
    return None if t0 is None else time.perf_counter() - t0


def record(rank: int, **event) -> None:
    if not _DIR:
        return
    f = _files.get(rank)
    if f is None:
        os.makedirs(_DIR, exist_ok=True)
        f = open(os.path.join(_DIR, f"rank{rank}.jsonl"), "a", buffering=1)
        _files[rank] = f
    event["t"] = time.time()
    f.write(json.dumps(event) + "\n")
