# SPDX-License-Identifier: Apache-2.0
"""Multi-process tests for kt_kernel.sft.shm_hub (CPU; shared /dev/shm segments + epoch signals)."""

import os
import sys
import uuid

import pytest
import torch
import torch.multiprocessing as mp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="default")

WORLD = 4
ROWS = 5
H = 7


def _worker(rank: int, tag: str, use_cuda: bool, q) -> None:
    try:
        if use_cuda:
            torch.cuda.set_device(rank % torch.cuda.device_count())
        from kt_kernel.sft.shm_hub import ShmHub, ShmRemoteError, ShmSignal

        hub = ShmHub(rank, WORLD, tag=tag, register_cuda=use_cuda)
        if rank == 0:
            buf = hub.allocate("io.input", (WORLD * ROWS, H), torch.bfloat16, zero=True)
            out = hub.allocate("io.output", (WORLD * ROWS, H), torch.float32, zero=True)
        sig = ShmSignal(hub, "sig.test")
        if rank != 0:
            buf = hub.get("io.input")
            out = hub.get("io.output")

        dev = torch.device("cuda") if use_cuda else torch.device("cpu")
        for it in range(3):
            # 1) every rank writes its rows; all wait all
            rows = torch.full((ROWS, H), float(rank + 10 * it), device=dev, dtype=torch.bfloat16)
            buf[rank * ROWS : (rank + 1) * ROWS].copy_(rows)
            if use_cuda:
                torch.cuda.synchronize()
            sig.rendezvous(context="inputs")
            # 2) rank 0 reduces and publishes; peers wait only for rank 0
            if rank == 0:
                expect = torch.cat([torch.full((ROWS, H), float(r + 10 * it)) for r in range(WORLD)])
                assert torch.equal(buf.float(), expect), "rank0 sees wrong input rows"
                out.copy_(buf.float() * 2)
            sig.post()
            sig.wait([0], context="outputs")
            got = out[rank * ROWS : (rank + 1) * ROWS].to(dev)
            assert torch.all(got == 2.0 * (rank + 10 * it)), f"rank {rank} read wrong output"

        # 3) a peer failure is reported to everybody at the same epoch
        err = RuntimeError("injected") if rank == 2 else None
        try:
            sig.rendezvous(err, context="failure")
            q.put((rank, "no-error"))
        except ShmRemoteError as exc:
            q.put((rank, "remote:" + str(exc)))
        except RuntimeError as exc:
            q.put((rank, "local:" + str(exc)))
        if rank == 0:
            # peers must have unmapped nothing yet; directory removed by rank 0
            pass
        hub.cleanup()
    except Exception as exc:  # pragma: no cover - surfaced through the queue
        q.put((rank, f"crash:{type(exc).__name__}:{exc}"))


def test_shm_hub_rows_signals_and_error_propagation():
    tag = f"kt-sft-test-{uuid.uuid4().hex[:8]}"
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_worker, args=(r, tag, False, q)) for r in range(WORLD)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(120)
    results = dict(q.get(timeout=10) for _ in range(WORLD))
    assert results[2].startswith("local:injected"), results
    for r in (0, 1, 3):
        assert results[r].startswith("remote:") and "rank 2" in results[r], results
    assert not os.path.exists(f"/dev/shm/{tag}")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
