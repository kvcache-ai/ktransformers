#!/usr/bin/env python
# coding=utf-8
"""Batch-1 decode task split of the AMX BF16 MoE (KT_DECODE_N_SPLIT, KT_DECODE_N_SPLIT_DOWN).

forward_decode normally gives each worker one whole N_BLOCK (256 columns) of a projection. With a few experts per
token that leaves most of a pool's threads without work, so KT_DECODE_N_SPLIT splits the gate and up projections
into N_STEP-aligned chunks of that many columns instead (KT_DECODE_N_SPLIT_DOWN does the same for the down
projection; it defaults to KT_DECODE_N_SPLIT, 0 keeps the shipped split). Only the division of work changes: every
column is still computed by the same kernel over the same K order, so the output must be bit-identical.

The values are read once per process, so every setting runs in its own child process. Requires an AMX BF16 build.
"""

import os
import subprocess
import sys
import textwrap

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=90, suite="default")

try:
    import torch
    import kt_kernel

    HAS_AMX_BF16 = hasattr(kt_kernel.kt_kernel_ext.moe, "AMXBF16_MOE")
except Exception:  # noqa: BLE001 - any import failure means the test cannot run here
    HAS_AMX_BF16 = False


def _cpu_has_amx_bf16() -> bool:
    try:
        with open("/proc/cpuinfo") as f:
            flags = next((l for l in f if l.startswith("flags")), "")
        return "amx_bf16" in flags.split()
    except OSError:
        return False


pytestmark = pytest.mark.skipif(
    not (HAS_AMX_BF16 and _cpu_has_amx_bf16()), reason="needs an AMX BF16 build of kt_kernel and an AMX CPU"
)

# One child: build a small BF16 MoE from seeded random weights, run CASES batch-1 forwards, save the outputs and,
# for the first case, a float torch reference.
CHILD = textwrap.dedent(r"""
    import sys
    import torch
    from kt_kernel import kt_kernel_ext

    E, K, H, I, CASES = 16, 4, 1024, 768, 24
    g = torch.Generator().manual_seed(0)
    gate = (torch.randn((E, I, H), generator=g) / 10).to(torch.bfloat16).contiguous()
    up = (torch.randn((E, I, H), generator=g) / 10).to(torch.bfloat16).contiguous()
    down = (torch.randn((E, H, I), generator=g) / 10).to(torch.bfloat16).contiguous()
    cpu = kt_kernel_ext.CPUInfer(32)
    cfg = kt_kernel_ext.moe.MOEConfig(E, K, H, I, 0)
    cfg.max_len = 16
    cfg.gate_proj, cfg.up_proj, cfg.down_proj = gate.data_ptr(), up.data_ptr(), down.data_ptr()
    cfg.gate_scale = cfg.up_scale = cfg.down_scale = 0
    cfg.pool = cpu.backend_
    moe = kt_kernel_ext.moe.AMXBF16_MOE(cfg)
    p2l = torch.arange(E, dtype=torch.int64)
    cpu.submit(moe.load_weights_task(p2l.data_ptr()))
    cpu.sync()
    outs, ref = [], None
    bsz = torch.tensor([1], dtype=torch.int32)
    for c in range(CASES):
        ids = torch.randperm(E, generator=g)[:K].view(1, K).contiguous()
        w = torch.rand((1, K), generator=g).contiguous()
        x = (torch.randn((1, H), generator=g) / 100).to(torch.bfloat16).contiguous()
        y = torch.empty((1, H), dtype=torch.bfloat16)
        cpu.submit(moe.forward_task(bsz.data_ptr(), K, ids.data_ptr(), w.data_ptr(), x.data_ptr(), y.data_ptr(), False))
        cpu.sync()
        outs.append(y.clone())
        if c == 0:
            xf = x.float()
            acc = torch.zeros((1, H))
            for j in range(K):
                e = int(ids[0, j])
                h = torch.nn.functional.silu(xf @ gate[e].float().t()) * (xf @ up[e].float().t())
                acc += w[0, j] * (h @ down[e].float().t())
            ref = acc
    torch.save({"out": torch.cat(outs), "ref": ref}, sys.argv[1])
    """)


def _run(tmp_path, split, split_down):
    env = dict(os.environ)
    env.pop("KT_DECODE_N_SPLIT", None)
    env.pop("KT_DECODE_N_SPLIT_DOWN", None)
    if split is not None:
        env["KT_DECODE_N_SPLIT"] = str(split)
    if split_down is not None:
        env["KT_DECODE_N_SPLIT_DOWN"] = str(split_down)
    out = tmp_path / f"out_{split}_{split_down}.pt"
    subprocess.run([sys.executable, "-c", CHILD, str(out)], env=env, check=True, timeout=600)
    return torch.load(out)


@pytest.mark.cpu
def test_decode_split_is_bit_identical(tmp_path):
    base = _run(tmp_path, None, None)
    rel = (base["out"][0].float() - base["ref"][0]).abs().mean() / base["ref"].abs().mean()
    assert rel < 0.02, f"shipped split disagrees with the float reference: {rel:.4f}"
    # (gate/up, down): finer chunks, gate/up only, down only, chunks that do not divide the block, and values the
    # parser must reject (not a multiple of N_STEP = 32), which fall back to the shipped split.
    for split, split_down in ((64, None), (32, None), (64, 0), (128, 0), (0, 64), (96, 160), (50, None), (-32, None)):
        got = _run(tmp_path, split, split_down)
        assert torch.equal(
            got["out"].view(torch.int16), base["out"].view(torch.int16)
        ), f"KT_DECODE_N_SPLIT={split} KT_DECODE_N_SPLIT_DOWN={split_down} changed the output"


if __name__ == "__main__":
    import tempfile
    from pathlib import Path

    if not (HAS_AMX_BF16 and _cpu_has_amx_bf16()):
        print("SKIP: needs an AMX BF16 build of kt_kernel and an AMX CPU")
        sys.exit(0)
    with tempfile.TemporaryDirectory() as d:
        test_decode_split_is_bit_identical(Path(d))
    print("PASSED")
