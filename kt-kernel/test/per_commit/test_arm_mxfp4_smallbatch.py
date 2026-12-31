#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""0-ULP bit-exact equivalence test for ARM64 NEON small-batch MXFP4 MoE (qlen=2..16).

Compares `KT_MOE_SMALL_BATCH_NEON=1` (`forward_small_batch_mxfp4_neon`) against
`KT_MOE_SMALL_BATCH_NEON=0` (`forward_one` x `qlen`) on synthetic MXFP4 experts
across all microkernel multiplicities (m_tok = 1, 2, 3, 4, 5..8, >8) and routing
regimes (zero-miss, partial zero-miss, disjoint, and high-overlap MTP windows).
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="default")

try:
    import kt_kernel

    kt_kernel_ext = kt_kernel.kt_kernel_ext
    _HAS_LLAMAFILE = hasattr(kt_kernel_ext, "moe") and hasattr(kt_kernel_ext.moe, "MOE")
except (ImportError, AttributeError):
    kt_kernel_ext = None
    _HAS_LLAMAFILE = False

_IS_ARM64 = platform.machine().lower() in ("aarch64", "arm64")

EXPERTS = 16
NUM_GPU = 4
TOP_K = 4
HIDDEN = 256
INTERMEDIATE = 512
SWIGLU_LIMIT = 10.0
QLENS = [2, 3, 4, 6, 8, 12, 16]


def _make_mxfp4_weight(experts: int, rows: int, cols: int, gen: torch.Generator) -> torch.Tensor:
    """Create contiguous synthetic GGML block_mxfp4 bytes: [E, rows, cols/32, 17]."""
    assert cols % 32 == 0
    nb = cols // 32
    blocks = torch.empty((experts, rows, nb, 17), dtype=torch.uint8)
    # Valid moderate E8M0 exponents (122..130) + random E2M1 nibble pairs
    blocks[..., 0] = torch.randint(122, 131, (experts, rows, nb), generator=gen, dtype=torch.uint8)
    blocks[..., 1:] = torch.randint(0, 256, (experts, rows, nb, 16), generator=gen, dtype=torch.uint8)
    return blocks.contiguous()


def _build_cases() -> list[tuple[str, int, list[list[int]], list[list[float]]]]:
    cases = []
    base_w = [0.35, 0.28, 0.22, 0.15]
    for q in QLENS:
        # 1. All-GPU zero-miss
        ids_zero = [[0, 1, 2, 3] for _ in range(q)]
        wts_zero = [base_w[:] for _ in range(q)]
        cases.append((f"zero_miss_q{q}", q, ids_zero, wts_zero))

        # 2. Disjoint / rotating CPU experts (exercises m_tok=1 and small overlaps)
        ids_disj = []
        wts_disj = []
        for t in range(q):
            c0 = NUM_GPU + ((t * 2) % (EXPERTS - NUM_GPU))
            c1 = NUM_GPU + ((t * 2 + 1) % (EXPERTS - NUM_GPU))
            ids_disj.append([0, c0, 1, c1])
            wts_disj.append([w * (1.0 + 0.01 * ((t + j) % 3)) for j, w in enumerate(base_w)])
        cases.append((f"disjoint_q{q}", q, ids_disj, wts_disj))

        # 3. High-overlap MTP-style (forces m_tok = q on expert 4 and partial overlaps on 5..7)
        ids_hi = []
        wts_hi = []
        for t in range(q):
            e_extra = NUM_GPU + 1 + (t % 3)
            e_tail = NUM_GPU + 4 + (t % 5)
            ids_hi.append([NUM_GPU, e_extra, 0, e_tail])
            wts_hi.append([w * (1.0 + 0.02 * ((t * 2 + j) % 4)) for j, w in enumerate(base_w)])
        cases.append((f"high_overlap_q{q}", q, ids_hi, wts_hi))

        # 4. Partial zero-miss (even tokens all-GPU, odd tokens CPU-routed)
        ids_part = []
        wts_part = []
        for t in range(q):
            if t % 2 == 0:
                ids_part.append([0, 1, 2, 3])
            else:
                ids_part.append([NUM_GPU + 2, 1, NUM_GPU + 3, NUM_GPU + 4 + (t % 4)])
            wts_part.append(base_w[:])
        cases.append((f"partial_zero_q{q}", q, ids_part, wts_part))
    return cases


def _run_worker(enable_sb: bool, out_path: str) -> None:
    os.environ["KT_MOE_SMALL_BATCH_NEON"] = "1" if enable_sb else "0"
    import kt_kernel  # noqa: F401

    ext = kt_kernel.kt_kernel_ext
    ggml_type = ext.kvcache.ggml_type
    mxfp4_type = getattr(ggml_type, "MXFP4", 39)
    bf16_type = int(ggml_type.BF16)

    gen = torch.Generator().manual_seed(20261209)
    gate_w = _make_mxfp4_weight(EXPERTS, INTERMEDIATE, HIDDEN, gen)
    up_w = _make_mxfp4_weight(EXPERTS, INTERMEDIATE, HIDDEN, gen)
    down_w = _make_mxfp4_weight(EXPERTS, HIDDEN, INTERMEDIATE, gen)
    gpu_mask = torch.zeros(EXPERTS, dtype=torch.bool)
    gpu_mask[:NUM_GPU] = True

    worker_cfg = ext.WorkerPoolConfig()
    worker_cfg.subpool_count = 2
    worker_cfg.subpool_numa_map = [0, 0]
    worker_cfg.subpool_thread_count = [4, 4]
    cpu_infer = ext.CPUInfer(worker_cfg)

    cfg = ext.moe.MOEConfig(EXPERTS, TOP_K, HIDDEN, INTERMEDIATE, gpu_mask.data_ptr())
    cfg.layer_idx = 0
    cfg.pool = cpu_infer.backend_
    cfg.m_block = 32
    cfg.group_min_len = 1024  # force forward_one reference when KT_MOE_SMALL_BATCH_NEON=0
    cfg.max_len = 64
    cfg.group_max_len = 64
    cfg.swiglu_limit = SWIGLU_LIMIT
    cfg.gate_proj = gate_w.data_ptr()
    cfg.up_proj = up_w.data_ptr()
    cfg.down_proj = down_w.data_ptr()
    cfg.gate_type = int(mxfp4_type)
    cfg.up_type = int(mxfp4_type)
    cfg.down_type = int(mxfp4_type)
    cfg.hidden_type = bf16_type

    moe = ext.moe.MOE(cfg)
    cpu_infer.submit(moe.load_weights_task(torch.arange(EXPERTS, dtype=torch.int32).data_ptr()))
    cpu_infer.sync()

    x_full = (torch.randn((max(QLENS), HIDDEN), generator=gen, dtype=torch.bfloat16) * 0.25).contiguous()
    hashes: dict[str, str] = {}
    for name, q, ids_list, wts_list in _build_cases():
        x = x_full[:q].contiguous()
        ids = torch.tensor(ids_list, dtype=torch.int64).contiguous()
        wts = torch.tensor(wts_list, dtype=torch.float32).contiguous()
        out = torch.full((q, HIDDEN), 1.25, dtype=torch.bfloat16).contiguous()
        bsz = torch.tensor([q], dtype=torch.int32).contiguous()
        cpu_infer.submit(
            moe.forward_task(
                bsz.data_ptr(), TOP_K, ids.data_ptr(), wts.data_ptr(), x.data_ptr(), out.data_ptr(), False
            )
        )
        cpu_infer.sync()
        raw = out.view(torch.uint16).contiguous().numpy().tobytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()

    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(hashes, fh, sort_keys=True)
    os._exit(0)


@pytest.mark.cpu
@pytest.mark.skipif(not _IS_ARM64, reason="ARM64 NEON MXFP4 small-batch test requires aarch64")
@pytest.mark.skipif(not _HAS_LLAMAFILE, reason="kt_kernel_ext Llamafile MOE not available")
def test_arm_mxfp4_smallbatch_bit_exact():
    with tempfile.TemporaryDirectory() as tmpdir:
        ref_path = os.path.join(tmpdir, "ref.json")
        opt_path = os.path.join(tmpdir, "opt.json")
        subprocess.run([sys.executable, __file__, "--worker", "0", ref_path], check=True)
        subprocess.run([sys.executable, __file__, "--worker", "1", opt_path], check=True)
        with open(ref_path, encoding="utf-8") as f:
            ref_hashes = json.load(f)
        with open(opt_path, encoding="utf-8") as f:
            opt_hashes = json.load(f)

    assert len(ref_hashes) == len(QLENS) * 4
    mismatches = [k for k in ref_hashes if ref_hashes[k] != opt_hashes[k]]
    assert not mismatches, f"0-ULP bit-exact mismatches in {mismatches}"


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        _run_worker(sys.argv[2] == "1", sys.argv[3])
    else:
        if not _IS_ARM64 or not _HAS_LLAMAFILE:
            print("SKIP: requires aarch64 + kt_kernel_ext Llamafile MOE")
            sys.exit(0)
        test_arm_mxfp4_smallbatch_bit_exact()
        print("PASS: all 28 small-batch ARM64 NEON MXFP4 0-ULP bit-exact checks passed")
