#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Layout & operator unit tests for packed full-weight AMXBF16 SFT MoE.

CPU-only tests directly calling kt_kernel_ext. Every numerical assertion is
strict bitwise equality (raw uint16/uint32 bit-pattern match).
"""
from __future__ import annotations

import ctypes
import gc
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=180, suite="default")

import kt_kernel

ext = kt_kernel.kt_kernel_ext


def _make_cpu(tp: int, threads: int):
    worker = ext.WorkerPoolConfig()
    worker.subpool_count = tp
    worker.subpool_numa_map = [0] * tp
    worker.subpool_thread_count = [threads] * tp
    return ext.CPUInfer(worker)


def _rand_bf16(shape: tuple[int, ...], seed: int, scale: float = 0.05) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=g, dtype=torch.float32) * scale).to(torch.bfloat16).contiguous()


def _raw_bits_equal(a: torch.Tensor, b: torch.Tensor, label: str = "") -> None:
    ac = a.detach().contiguous()
    bc = b.detach().contiguous()
    assert ac.shape == bc.shape, f"{label}: shape mismatch {ac.shape} vs {bc.shape}"
    assert ac.dtype == bc.dtype, f"{label}: dtype mismatch {ac.dtype} vs {bc.dtype}"
    if ac.dtype == torch.bfloat16:
        au = ac.view(torch.uint16)
        bu = bc.view(torch.uint16)
    elif ac.dtype == torch.float32:
        au = ac.view(torch.int32)
        bu = bc.view(torch.int32)
    else:
        au = ac
        bu = bc
    if not torch.equal(au, bu):
        diff_mask = au != bu
        first_flat = int(torch.nonzero(diff_mask.reshape(-1), as_tuple=False)[0].item())
        coords = np.unravel_index(first_flat, tuple(ac.shape))
        raise AssertionError(
            f"{label}: bitwise mismatch ({int(diff_mask.sum())}/{ac.numel()} elems), "
            f"first at {coords}: a_bits=0x{int(au.reshape(-1)[first_flat]) & 0xFFFF:04x} "
            f"b_bits=0x{int(bu.reshape(-1)[first_flat]) & 0xFFFF:04x}"
        )


def _tensor_sha256(t: torch.Tensor) -> str:
    arr = t.detach().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(arr)).hexdigest()


def _pool_as_bf16_tensor(moe, proj: str, tp_part: int = 0) -> torch.Tensor:
    ptr, nbytes = moe.forward_weight_pool(proj, tp_part)
    buf = (ctypes.c_uint8 * nbytes).from_address(ptr)
    return torch.frombuffer(buf, dtype=torch.uint8).view(torch.bfloat16)


def _make_moe(
    cpu,
    *,
    E: int,
    H: int,
    I: int,
    top_k: int,
    max_len: int,
    layer_idx: int = 0,
    packed: bool = True,
    share_backward_bb: bool = True,
    authoritative: bool = True,
    weights: dict[str, torch.Tensor] | None = None,
    p2l_map: torch.Tensor | None = None,
    load: bool = True,
):
    cfg = ext.moe.MOESFTConfig(E, top_k, H, I)
    cfg.max_len = max_len
    cfg.max_cache_depth = 2
    cfg.layer_idx = layer_idx
    cfg.lora_rank = 0
    cfg.lora_alpha = 0.0
    cfg.lora_dropout = 0.0
    cfg.full_weight_grad = True
    cfg.full_weight_packed = packed
    cfg.authoritative_optimizer_grads = authoritative
    cfg.share_backward_bb = share_backward_bb
    cfg.share_cache_pool = False
    cfg.pool = cpu.backend_
    if p2l_map is not None:
        cfg.physical_to_logical_map = p2l_map.data_ptr()
    if weights is not None:
        cfg.gate_proj = weights["gate"].data_ptr()
        cfg.up_proj = weights["up"].data_ptr()
        cfg.down_proj = weights["down"].data_ptr()
    moe = ext.moe.AMXBF16_SFT_MOE(cfg)
    if load and weights is not None:
        moe.load_weights()
    return moe


def _make_batch(qlen: int, H: int, E: int, top_k: int, seed: int, allowed_experts: list[int] | None = None):
    g = torch.Generator().manual_seed(seed)
    x = _rand_bf16((qlen, H), seed + 1, scale=0.2)
    dy = _rand_bf16((qlen, H), seed + 2, scale=0.1)
    if allowed_experts is not None:
        assert len(allowed_experts) >= top_k
        pool_e = torch.tensor(allowed_experts, dtype=torch.int64)
        ids = torch.empty((qlen, top_k), dtype=torch.int64)
        for t in range(qlen):
            perm = torch.randperm(len(allowed_experts), generator=g)[:top_k]
            ids[t] = pool_e[perm]
    else:
        ids = torch.empty((qlen, top_k), dtype=torch.int64)
        for t in range(qlen):
            ids[t] = torch.randperm(E, generator=g)[:top_k]
    routes = torch.softmax(torch.randn((qlen, top_k), generator=g, dtype=torch.float32), dim=-1).contiguous()
    return x, dy, ids.contiguous(), routes


def _run_fwd(moe, x: torch.Tensor, ids: torch.Tensor, routes: torch.Tensor, save: bool) -> torch.Tensor:
    qlen_t = torch.tensor([x.shape[0]], dtype=torch.int32)
    out = torch.empty_like(x)
    moe.forward_sft(
        qlen_t.data_ptr(), ids.shape[1], ids.data_ptr(), routes.data_ptr(), x.data_ptr(), out.data_ptr(), save
    )
    return out


def _run_bwd(
    moe,
    dy: torch.Tensor,
    routes: torch.Tensor,
    grad_gate_ptr: int = 0,
    grad_up_ptr: int = 0,
    grad_down_ptr: int = 0,
    accumulate: bool = False,
    scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    dx = torch.empty_like(dy)
    dr = torch.empty_like(routes)
    moe.backward(
        dy.data_ptr(),
        dx.data_ptr(),
        0,
        0,
        0,
        0,
        0,
        0,
        dr.data_ptr(),
        grad_gate_ptr,
        grad_up_ptr,
        grad_down_ptr,
        accumulate,
        scale,
    )
    return dx, dr


def _register_packed_grads(moe, tp: int, poison_val: float = 7.25) -> list[dict[str, torch.Tensor]]:
    grads_per_tp: list[dict[str, torch.Tensor]] = []
    for p in range(tp):
        g_bytes = moe.forward_weight_pool("gate", p)[1]
        u_bytes = moe.forward_weight_pool("up", p)[1]
        d_bytes = moe.forward_weight_pool("down", p)[1]
        g = torch.full((g_bytes // 2,), poison_val, dtype=torch.bfloat16)
        u = torch.full((u_bytes // 2,), poison_val, dtype=torch.bfloat16)
        d = torch.full((d_bytes // 2,), poison_val, dtype=torch.bfloat16)
        moe.set_packed_grad_buffers(g.data_ptr(), u.data_ptr(), d.data_ptr(), p)
        grads_per_tp.append({"gate": g, "up": u, "down": d})
    return grads_per_tp


def _unpack_tp_grads(
    moe, grads_per_tp: list[dict[str, torch.Tensor]], E: int, H: int, I: int
) -> dict[str, torch.Tensor]:
    tp = len(grads_per_tp)
    I_local = I // tp
    gate_parts, up_parts, down_parts = [], [], []
    for p in range(tp):
        g_out = torch.empty((E, I_local, H), dtype=torch.bfloat16)
        u_out = torch.empty((E, I_local, H), dtype=torch.bfloat16)
        d_out = torch.empty((E, H, I_local), dtype=torch.bfloat16)
        moe.unpack_pool_buffer(grads_per_tp[p]["gate"].data_ptr(), g_out.data_ptr(), "gate", p)
        moe.unpack_pool_buffer(grads_per_tp[p]["up"].data_ptr(), u_out.data_ptr(), "up", p)
        moe.unpack_pool_buffer(grads_per_tp[p]["down"].data_ptr(), d_out.data_ptr(), "down", p)
        gate_parts.append(g_out)
        up_parts.append(u_out)
        down_parts.append(d_out)
    return {
        "gate": torch.cat(gate_parts, dim=1).contiguous(),
        "up": torch.cat(up_parts, dim=1).contiguous(),
        "down": torch.cat(down_parts, dim=2).contiguous(),
    }


def _grid_configs():
    # Covers E in {1, 3, 8}, (H, I) in {(64, 32), (512, 256), (2048, 768)}, tp in {1, 2}, identity & permuted maps.
    # For tp=2, I_local = I // 2 must be a multiple of 32, so (64, 32) runs at tp=1 and (64, 64) covers small tp=2.
    combos = []
    for E in (1, 3, 8):
        for H, I, tps in ((64, 32, (1,)), (64, 64, (2,)), (512, 256, (1, 2)), (2048, 768, (1, 2))):
            for tp in tps:
                for perm in (False, True):
                    if perm and E == 1:
                        continue
                    combos.append((E, H, I, tp, perm))
    return combos


def test_case1_pack_unpack_pool_buffer_roundtrip():
    """Case 1: pack_pool_buffer + unpack_pool_buffer bitwise roundtrip over full grid."""
    cpus = {1: _make_cpu(1, 4), 2: _make_cpu(2, 4)}
    checked = 0
    for idx, (E, H, I, tp, perm) in enumerate(_grid_configs()):
        g = torch.Generator().manual_seed(100 + idx)
        p2l = torch.randperm(E, generator=g, dtype=torch.int64) if perm else torch.arange(E, dtype=torch.int64)
        moe = _make_moe(cpus[tp], E=E, H=H, I=I, top_k=1, max_len=16, packed=True, p2l_map=p2l, load=False)
        I_local = I // tp
        for tp_part in range(tp):
            for proj, shape in (("gate", (E, I_local, H)), ("up", (E, I_local, H)), ("down", (E, H, I_local))):
                src = _rand_bf16(
                    shape, seed=1000 + idx * 17 + tp_part * 3 + (0 if proj == "gate" else 1 if proj == "up" else 2)
                )
                # Include special raw bit patterns (negative zero, subnormal, NaN payload) on first case
                if idx == 0 and proj == "gate":
                    src_u16 = src.view(torch.uint16).reshape(-1)
                    src_u16[0] = 0x8000  # -0.0
                    src_u16[1] = 0x0001  # smallest subnormal
                    src_u16[2] = 0x7FC5  # quiet NaN with payload
                pool_buf = torch.empty((src.numel(),), dtype=torch.bfloat16)
                dst = torch.empty_like(src)
                moe.pack_pool_buffer(src.data_ptr(), pool_buf.data_ptr(), proj, tp_part)
                moe.unpack_pool_buffer(pool_buf.data_ptr(), dst.data_ptr(), proj, tp_part)
                _raw_bits_equal(dst, src, f"case1 E={E} H={H} I={I} tp={tp} part={tp_part} perm={perm} {proj}")
                checked += 1
    print(f"[L1 Case 1] PASS pack/unpack_pool_buffer roundtrip subcases={checked}")


def test_case2_unpack_forward_weights_to_full_bf16():
    """Case 2: load_weights + unpack_forward_weights_to_full_bf16 bitwise inverse."""
    cpus = {1: _make_cpu(1, 4), 2: _make_cpu(2, 4)}
    checked = 0
    for idx, (E, H, I, tp, perm) in enumerate(_grid_configs()):
        g = torch.Generator().manual_seed(200 + idx)
        p2l = torch.randperm(E, generator=g, dtype=torch.int64) if perm else torch.arange(E, dtype=torch.int64)
        weights = {
            "gate": _rand_bf16((E, I, H), seed=2000 + idx * 3),
            "up": _rand_bf16((E, I, H), seed=2001 + idx * 3),
            "down": _rand_bf16((E, H, I), seed=2002 + idx * 3),
        }
        moe = _make_moe(
            cpus[tp], E=E, H=H, I=I, top_k=1, max_len=16, packed=True, weights=weights, p2l_map=p2l, load=True
        )

        # Whole-layer unpack (tp_part=-1)
        out_g = torch.empty_like(weights["gate"])
        out_u = torch.empty_like(weights["up"])
        out_d = torch.empty_like(weights["down"])
        moe.unpack_forward_weights_to_full_bf16(out_g.data_ptr(), out_u.data_ptr(), out_d.data_ptr(), I, 0, -1)
        _raw_bits_equal(out_g, weights["gate"], f"case2 whole gate E={E} H={H} I={I} tp={tp} perm={perm}")
        _raw_bits_equal(out_u, weights["up"], f"case2 whole up E={E} H={H} I={I} tp={tp} perm={perm}")
        _raw_bits_equal(out_d, weights["down"], f"case2 whole down E={E} H={H} I={I} tp={tp} perm={perm}")

        # Per-tp_part unpack
        out_g2 = torch.zeros_like(weights["gate"])
        out_u2 = torch.zeros_like(weights["up"])
        out_d2 = torch.zeros_like(weights["down"])
        I_local = I // tp
        for tp_part in range(tp):
            moe.unpack_forward_weights_to_full_bf16(
                out_g2.data_ptr(), out_u2.data_ptr(), out_d2.data_ptr(), I, tp_part * I_local, tp_part
            )
        _raw_bits_equal(out_g2, weights["gate"], f"case2 per-tp gate E={E} H={H} I={I} tp={tp} perm={perm}")
        _raw_bits_equal(out_u2, weights["up"], f"case2 per-tp up E={E} H={H} I={I} tp={tp} perm={perm}")
        _raw_bits_equal(out_d2, weights["down"], f"case2 per-tp down E={E} H={H} I={I} tp={tp} perm={perm}")
        checked += 1
    print(f"[L1 Case 2] PASS unpack_forward_weights_to_full_bf16 subcases={checked}")


def test_case3_invalid_packed_config_rejected():
    """Case 3: non-32 multiples and invalid packed config flags raise clear RuntimeError."""
    cpu1 = _make_cpu(1, 4)
    cpu2 = _make_cpu(2, 4)

    def _expect_fail(fn, substr: str):
        with pytest.raises(RuntimeError) as exc:
            fn()
        assert substr in str(exc.value), f"Expected '{substr}' in error, got: {exc.value}"

    # Non-32 multiple I=48 (tp=1)
    _expect_fail(
        lambda: _make_moe(cpu1, E=2, H=64, I=48, top_k=1, max_len=8, packed=True, load=False),
        "intermediate_size_per_tp",
    )
    # Non-32 multiple H=48 (tp=1)
    _expect_fail(lambda: _make_moe(cpu1, E=2, H=48, I=64, top_k=1, max_len=8, packed=True, load=False), "hidden_size")
    # I=32 with tp=2 -> I_local=16 (not multiple of 32)
    _expect_fail(
        lambda: _make_moe(cpu2, E=2, H=64, I=32, top_k=1, max_len=8, packed=True, load=False),
        "intermediate_size_per_tp",
    )

    # full_weight_grad=False
    def _bad_not_full():
        cfg = ext.moe.MOESFTConfig(2, 1, 64, 64)
        cfg.max_len = 8
        cfg.lora_rank = 0
        cfg.full_weight_grad = False
        cfg.full_weight_packed = True
        cfg.pool = cpu1.backend_
        ext.moe.AMXBF16_SFT_MOE(cfg)

    _expect_fail(_bad_not_full, "full_weight_grad")

    # lora_rank > 0
    def _bad_lora():
        cfg = ext.moe.MOESFTConfig(2, 1, 64, 64)
        cfg.max_len = 8
        cfg.full_weight_grad = True
        cfg.lora_rank = 8
        cfg.full_weight_packed = True
        cfg.pool = cpu1.backend_
        ext.moe.AMXBF16_SFT_MOE(cfg)

    _expect_fail(_bad_lora, "lora_rank")

    # num_gpu_experts > 0
    def _bad_gpu_exp():
        mask = torch.tensor([1, 0], dtype=torch.uint8)
        cfg = ext.moe.MOESFTConfig(2, 1, 64, 64)
        cfg.max_len = 8
        cfg.lora_rank = 0
        cfg.full_weight_grad = True
        cfg.full_weight_packed = True
        cfg.gpu_experts_mask = mask.data_ptr()
        cfg.pool = cpu1.backend_
        ext.moe.AMXBF16_SFT_MOE(cfg)

    _expect_fail(_bad_gpu_exp, "num_gpu_experts")

    # Non-BF16 backend (AMXInt8_SFT_MOE)
    if hasattr(ext.moe, "AMXInt8_SFT_MOE"):

        def _bad_backend():
            cfg = ext.moe.MOESFTConfig(2, 1, 64, 64)
            cfg.max_len = 8
            cfg.lora_rank = 0
            cfg.full_weight_grad = True
            cfg.full_weight_packed = True
            cfg.pool = cpu1.backend_
            ext.moe.AMXInt8_SFT_MOE(cfg)

        _expect_fail(_bad_backend, "GemmKernel224BF16")

    print("[L1 Case 3] PASS invalid packed configs rejected (7 checks)")


def test_case4_forward_weight_pool_layout_and_alignment():
    """Case 4: pool nbytes == E*n*k*2, expert slices step by expert_bytes, all 64B aligned."""
    for tp in (1, 2):
        cpu = _make_cpu(tp, 4)
        E, H, I = 4, 128, 128
        I_local = I // tp
        weights = {
            "gate": torch.zeros((E, I, H), dtype=torch.bfloat16),
            "up": torch.zeros((E, I, H), dtype=torch.bfloat16),
            "down": torch.zeros((E, H, I), dtype=torch.bfloat16),
        }
        p2l = torch.arange(E, dtype=torch.int64)
        moe = _make_moe(cpu, E=E, H=H, I=I, top_k=2, max_len=16, packed=True, weights=weights, p2l_map=p2l, load=True)
        for p in range(tp):
            for proj, n, k in (("gate", I_local, H), ("up", I_local, H), ("down", H, I_local)):
                ptr, nbytes = moe.forward_weight_pool(proj, p)
                eb = moe.forward_weight_expert_bytes(proj, p)
                expected_eb = n * k * 2
                assert eb == expected_eb, f"tp={tp} p={p} {proj}: expert_bytes {eb} != {expected_eb}"
                assert nbytes == E * expected_eb, f"tp={tp} p={p} {proj}: nbytes {nbytes} != {E * expected_eb}"
                assert ptr % 64 == 0, f"tp={tp} p={p} {proj}: base ptr not 64B aligned"
                for e in range(E):
                    assert (ptr + e * eb) % 64 == 0, f"expert {e} ptr not 64B aligned"

        # Prove gate_bb_[e]->b physically aliases pool_base + e * expert_bytes by mutating each expert slice in pool
        for e in range(E):
            val = float(e + 1) * 0.5
            for p in range(tp):
                eb_elems = moe.forward_weight_expert_bytes("gate", p) // 2
                view = _pool_as_bf16_tensor(moe, "gate", p)
                view[e * eb_elems : (e + 1) * eb_elems].fill_(val)
        unpacked_g = torch.empty_like(weights["gate"])
        unpacked_u = torch.empty_like(weights["up"])
        unpacked_d = torch.empty_like(weights["down"])
        moe.unpack_forward_weights_to_full_bf16(
            unpacked_g.data_ptr(), unpacked_u.data_ptr(), unpacked_d.data_ptr(), I, 0, -1
        )
        for e in range(E):
            expected = torch.full((I, H), float(e + 1) * 0.5, dtype=torch.bfloat16)
            _raw_bits_equal(unpacked_g[e], expected, f"case4 tp={tp} expert={e} pool slice binding")
    print("[L1 Case 4] PASS forward_weight_pool layout, 64B alignment, and expert offset progression (tp=1,2)")


def test_case5_packed_grad_bitwise_equivalent():
    """Case 5: packed vs legacy grad bitwise equality (single mb, GAS=2, cross-window lazy zeroing, scale=1/8, tp=1,2)."""
    E, H, I, top_k, qlen = 6, 128, 128, 2, 16
    scale = 1.0 / 8.0
    p2l = torch.arange(E, dtype=torch.int64)
    weights = {
        "gate": _rand_bf16((E, I, H), seed=500),
        "up": _rand_bf16((E, I, H), seed=501),
        "down": _rand_bf16((E, H, I), seed=502),
    }

    # Window 1: mb1 activates {0, 1, 2}, mb2 (GAS=2 acc=True) activates {1, 2}
    # Window 2: mb1 (acc=False) activates ONLY {2, 3} -> experts {0, 1} MUST be lazy-zeroed!
    b_w1_m1 = _make_batch(qlen, H, E, top_k, seed=510, allowed_experts=[0, 1, 2])
    b_w1_m2 = _make_batch(qlen, H, E, top_k, seed=520, allowed_experts=[1, 2])
    b_w2_m1 = _make_batch(qlen, H, E, top_k, seed=530, allowed_experts=[2, 3])
    b_w2_m2 = _make_batch(qlen, H, E, top_k, seed=540, allowed_experts=[2, 3, 4])

    for tp in (1, 2):
        cpu = _make_cpu(tp, 4)
        leg = _make_moe(
            cpu,
            E=E,
            H=H,
            I=I,
            top_k=top_k,
            max_len=qlen,
            layer_idx=10 + tp,
            packed=False,
            share_backward_bb=True,
            weights=weights,
            p2l_map=p2l,
        )
        pak = _make_moe(
            cpu,
            E=E,
            H=H,
            I=I,
            top_k=top_k,
            max_len=qlen,
            layer_idx=20 + tp,
            packed=True,
            share_backward_bb=True,
            weights=weights,
            p2l_map=p2l,
        )

        # Poison both buffers with non-zero sentinels to verify first-run full clear + cross-window lazy clear
        leg_grads = {
            "gate": torch.full((E, I, H), 9.5, dtype=torch.bfloat16),
            "up": torch.full((E, I, H), 9.5, dtype=torch.bfloat16),
            "down": torch.full((E, H, I), 9.5, dtype=torch.bfloat16),
        }
        pak_grads = _register_packed_grads(pak, tp, poison_val=9.5)

        schedule = [
            ("w1_mb1_single", b_w1_m1, False),
            ("w1_mb2_gas2_acc", b_w1_m2, True),
            ("w2_mb1_lazy_zero", b_w2_m1, False),
            ("w2_mb2_gas2_acc", b_w2_m2, True),
        ]
        for tag, (x, dy, ids, routes), acc in schedule:
            out_l = _run_fwd(leg, x, ids, routes, True)
            dx_l, dr_l = _run_bwd(
                leg,
                dy,
                routes,
                leg_grads["gate"].data_ptr(),
                leg_grads["up"].data_ptr(),
                leg_grads["down"].data_ptr(),
                acc,
                scale,
            )

            out_p = _run_fwd(pak, x, ids, routes, True)
            # Pass 0,0,0 for legacy row-major grad pointers to confirm packed mode uses registered buffers
            dx_p, dr_p = _run_bwd(pak, dy, routes, 0, 0, 0, acc, scale)

            _raw_bits_equal(out_p, out_l, f"case5 tp={tp} {tag} fwd")
            _raw_bits_equal(dx_p, dx_l, f"case5 tp={tp} {tag} dx")
            _raw_bits_equal(dr_p, dr_l, f"case5 tp={tp} {tag} dr")

            unpacked = _unpack_tp_grads(pak, pak_grads, E, H, I)
            for proj in ("gate", "up", "down"):
                _raw_bits_equal(unpacked[proj], leg_grads[proj], f"case5 tp={tp} {tag} grad_{proj}")

            if tag == "w2_mb1_lazy_zero":
                # Experts 0 and 1 were active in Window 1 and inactive in Window 2 mb1 -> must be exact bitwise zero
                for e_zero in (0, 1, 4, 5):
                    for proj in ("gate", "up", "down"):
                        assert torch.all(
                            unpacked[proj][e_zero].view(torch.uint16) == 0
                        ), f"case5 tp={tp}: expert {e_zero} {proj} not zeroed in Window 2!"
                # Experts 2 and 3 must be non-zero
                for e_act in (2, 3):
                    assert unpacked["gate"][e_act].abs().max().item() > 0.0

    print(
        "[L1 Case 5] PASS packed grad bitwise equivalent (single-mb, GAS=2, cross-window lazy zeroing, scale=1/8, tp=1,2)"
    )


def test_case6_invalidate_weight_derived_caches_correctness():
    """Case 6: in-place pool mutation + invalidate vs legacy reload (share=True/False, 1-layer & 2-layer)."""
    E, H, I, top_k, qlen = 4, 128, 128, 2, 16
    p2l = torch.arange(E, dtype=torch.int64)
    cpu = _make_cpu(1, 4)

    for share_bwd in (True, False):
        for num_layers in (1, 2):
            base_w = [
                {
                    "gate": _rand_bf16((E, I, H), seed=600 + l * 10),
                    "up": _rand_bf16((E, I, H), seed=601 + l * 10),
                    "down": _rand_bf16((E, H, I), seed=602 + l * 10),
                }
                for l in range(num_layers)
            ]
            delta_w = [
                {
                    "gate": _rand_bf16((E, I, H), seed=650 + l * 10, scale=0.04),
                    "up": _rand_bf16((E, I, H), seed=651 + l * 10, scale=0.04),
                    "down": _rand_bf16((E, H, I), seed=652 + l * 10, scale=0.04),
                }
                for l in range(num_layers)
            ]
            b1 = [_make_batch(qlen, H, E, top_k, seed=700 + l * 10) for l in range(num_layers)]
            b2 = [_make_batch(qlen, H, E, top_k, seed=750 + l * 10) for l in range(num_layers)]

            # 1) Run packed stack completely back-to-back (so for 1-layer share=True, bwd_bb_owner_layer stays == layer_idx)
            pak_layers = [
                _make_moe(
                    cpu,
                    E=E,
                    H=H,
                    I=I,
                    top_k=top_k,
                    max_len=qlen,
                    layer_idx=l,
                    packed=True,
                    share_backward_bb=share_bwd,
                    weights=base_w[l],
                    p2l_map=p2l,
                )
                for l in range(num_layers)
            ]
            pak_grads = [_register_packed_grads(m, 1) for m in pak_layers]

            # Step 1 forward & backward (reverse order as in real multi-layer backprop)
            for l in range(num_layers):
                _run_fwd(pak_layers[l], b1[l][0], b1[l][2], b1[l][3], True)
            pak_s1_dx = {}
            for l in reversed(range(num_layers)):
                dx, _ = _run_bwd(pak_layers[l], b1[l][1], b1[l][3], 0, 0, 0, False, 1.0)
                pak_s1_dx[l] = dx
            if share_bwd:
                # Exercise submit_backward_repack() -> wait_backward_repack() on OLD weights;
                # bwd_bb_owner_layer remains == 0 holding STALE step-1 backward BB.
                pak_layers[0].submit_backward_repack()
                pak_layers[0].wait_backward_repack()

            # Simulate in-place AdamW step directly on packed forward pool + invalidate.
            # No repack runs between pool mutation and invalidate: if invalidate fails to reset
            # bwd_bb_owner_layer (share=True) or repack (share=False), step 2 will read STALE weights!
            updated_row_w = []
            for l in range(num_layers):
                upd = {}
                for proj in ("gate", "up", "down"):
                    # Apply exact packed addition corresponding to row-major w + delta
                    pool_view = _pool_as_bf16_tensor(pak_layers[l], proj, 0)
                    delta_packed = torch.empty_like(pool_view)
                    pak_layers[l].pack_pool_buffer(delta_w[l][proj].data_ptr(), delta_packed.data_ptr(), proj, 0)
                    pool_view.add_(delta_packed)
                    # Record exact updated logical row-major tensor for legacy reference
                    upd[proj] = (base_w[l][proj] + delta_w[l][proj]).contiguous()
                updated_row_w.append(upd)
                pak_layers[l].invalidate_weight_derived_caches()

            # Step 2 forward & backward on packed
            pak_s2 = {}
            for l in range(num_layers):
                pak_s2[(l, "fwd")] = _run_fwd(pak_layers[l], b2[l][0], b2[l][2], b2[l][3], True)
            for l in reversed(range(num_layers)):
                dx, dr = _run_bwd(pak_layers[l], b2[l][1], b2[l][3], 0, 0, 0, False, 1.0)
                pak_s2[(l, "dx")] = dx
                pak_s2[(l, "dr")] = dr
                pak_s2[(l, "grads")] = _unpack_tp_grads(pak_layers[l], pak_grads[l], E, H, I)
            if share_bwd:
                # Also verify invalidate_weight_derived_caches() directly joins an in-flight async repack
                pak_layers[0].submit_backward_repack()
                pak_layers[0].invalidate_weight_derived_caches()

            # 2) Run legacy reference with identical initial weights -> step 1 -> reload updated weights -> step 2
            # Use distinct layer_idx offset so shared pool starts clean
            leg_layers = [
                _make_moe(
                    cpu,
                    E=E,
                    H=H,
                    I=I,
                    top_k=top_k,
                    max_len=qlen,
                    layer_idx=50 + l,
                    packed=False,
                    share_backward_bb=share_bwd,
                    weights=base_w[l],
                    p2l_map=p2l,
                )
                for l in range(num_layers)
            ]
            leg_grads = [
                {
                    "gate": torch.zeros((E, I, H), dtype=torch.bfloat16),
                    "up": torch.zeros((E, I, H), dtype=torch.bfloat16),
                    "down": torch.zeros((E, H, I), dtype=torch.bfloat16),
                }
                for _ in range(num_layers)
            ]
            for l in range(num_layers):
                _run_fwd(leg_layers[l], b1[l][0], b1[l][2], b1[l][3], True)
            for l in reversed(range(num_layers)):
                _run_bwd(
                    leg_layers[l],
                    b1[l][1],
                    b1[l][3],
                    leg_grads[l]["gate"].data_ptr(),
                    leg_grads[l]["up"].data_ptr(),
                    leg_grads[l]["down"].data_ptr(),
                    False,
                    1.0,
                )
            for l in range(num_layers):
                leg_layers[l].set_base_weight_pointers(
                    updated_row_w[l]["gate"].data_ptr(),
                    updated_row_w[l]["up"].data_ptr(),
                    updated_row_w[l]["down"].data_ptr(),
                )
                leg_layers[l].load_weights()

            for l in range(num_layers):
                out_l = _run_fwd(leg_layers[l], b2[l][0], b2[l][2], b2[l][3], True)
                _raw_bits_equal(pak_s2[(l, "fwd")], out_l, f"case6 share={share_bwd} nL={num_layers} L{l} s2 fwd")
            for l in reversed(range(num_layers)):
                dx_l, dr_l = _run_bwd(
                    leg_layers[l],
                    b2[l][1],
                    b2[l][3],
                    leg_grads[l]["gate"].data_ptr(),
                    leg_grads[l]["up"].data_ptr(),
                    leg_grads[l]["down"].data_ptr(),
                    False,
                    1.0,
                )
                _raw_bits_equal(pak_s2[(l, "dx")], dx_l, f"case6 share={share_bwd} nL={num_layers} L{l} s2 dx")
                _raw_bits_equal(pak_s2[(l, "dr")], dr_l, f"case6 share={share_bwd} nL={num_layers} L{l} s2 dr")
                for proj in ("gate", "up", "down"):
                    _raw_bits_equal(
                        pak_s2[(l, "grads")][proj],
                        leg_grads[l][proj],
                        f"case6 share={share_bwd} nL={num_layers} L{l} s2 grad_{proj}",
                    )
            # Sanity check: verify step 2 dx actually reflects mutated weights (differs from stale weights)
            if num_layers == 1:
                assert not torch.equal(pak_s2[(0, "dx")].view(torch.uint16), pak_s1_dx[0].view(torch.uint16))

    print("[L1 Case 6] PASS invalidate_weight_derived_caches (share=True/False x 1-layer/2-layer, bitwise identical)")


def test_case7_invalidate_raises_on_nonempty_cache_stack():
    """Case 7: invalidate_weight_derived_caches throws when cache_stack_top_ != 0."""
    cpu = _make_cpu(1, 4)
    E, H, I, top_k, qlen = 4, 64, 64, 2, 8
    weights = {
        "gate": _rand_bf16((E, I, H), seed=700),
        "up": _rand_bf16((E, I, H), seed=701),
        "down": _rand_bf16((E, H, I), seed=702),
    }
    p2l = torch.arange(E, dtype=torch.int64)
    moe = _make_moe(
        cpu,
        E=E,
        H=H,
        I=I,
        top_k=top_k,
        max_len=qlen,
        layer_idx=77,
        packed=True,
        share_backward_bb=True,
        weights=weights,
        p2l_map=p2l,
    )
    pak_grads = _register_packed_grads(moe, 1)
    x, dy, ids, routes = _make_batch(qlen, H, E, top_k, seed=710)

    # Push forward activation cache
    _run_fwd(moe, x, ids, routes, save=True)
    with pytest.raises(RuntimeError) as exc:
        moe.invalidate_weight_derived_caches()
    assert "cache" in str(exc.value).lower(), f"Expected cache stack error, got: {exc.value}"

    # Consume cache via backward, then invalidate must succeed
    _run_bwd(moe, dy, routes, 0, 0, 0, False, 1.0)
    assert pak_grads[0]["gate"].numel() > 0
    moe.invalidate_weight_derived_caches()
    print("[L1 Case 7] PASS invalidate_weight_derived_caches rejects non-empty cache stack and succeeds after pop")


def _load_real_layer0_weights(model_dir: str) -> tuple[dict[str, torch.Tensor], bool]:
    idx_path = Path(model_dir) / "model.safetensors.index.json" if model_dir else None
    if idx_path is not None and idx_path.is_file():
        from safetensors import safe_open

        weight_map = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        E, H, I = 128, 2048, 768
        gate = torch.empty((E, I, H), dtype=torch.bfloat16)
        up = torch.empty((E, I, H), dtype=torch.bfloat16)
        down = torch.empty((E, H, I), dtype=torch.bfloat16)
        shard_to_keys: dict[str, list[tuple[int, str, str]]] = {}
        for e in range(E):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                key = f"model.layers.0.mlp.experts.{e}.{proj}.weight"
                shard_to_keys.setdefault(weight_map[key], []).append((e, proj, key))
        for shard, items in shard_to_keys.items():
            with safe_open(str(Path(model_dir) / shard), framework="pt", device="cpu") as sf:
                for e, proj, key in items:
                    t = sf.get_tensor(key).to(torch.bfloat16).contiguous()
                    if proj == "gate_proj":
                        gate[e].copy_(t)
                    elif proj == "up_proj":
                        up[e].copy_(t)
                    else:
                        down[e].copy_(t)
        return {"gate": gate, "up": up, "down": down}, True

    # Deterministic fallback when 30B checkpoint is not present on host
    return {
        "gate": _rand_bf16((128, 768, 2048), seed=800),
        "up": _rand_bf16((128, 768, 2048), seed=801),
        "down": _rand_bf16((128, 2048, 768), seed=802),
    }, False


def test_case8_real_30b_layer0_48threads_bitwise():
    """Case 8: Qwen3-30B-A3B real layer 0 (E=128, H=2048, I=768, top8, qlen=4096, 48 threads) bitwise equivalence."""
    E, H, I, top_k, qlen, threads = 128, 2048, 768, 8, 4096, 48
    model_dir = os.environ.get("KT_TEST_30B_MODEL_DIR", "")
    weights, is_real = _load_real_layer0_weights(model_dir)
    p2l = torch.arange(E, dtype=torch.int64)
    x, dy, ids, routes = _make_batch(qlen, H, E, top_k, seed=8080)

    cpu = _make_cpu(1, threads)
    # Run legacy first, then release buffers before constructing packed to keep peak RAM modest
    leg = _make_moe(
        cpu,
        E=E,
        H=H,
        I=I,
        top_k=top_k,
        max_len=qlen,
        layer_idx=80,
        packed=False,
        share_backward_bb=True,
        weights=weights,
        p2l_map=p2l,
    )
    leg_grads = {
        "gate": torch.empty((E, I, H), dtype=torch.bfloat16),
        "up": torch.empty((E, I, H), dtype=torch.bfloat16),
        "down": torch.empty((E, H, I), dtype=torch.bfloat16),
    }
    out_l = _run_fwd(leg, x, ids, routes, True)
    dx_l, dr_l = _run_bwd(
        leg,
        dy,
        routes,
        leg_grads["gate"].data_ptr(),
        leg_grads["up"].data_ptr(),
        leg_grads["down"].data_ptr(),
        False,
        0.5,
    )
    del leg
    gc.collect()

    pak = _make_moe(
        cpu,
        E=E,
        H=H,
        I=I,
        top_k=top_k,
        max_len=qlen,
        layer_idx=81,
        packed=True,
        share_backward_bb=True,
        weights=weights,
        p2l_map=p2l,
    )
    pak_grads = _register_packed_grads(pak, 1, poison_val=3.5)
    out_p = _run_fwd(pak, x, ids, routes, True)
    dx_p, dr_p = _run_bwd(pak, dy, routes, 0, 0, 0, False, 0.5)
    unpacked = _unpack_tp_grads(pak, pak_grads, E, H, I)

    _raw_bits_equal(out_p, out_l, "case8 30B L0 fwd")
    _raw_bits_equal(dx_p, dx_l, "case8 30B L0 dx")
    _raw_bits_equal(dr_p, dr_l, "case8 30B L0 dr")
    for proj in ("gate", "up", "down"):
        _raw_bits_equal(unpacked[proj], leg_grads[proj], f"case8 30B L0 grad_{proj}")

    print(
        f"[L1 Case 8] PASS 30B L0 real_weights={is_real} threads={threads} "
        f"fwd={_tensor_sha256(out_p)[:16]} dx={_tensor_sha256(dx_p)[:16]} "
        f"g_gate={_tensor_sha256(unpacked['gate'])[:16]} g_up={_tensor_sha256(unpacked['up'])[:16]} "
        f"g_down={_tensor_sha256(unpacked['down'])[:16]}"
    )


def _read_vm_rss_bytes() -> int:
    with open("/proc/self/status", "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("VmRSS not found in /proc/self/status")


def test_case9_destructor_frees_pool_no_leak():
    """Case 9: construct & destroy packed MOE 20x; RSS growth must be < 1 single proj pool size."""
    E, H, I, top_k, max_len = 32, 2048, 768, 4, 16
    single_pool_bytes = (
        E * I * H * 2
    )  # 100,663,296 B = 96 MiB per proj pool (3 pools = 288 MiB/iter, ~5.6 GiB over 20 iters)
    cpu = _make_cpu(1, 4)

    def _one_cycle(layer_id: int) -> None:
        moe = _make_moe(
            cpu,
            E=E,
            H=H,
            I=I,
            top_k=top_k,
            max_len=max_len,
            layer_idx=layer_id,
            packed=True,
            share_backward_bb=True,
            load=False,
        )
        # Touch every page of all 3 forward pools so OS physically maps RSS
        for proj in ("gate", "up", "down"):
            view = _pool_as_bf16_tensor(moe, proj, 0)
            view[::2048].fill_(1.0)
        del view
        del moe
        gc.collect()

    # Warm up shared pools & allocator once before baseline snapshot
    _one_cycle(90)
    rss_before = _read_vm_rss_bytes()
    for i in range(20):
        _one_cycle(91 + i)
    rss_after = _read_vm_rss_bytes()
    delta = rss_after - rss_before
    print(
        f"[L1 Case 9] rss_before={rss_before / (1024**2):.1f} MiB "
        f"rss_after={rss_after / (1024**2):.1f} MiB delta={delta / (1024**2):.1f} MiB "
        f"limit={single_pool_bytes / (1024**2):.1f} MiB"
    )
    assert (
        delta < single_pool_bytes
    ), f"Memory leak detected: 20 construct/destroy cycles grew RSS by {delta} B >= 1 pool ({single_pool_bytes} B)"


_WRAPPER_CPUS: dict[int, object] = {}


def _build_sft_wrapper_layer(
    *,
    layer_idx: int = 0,
    E: int = 4,
    H: int = 128,
    I: int = 128,
    top_k: int = 2,
    tp: int = 1,
    storage: str = "packed",
    weights: dict[str, torch.Tensor] | None = None,
    p2l: torch.Tensor | None = None,
    share_backward_bb: bool = True,
):
    from types import SimpleNamespace
    from kt_kernel.sft.amx import AMXSFTMoEWrapper
    from kt_kernel.sft.arch import MOEArchConfig

    backend = AMXSFTMoEWrapper(
        layer_idx=layer_idx,
        num_experts=E,
        num_experts_per_tok=top_k,
        hidden_size=H,
        moe_intermediate_size=I,
        num_gpu_experts=0,
        cpuinfer_threads=4,
        threadpool_count=tp,
        weight_path="",
        chunked_prefill_size=16,
        lora_rank=0,
        lora_alpha=0.0,
        lora_dropout=0.0,
        max_cache_depth=1,
        method="AMXBF16_SFT",
        full_weight_grad=True,
        full_weight_storage=storage,
    )
    if tp not in _WRAPPER_CPUS:
        _WRAPPER_CPUS[tp] = _make_cpu(tp, 4)
    backend.cpu_infer = _WRAPPER_CPUS[tp]
    backend.share_backward_bb = share_backward_bb
    w_src = (
        weights
        if weights is not None
        else {
            "gate": _rand_bf16((E, I, H), seed=9000 + layer_idx * 10 + 0),
            "up": _rand_bf16((E, I, H), seed=9000 + layer_idx * 10 + 1),
            "down": _rand_bf16((E, H, I), seed=9000 + layer_idx * 10 + 2),
        }
    )
    p2l_map = p2l if p2l is not None else torch.arange(E, dtype=torch.int64, device="cpu")
    backend.load_weights_from_tensors(w_src["gate"], w_src["up"], w_src["down"], p2l_map)
    if storage == "packed":
        backend.init_full_weight_grad_buffers()
    else:
        backend.init_full_weight_grad_buffers(w_src["gate"], w_src["up"], w_src["down"])
    del w_src, weights
    moe_cfg = MOEArchConfig(
        moe_layer_attr="mlp",
        router_attr="gate",
        experts_attr="experts",
        weight_names=("gate_proj", "up_proj", "down_proj"),
        expert_num=E,
        intermediate_size=I,
        num_experts_per_tok=top_k,
    )
    return SimpleNamespace(
        layer_idx=layer_idx,
        hidden_size=H,
        moe_config=moe_cfg,
        _full_weight_grad=True,
        wrapper=backend,
        lora_experts=None,
        _fused_expert_lora_params=None,
    )


def _tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(memoryview(t.detach().cpu().contiguous().view(torch.uint8).numpy())).hexdigest()


def test_case10_packed_param_view_and_moe_lifetime():
    """Case 10: 1-D zero-copy pool Parameter, exact ptr/nbytes, strong ref keeps pool alive after wrapper deletion."""
    layer = _build_sft_wrapper_layer(layer_idx=0, E=4, H=128, I=128, tp=1, storage="packed")
    backend = layer.wrapper
    snapshots = {}
    kept_params = {}
    for proj, short_proj in (("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down")):
        ptr, nbytes = backend.moe.forward_weight_pool(short_proj, 0)
        param = getattr(backend, f"{proj}_buf")
        assert isinstance(param, torch.nn.Parameter)
        assert param.ndim == 1 and param.dtype == torch.bfloat16 and param.device.type == "cpu"
        assert int(param.data_ptr()) == int(ptr)
        assert int(param.numel()) * 2 == int(nbytes)
        snapshots[proj] = _tensor_sha256(param)
        kept_params[proj] = param

    # Re-initializing packed parameters must be refused (stable identity contract).
    with pytest.raises(RuntimeError, match="already initialized"):
        backend.init_full_weight_grad_buffers()

    # Fallback MOE recreation in update_base_weights must be refused.
    orig_moe = backend.moe
    backend.moe = object()
    try:
        with pytest.raises(RuntimeError, match="forbidden"):
            backend.update_base_weights()
    finally:
        backend.moe = orig_moe

    # Drop wrapper, layer, and explicit moe ref; pool must remain intact while Parameters (and detached views) survive.
    del orig_moe, backend, layer
    gc.collect()
    detached = {}
    for proj, param in kept_params.items():
        assert _tensor_sha256(param) == snapshots[proj]
        detached[proj] = param.detach()
    del kept_params
    gc.collect()
    for proj, view in detached.items():
        assert _tensor_sha256(view) == snapshots[proj]
    print("[L1 Case 10] PASS packed Parameter zero-copy view and C++ MOE lifetime (incl. detached view)")


def test_case11_no_rowmajor_bf16_cpu_tensors_in_gc():
    """Case 11: after packed init, gc.get_objects() contains zero [E, I, H] or [E, H, I] BF16 CPU tensors."""
    # Unique dimensions not reused by any earlier test in this module.
    E, H, I = 7, 160, 96
    layer = _build_sft_wrapper_layer(layer_idx=0, E=E, H=H, I=I, tp=1, storage="packed")
    assert layer.wrapper.gate_proj is None and layer.wrapper.up_proj is None and layer.wrapper.down_proj is None
    gc.collect()
    forbidden = {(E, I, H), (E, H, I)}
    stray = []
    for obj in gc.get_objects():
        if type(obj) in (torch.Tensor, torch.nn.Parameter):
            try:
                if obj.device.type == "cpu" and obj.dtype == torch.bfloat16 and tuple(obj.shape) in forbidden:
                    stray.append(tuple(obj.shape))
            except Exception:
                continue
    assert not stray, f"Found stray row-major BF16 CPU expert tensors in gc: {stray}"
    assert layer.wrapper.gate_proj_buf.shape == (E * I * H,)
    print(f"[L1 Case 11] PASS zero stray row-major BF16 CPU tensors for E={E}, H={H}, I={I}")


def test_case12_checkpoint_roundtrip_and_cross_layout():
    """Case 12: packed->packed, packed->legacy, legacy->packed roundtrip (tp=1 and tp=2) matches safetensors SHA256."""
    import json
    import tempfile
    from types import SimpleNamespace
    from safetensors import safe_open
    from kt_kernel.sft.checkpoint import FULL_WEIGHT_INDEX_NAME
    from kt_kernel.sft.lora import load_kt_moe_from_adapter, save_kt_moe_to_adapter

    for tp in (1, 2):
        E, H, I = 4, 128, 128
        p2l = torch.tensor([2, 0, 3, 1], dtype=torch.int64)
        orig = {
            "gate": _rand_bf16((E, I, H), seed=1200 + tp),
            "up": _rand_bf16((E, I, H), seed=1210 + tp),
            "down": _rand_bf16((E, H, I), seed=1220 + tp),
        }
        expected_sha = {f"{k}_proj": _tensor_sha256(v) for k, v in orig.items()}
        with tempfile.TemporaryDirectory() as tmp:
            pk_dir = os.path.join(tmp, f"packed_tp{tp}")
            lg_dir = os.path.join(tmp, f"legacy_tp{tp}")
            pk_src = _build_sft_wrapper_layer(
                layer_idx=0, E=E, H=H, I=I, tp=tp, storage="packed", weights=orig, p2l=p2l
            )
            save_kt_moe_to_adapter(SimpleNamespace(_kt_wrappers=[pk_src]), pk_dir)

            idx = json.loads(open(os.path.join(pk_dir, FULL_WEIGHT_INDEX_NAME), encoding="utf-8").read())
            layout = idx["layout"]
            assert layout["storage"] == "packed" and layout["tp_count"] == tp and layout["expert_num"] == E
            assert layout["backend"] == "AMXBF16_SFT" and layout["pool_format_version"] == 1
            assert layout["projections"] == {"gate_proj": [I, H], "up_proj": [I, H], "down_proj": [H, I]}
            assert len(layout["physical_to_logical_map_sha256"]) == 64

            shard_path = os.path.join(pk_dir, idx["layers"]["0"]["file"])
            with safe_open(shard_path, framework="pt", device="cpu") as fh:
                for pname, exp in expected_sha.items():
                    assert _tensor_sha256(fh.get_tensor(pname)) == exp

            # packed -> packed (verify parameter identity and pool pointer remain stable)
            zeros = {k: torch.zeros_like(v) for k, v in orig.items()}
            pk_dst = _build_sft_wrapper_layer(
                layer_idx=0, E=E, H=H, I=I, tp=tp, storage="packed", weights=zeros, p2l=p2l
            )
            ids_before = [id(p) for _, p in pk_dst.wrapper.iter_full_weight_named_params()]
            ptrs_before = [p.data_ptr() for _, p in pk_dst.wrapper.iter_full_weight_named_params()]
            load_kt_moe_from_adapter(SimpleNamespace(_kt_wrappers=[pk_dst]), pk_dir)
            assert [id(p) for _, p in pk_dst.wrapper.iter_full_weight_named_params()] == ids_before
            assert [p.data_ptr() for _, p in pk_dst.wrapper.iter_full_weight_named_params()] == ptrs_before
            out_g, out_u, out_d = (
                torch.empty_like(orig["gate"]),
                torch.empty_like(orig["up"]),
                torch.empty_like(orig["down"]),
            )
            pk_dst.wrapper.unpack_full_weights_into(out_g, out_u, out_d)
            for got, ref in ((out_g, orig["gate"]), (out_u, orig["up"]), (out_d, orig["down"])):
                _raw_bits_equal(got, ref, f"packed->packed tp={tp}")

            # packed -> legacy
            lg_dst = _build_sft_wrapper_layer(layer_idx=0, E=E, H=H, I=I, tp=1, storage="legacy", weights=zeros)
            load_kt_moe_from_adapter(SimpleNamespace(_kt_wrappers=[lg_dst]), pk_dir)
            for k in ("gate", "up", "down"):
                _raw_bits_equal(getattr(lg_dst.wrapper, f"{k}_proj_buf"), orig[k], f"packed->legacy tp={tp} {k}")

            # legacy -> packed
            save_kt_moe_to_adapter(SimpleNamespace(_kt_wrappers=[lg_dst]), lg_dir)
            pk_from_lg = _build_sft_wrapper_layer(
                layer_idx=0, E=E, H=H, I=I, tp=tp, storage="packed", weights=zeros, p2l=p2l
            )
            load_kt_moe_from_adapter(SimpleNamespace(_kt_wrappers=[pk_from_lg]), lg_dir)
            pk_from_lg.wrapper.unpack_full_weights_into(out_g, out_u, out_d)
            for got, ref in ((out_g, orig["gate"]), (out_u, orig["up"]), (out_d, orig["down"])):
                _raw_bits_equal(got, ref, f"legacy->packed tp={tp}")

    print("[L1 Case 12] PASS checkpoint roundtrip packed->packed, packed->legacy, legacy->packed (tp=1,2)")


def test_case13_layout_fingerprint_rejects_mismatched_optimizer_state():
    """Case 13: layout fingerprint mismatch and legacy 3-D optimizer state are rejected with readable errors."""
    import copy
    import json
    import tempfile
    from types import SimpleNamespace
    from kt_kernel.sft.checkpoint import (
        FULL_WEIGHT_INDEX_NAME,
        save_full_weight_checkpoint,
        validate_full_weight_optimizer_state,
    )

    E, H, I = 4, 128, 128
    pk_layer = _build_sft_wrapper_layer(layer_idx=0, E=E, H=H, I=I, tp=1, storage="packed")
    lg_layer = _build_sft_wrapper_layer(layer_idx=0, E=E, H=H, I=I, tp=1, storage="legacy")
    with tempfile.TemporaryDirectory() as tmp:
        pk_dir = os.path.join(tmp, "packed")
        lg_dir = os.path.join(tmp, "legacy")
        save_full_weight_checkpoint([pk_layer], pk_dir)
        save_full_weight_checkpoint([lg_layer], lg_dir)

        # Matching packed index & matching 1-D optimizer state passes.
        pk_params = [p for _, p in pk_layer.wrapper.iter_full_weight_named_params()]
        good_opt = {
            "state": {
                i: {"exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.zeros_like(p)} for i, p in enumerate(pk_params)
            },
            "param_groups": [{"params": list(range(len(pk_params)))}],
        }
        validate_full_weight_optimizer_state([pk_layer], pk_dir, optimizer_state_dict=good_opt)

        # Legacy checkpoint index (storage='legacy') rejected for packed runtime.
        with pytest.raises(ValueError, match="layout fingerprint mismatch"):
            validate_full_weight_optimizer_state([pk_layer], lg_dir)

        # Matching index paired with legacy 3-D optimizer tensor shape yields readable error.
        bad_opt_3d = {
            "state": {0: {"exp_avg": torch.zeros((E, I, H), dtype=torch.bfloat16)}},
            "param_groups": [{"params": [0, 1, 2]}],
        }
        with pytest.raises(ValueError, match="legacy 3-D row-major"):
            validate_full_weight_optimizer_state([pk_layer], pk_dir, optimizer_state_dict=bad_opt_3d)

        # Legacy index lacking 'layout' key rejected for packed runtime.
        idx_path = os.path.join(pk_dir, FULL_WEIGHT_INDEX_NAME)
        orig_idx = json.loads(open(idx_path, encoding="utf-8").read())
        no_layout = copy.deepcopy(orig_idx)
        no_layout.pop("layout")
        open(idx_path, "w", encoding="utf-8").write(json.dumps(no_layout))
        with pytest.raises(ValueError, match="predates the 'layout' field"):
            validate_full_weight_optimizer_state([pk_layer], pk_dir)

        # Mutated tp_count / pool_format_version / physical_to_logical_map_sha256 all rejected.
        for field, bad_val in (
            ("tp_count", 2),
            ("pool_format_version", 99),
            ("physical_to_logical_map_sha256", "0" * 64),
        ):
            mut = copy.deepcopy(orig_idx)
            mut["layout"][field] = bad_val
            open(idx_path, "w", encoding="utf-8").write(json.dumps(mut))
            with pytest.raises(ValueError, match=field):
                validate_full_weight_optimizer_state([pk_layer], pk_dir)

    print("[L1 Case 13] PASS layout fingerprint and legacy 3-D optimizer state rejections")


def test_case14_invalid_python_packed_config_raises_value_error():
    """Case 14: invalid kt_full_weight_storage combinations raise clear ValueError."""
    from kt_kernel.sft.amx import AMXSFTMoEWrapper
    from kt_kernel.sft.config import KTConfig

    # Unknown storage value
    with pytest.raises(ValueError, match="kt_full_weight_storage"):
        KTConfig(kt_backend="AMXBF16", kt_train_mode="full", kt_full_weight_storage="invalid")
    # lora_rank > 0 (LoRA / hybrid in KTConfig and explicit lora_rank>0 on AMXSFTMoEWrapper)
    with pytest.raises(ValueError, match="lora_rank"):
        KTConfig(kt_backend="AMXBF16", kt_train_mode="lora", kt_lora_rank=8, kt_full_weight_storage="packed")
    with pytest.raises(ValueError, match="lora_rank"):
        KTConfig(kt_backend="AMXBF16", kt_train_mode="hybrid", kt_lora_rank=8, kt_full_weight_storage="packed")
    with pytest.raises(ValueError, match="lora_rank"):
        AMXSFTMoEWrapper(
            layer_idx=0,
            num_experts=2,
            num_experts_per_tok=1,
            hidden_size=64,
            moe_intermediate_size=64,
            num_gpu_experts=0,
            cpuinfer_threads=2,
            threadpool_count=1,
            weight_path="",
            chunked_prefill_size=8,
            lora_rank=8,
            lora_alpha=16.0,
            full_weight_grad=True,
            method="AMXBF16_SFT",
            full_weight_storage="packed",
        )
    # kt_num_gpu_experts > 0
    with pytest.raises(ValueError, match="kt_num_gpu_experts"):
        KTConfig(kt_backend="AMXBF16", kt_train_mode="full", kt_num_gpu_experts=1, kt_full_weight_storage="packed")
    # Non-AMXBF16 backend
    with pytest.raises(ValueError, match="AMXBF16"):
        KTConfig(kt_backend="AMXINT4", kt_train_mode="full", kt_full_weight_storage="packed")
    with pytest.raises(ValueError, match="AMXBF16"):
        KTConfig(kt_backend="AMXBF16_SkipLoRA", kt_train_mode="full", kt_full_weight_storage="packed")
    # Forbidden environment variables
    for env_key, env_val in (("KT_SHM_HUB", "1"), ("KT_GPU_EXPERTS", "1"), ("KT_DEBUG_DUMP_DIR", "/tmp/kt_dbg")):
        prev = os.environ.get(env_key)
        os.environ[env_key] = env_val
        try:
            with pytest.raises(ValueError, match=env_key):
                KTConfig(kt_backend="AMXBF16", kt_train_mode="full", kt_full_weight_storage="packed")
        finally:
            if prev is None:
                os.environ.pop(env_key, None)
            else:
                os.environ[env_key] = prev

    print("[L1 Case 14] PASS invalid Python packed configs raise ValueError (10 checks)")


def test_case15_parameter_names_tp1_and_tp2():
    """Case 15: tp=1 matches legacy parameter names verbatim; tp=2 appends .tp0 and .tp1."""
    from types import SimpleNamespace
    import torch.nn as nn
    from kt_kernel.sft.lora import get_kt_named_trainable_params

    class _DummyModel(nn.Module):
        def __init__(self, wrappers):
            super().__init__()
            self._kt_wrappers = wrappers

    lg_names = [
        n
        for n, _ in get_kt_named_trainable_params(
            _DummyModel([_build_sft_wrapper_layer(layer_idx=2, tp=1, storage="legacy")])
        )
    ]
    pk1_names = [
        n
        for n, _ in get_kt_named_trainable_params(
            _DummyModel([_build_sft_wrapper_layer(layer_idx=2, tp=1, storage="packed")])
        )
    ]
    pk2_names = [
        n
        for n, _ in get_kt_named_trainable_params(
            _DummyModel([_build_sft_wrapper_layer(layer_idx=2, tp=2, storage="packed")])
        )
    ]

    expected_tp1 = [
        "kt.layers.2.experts.base.gate_proj",
        "kt.layers.2.experts.base.up_proj",
        "kt.layers.2.experts.base.down_proj",
    ]
    expected_tp2 = [
        "kt.layers.2.experts.base.gate_proj.tp0",
        "kt.layers.2.experts.base.gate_proj.tp1",
        "kt.layers.2.experts.base.up_proj.tp0",
        "kt.layers.2.experts.base.up_proj.tp1",
        "kt.layers.2.experts.base.down_proj.tp0",
        "kt.layers.2.experts.base.down_proj.tp1",
    ]
    assert lg_names == expected_tp1
    assert pk1_names == lg_names
    assert pk2_names == expected_tp2
    print("[L1 Case 15] PASS parameter names exact match for tp=1 and .tp0/.tp1 for tp=2")


def _run_one_synthetic_adamw_step(layers: list) -> tuple[torch.optim.Optimizer, dict]:
    params = [p for layer in layers for _, p in layer.wrapper.iter_full_weight_named_params()]
    opt = torch.optim.AdamW(params, lr=1e-4)
    for idx, p in enumerate(params):
        p.grad = _rand_bf16(tuple(p.shape), seed=16000 + idx, scale=0.02)
    opt.step()
    opt.zero_grad(set_to_none=True)
    return opt, opt.state_dict()


def test_case16_resume_legacy_optimizer_into_packed_rejected_before_step():
    """Case 16 (negative: legacy->packed resume): resuming legacy checkpoint + optimizer state into packed mode fails before step 1."""
    import tempfile
    from types import SimpleNamespace
    from kt_kernel.sft.lora import load_kt_moe_from_adapter, save_kt_moe_to_adapter

    E, H, I = 4, 128, 128
    with tempfile.TemporaryDirectory() as tmp:
        lg_layers = [_build_sft_wrapper_layer(layer_idx=l, E=E, H=H, I=I, tp=1, storage="legacy") for l in range(2)]
        _, lg_opt_sd = _run_one_synthetic_adamw_step(lg_layers)
        save_kt_moe_to_adapter(SimpleNamespace(_kt_wrappers=lg_layers), tmp)
        opt_path = os.path.join(tmp, "optimizer.pt")
        torch.save(lg_opt_sd, opt_path)

        # Path A: Trainer flow (load_kt_moe_from_adapter -> load_state_dict -> first forward update_base_weights)
        pk_layers_a = [_build_sft_wrapper_layer(layer_idx=l, E=E, H=H, I=I, tp=1, storage="packed") for l in range(2)]
        load_kt_moe_from_adapter(SimpleNamespace(_kt_wrappers=pk_layers_a), tmp)
        pk_params_a = [p for layer in pk_layers_a for _, p in layer.wrapper.iter_full_weight_named_params()]
        pk_opt_a = torch.optim.AdamW(pk_params_a, lr=1e-4)
        pk_opt_a.load_state_dict(torch.load(opt_path, map_location="cpu", weights_only=True))
        with pytest.raises(ValueError) as exc_a:
            pk_layers_a[0].wrapper.update_base_weights()
        msg_a = str(exc_a.value)
        assert "layout" in msg_a.lower() and "layer 0" in msg_a and "gate_proj" in msg_a
        assert f"({E * I * H},)" in msg_a and f"({E}, {I}, {H})" in msg_a

        # Path B: direct optimizer.step() without calling update_base_weights() first
        pk_layers_b = [_build_sft_wrapper_layer(layer_idx=l, E=E, H=H, I=I, tp=1, storage="packed") for l in range(2)]
        load_kt_moe_from_adapter(SimpleNamespace(_kt_wrappers=pk_layers_b), tmp)
        pk_params_b = [p for layer in pk_layers_b for _, p in layer.wrapper.iter_full_weight_named_params()]
        before_shas = [_tensor_sha256(p) for p in pk_params_b]
        pk_opt_b = torch.optim.AdamW(pk_params_b, lr=1e-4)
        pk_opt_b.load_state_dict(torch.load(opt_path, map_location="cpu", weights_only=True))
        for p in pk_params_b:
            p.grad = torch.ones_like(p)
        with pytest.raises(ValueError) as exc_b:
            pk_opt_b.step()
        msg_b = str(exc_b.value)
        assert "layout" in msg_b.lower() and "layer 0" in msg_b and "gate_proj" in msg_b
        # Weights must remain completely untouched because rejection happened before step execution
        assert [_tensor_sha256(p) for p in pk_params_b] == before_shas

        # Parameter-only cross-layout load (no optimizer.load_state_dict) must still work and train cleanly
        pk_layers_c = [_build_sft_wrapper_layer(layer_idx=l, E=E, H=H, I=I, tp=1, storage="packed") for l in range(2)]
        load_kt_moe_from_adapter(SimpleNamespace(_kt_wrappers=pk_layers_c), tmp)
        pk_params_c = [p for layer in pk_layers_c for _, p in layer.wrapper.iter_full_weight_named_params()]
        pk_opt_c = torch.optim.AdamW(pk_params_c, lr=1e-4)
        for layer in pk_layers_c:
            layer.wrapper.update_base_weights()
        for step_idx in range(2):
            for p in pk_params_c:
                p.grad = torch.full_like(p, 0.01 * (step_idx + 1))
            pk_opt_c.step()
            pk_opt_c.zero_grad(set_to_none=True)
            for layer in pk_layers_c:
                layer.wrapper.update_base_weights()

    print(
        "[L1 Case 16] PASS legacy optimizer resume into packed rejected before step (both paths) + param-only allowed"
    )


def test_case17_resume_packed_optimizer_into_legacy_rejected_before_step():
    """Case 17 (negative: packed->legacy resume): resuming packed checkpoint + optimizer state into legacy mode fails before step 1."""
    import tempfile
    from types import SimpleNamespace
    from kt_kernel.sft.lora import load_kt_moe_from_adapter, save_kt_moe_to_adapter

    E, H, I = 4, 128, 128
    with tempfile.TemporaryDirectory() as tmp:
        pk_layers = [_build_sft_wrapper_layer(layer_idx=l, E=E, H=H, I=I, tp=1, storage="packed") for l in range(2)]
        _, pk_opt_sd = _run_one_synthetic_adamw_step(pk_layers)
        save_kt_moe_to_adapter(SimpleNamespace(_kt_wrappers=pk_layers), tmp)
        opt_path = os.path.join(tmp, "optimizer.pt")
        torch.save(pk_opt_sd, opt_path)

        # Path A: Trainer flow (update_base_weights before forward)
        lg_layers_a = [_build_sft_wrapper_layer(layer_idx=l, E=E, H=H, I=I, tp=1, storage="legacy") for l in range(2)]
        load_kt_moe_from_adapter(SimpleNamespace(_kt_wrappers=lg_layers_a), tmp)
        lg_params_a = [p for layer in lg_layers_a for _, p in layer.wrapper.iter_full_weight_named_params()]
        lg_opt_a = torch.optim.AdamW(lg_params_a, lr=1e-4)
        lg_opt_a.load_state_dict(torch.load(opt_path, map_location="cpu", weights_only=True))
        with pytest.raises(ValueError) as exc_a:
            lg_layers_a[0].wrapper.update_base_weights()
        msg_a = str(exc_a.value)
        assert "layout" in msg_a.lower() and "layer 0" in msg_a and "gate_proj" in msg_a
        assert f"({E}, {I}, {H})" in msg_a and f"({E * I * H},)" in msg_a

        # Path B: direct optimizer.step() without update_base_weights() first
        lg_layers_b = [_build_sft_wrapper_layer(layer_idx=l, E=E, H=H, I=I, tp=1, storage="legacy") for l in range(2)]
        load_kt_moe_from_adapter(SimpleNamespace(_kt_wrappers=lg_layers_b), tmp)
        lg_params_b = [p for layer in lg_layers_b for _, p in layer.wrapper.iter_full_weight_named_params()]
        before_shas = [_tensor_sha256(p) for p in lg_params_b]
        lg_opt_b = torch.optim.AdamW(lg_params_b, lr=1e-4)
        lg_opt_b.load_state_dict(torch.load(opt_path, map_location="cpu", weights_only=True))
        for p in lg_params_b:
            p.grad = torch.ones_like(p)
        with pytest.raises(ValueError) as exc_b:
            lg_opt_b.step()
        msg_b = str(exc_b.value)
        assert "layout" in msg_b.lower() and "layer 0" in msg_b and "gate_proj" in msg_b
        assert [_tensor_sha256(p) for p in lg_params_b] == before_shas

        # Parameter-only cross-layout load (no optimizer.load_state_dict) must still work and train cleanly
        lg_layers_c = [_build_sft_wrapper_layer(layer_idx=l, E=E, H=H, I=I, tp=1, storage="legacy") for l in range(2)]
        load_kt_moe_from_adapter(SimpleNamespace(_kt_wrappers=lg_layers_c), tmp)
        lg_params_c = [p for layer in lg_layers_c for _, p in layer.wrapper.iter_full_weight_named_params()]
        lg_opt_c = torch.optim.AdamW(lg_params_c, lr=1e-4)
        for layer in lg_layers_c:
            layer.wrapper.update_base_weights()
        for step_idx in range(2):
            for p in lg_params_c:
                p.grad = torch.full_like(p, 0.01 * (step_idx + 1))
            lg_opt_c.step()
            lg_opt_c.zero_grad(set_to_none=True)
            for layer in lg_layers_c:
                layer.wrapper.update_base_weights()

    print(
        "[L1 Case 17] PASS packed optimizer resume into legacy rejected before step (both paths) + param-only allowed"
    )


def test_case18_packed_pool_alias_broken_raises_and_benchmark():
    """Case 18 (negative: broken packed pool alias): mutating param.data = clone raises in update_base_weights; benchmark alias check overhead."""
    import time

    E, H, I = 4, 128, 128
    layer = _build_sft_wrapper_layer(layer_idx=3, E=E, H=H, I=I, tp=1, storage="packed")
    backend = layer.wrapper

    # Baseline valid update_base_weights passes and benchmark alias assertion latency
    backend.update_base_weights()
    iters = 2000
    t0 = time.perf_counter()
    for _ in range(iters):
        backend._assert_packed_pool_aliases()
    dt_us_per_layer = (time.perf_counter() - t0) * 1e6 / iters
    dt_us_48_layers = dt_us_per_layer * 48.0

    # Break alias via param.data = clone() on up_proj
    orig_data = backend.up_proj_buf.data
    try:
        backend.up_proj_buf.data = backend.up_proj_buf.data.clone()
        with pytest.raises(RuntimeError) as exc_clone:
            backend.update_base_weights()
        msg = str(exc_clone.value)
        assert "Layer 3" in msg and "up_proj" in msg and "no longer aliases" in msg
    finally:
        backend.up_proj_buf.data = orig_data

    # Break alias via sliced view (same data_ptr, wrong numel / storage size)
    orig_gate = backend.gate_proj_buf.data
    try:
        backend.gate_proj_buf.data = orig_gate[:32]
        with pytest.raises(RuntimeError) as exc_slice:
            backend.update_base_weights()
        assert "Layer 3" in str(exc_slice.value) and "gate_proj" in str(exc_slice.value)
    finally:
        backend.gate_proj_buf.data = orig_gate

    # Restore valid state and re-verify
    layer2 = _build_sft_wrapper_layer(layer_idx=4, E=E, H=H, I=I, tp=1, storage="packed")
    layer2.wrapper.update_base_weights()
    # Replacing attribute gate_proj_buf with a separate Parameter must also raise
    orig_param = layer2.wrapper.gate_proj_buf
    try:
        layer2.wrapper.gate_proj_buf = torch.nn.Parameter(orig_param.detach().clone())
        with pytest.raises(RuntimeError, match="gate_proj_buf attribute was replaced"):
            layer2.wrapper.update_base_weights()
    finally:
        layer2.wrapper.gate_proj_buf = orig_param

    print(
        f"[L1 Case 18] PASS broken pool alias rejected in update_base_weights; "
        f"overhead={dt_us_per_layer:.2f} us/layer ({dt_us_48_layers:.1f} us for 48 layers)"
    )


def _read_self_uss_bytes() -> int:
    try:
        pc, pd = 0, 0
        with open("/proc/self/smaps_rollup", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("Private_Clean:"):
                    pc = int(line.split()[1]) * 1024
                elif line.startswith("Private_Dirty:"):
                    pd = int(line.split()[1]) * 1024
        return pc + pd
    except OSError:
        return _read_vm_rss_bytes()


def test_case19_packed_resume_no_extra_staging_copy():
    """Case 19 (positive: packed resume peak memory): packed save -> packed resume never allocates >1 layer temporary buffer during load."""
    import tempfile
    from types import SimpleNamespace
    from kt_kernel.sft.lora import load_kt_moe_from_adapter, save_kt_moe_to_adapter

    # 4 layers x (E=32, H=1024, I=512): 32 MiB/proj = 96 MiB/layer, 384 MiB total.
    # Each projection is 32 MiB (mmap threshold), so USS reflects physical pages cleanly.
    num_layers = 4
    E, H, I = 32, 1024, 512
    single_proj_bytes = E * I * H * 2
    single_layer_bytes = 3 * single_proj_bytes

    with tempfile.TemporaryDirectory() as tmp:
        src_layers = [
            _build_sft_wrapper_layer(layer_idx=l, E=E, H=H, I=I, tp=1, storage="packed") for l in range(num_layers)
        ]
        _, opt_sd = _run_one_synthetic_adamw_step(src_layers)
        expected_shas = {
            (l, name): _tensor_sha256(p)
            for l, layer in enumerate(src_layers)
            for name, p in layer.wrapper.iter_full_weight_named_params()
        }
        save_kt_moe_to_adapter(SimpleNamespace(_kt_wrappers=src_layers), tmp)
        opt_path = os.path.join(tmp, "optimizer.pt")
        torch.save(opt_sd, opt_path)
        del src_layers, opt_sd
        gc.collect()

        zero_w = {
            "gate": torch.zeros((E, I, H), dtype=torch.bfloat16),
            "up": torch.zeros((E, I, H), dtype=torch.bfloat16),
            "down": torch.zeros((E, H, I), dtype=torch.bfloat16),
        }
        dst_layers = [
            _build_sft_wrapper_layer(layer_idx=l, E=E, H=H, I=I, tp=1, storage="packed", weights=zero_w)
            for l in range(num_layers)
        ]
        del zero_w
        gc.collect()

        # Record known resident storage keys (packed pools + packed grad buffers)
        known_storages: set[tuple[int, int]] = set()
        for layer in dst_layers:
            for _, p in layer.wrapper.iter_full_weight_named_params():
                st = p.untyped_storage()
                known_storages.add((int(st.data_ptr()), int(st.nbytes())))
            for grads in layer.wrapper._packed_proj_grads.values():
                for g in grads:
                    st = g.untyped_storage()
                    known_storages.add((int(st.data_ptr()), int(st.nbytes())))

        uss_before = _read_self_uss_bytes()
        observed_samples: list[dict] = []

        for layer in dst_layers:
            backend = layer.wrapper
            orig_reload = backend.reload_packed_full_weights_from_tensors

            def _make_spy(b, fn):
                def _spy(gate_src, up_src, down_src):
                    # Inventory all non-resident CPU BF16 tensors >= 1 MiB alive at peak of layer load
                    live_temp: dict[tuple[int, int], tuple[tuple[int, ...], int]] = {}
                    for obj in gc.get_objects():
                        if type(obj) in (torch.Tensor, torch.nn.Parameter):
                            try:
                                if obj.device.type != "cpu" or obj.dtype != torch.bfloat16:
                                    continue
                                st = obj.untyped_storage()
                                key = (int(st.data_ptr()), int(st.nbytes()))
                                if key in known_storages or key[1] < 1024 * 1024:
                                    continue
                                live_temp[key] = (tuple(obj.shape), key[1])
                            except Exception:
                                continue
                    total_temp = sum(sz for _, sz in live_temp.values())
                    max_single = max((sz for _, sz in live_temp.values()), default=0)
                    uss_now = _read_self_uss_bytes()
                    observed_samples.append(
                        {
                            "layer": b.layer_idx,
                            "temp_count": len(live_temp),
                            "total_temp_bytes": total_temp,
                            "max_single_bytes": max_single,
                            "uss_bytes": uss_now,
                        }
                    )
                    return fn(gate_src, up_src, down_src)

                return _spy

            backend.reload_packed_full_weights_from_tensors = _make_spy(backend, orig_reload)

        load_kt_moe_from_adapter(SimpleNamespace(_kt_wrappers=dst_layers), tmp)
        gc.collect()
        uss_after = _read_self_uss_bytes()

        assert len(observed_samples) == num_layers
        max_live_temp = max(s["total_temp_bytes"] for s in observed_samples)
        max_single_temp = max(s["max_single_bytes"] for s in observed_samples)
        peak_uss = max(s["uss_bytes"] for s in observed_samples)
        peak_uss_delta = peak_uss - uss_before

        # Strictly <= 1 layer (3 projs direct from get_tensor; zero staging copy!)
        assert (
            max_single_temp <= single_proj_bytes
        ), f"Single temp tensor {max_single_temp} B exceeded 1 projection ({single_proj_bytes} B)"
        assert (
            max_live_temp <= single_layer_bytes
        ), f"Live temp tensors during load ({max_live_temp} B) exceeded 1 layer ({single_layer_bytes} B): {observed_samples}"

        # After load, zero stray row-major BF16 tensors remain
        forbidden = {(E, I, H), (E, H, I)}
        stray = []
        for obj in gc.get_objects():
            if type(obj) in (torch.Tensor, torch.nn.Parameter):
                try:
                    if obj.device.type == "cpu" and obj.dtype == torch.bfloat16 and tuple(obj.shape) in forbidden:
                        stray.append(tuple(obj.shape))
                except Exception:
                    continue
        assert not stray, f"Stray row-major BF16 tensors after packed load: {stray}"

        # Restore matching packed optimizer state -> update_base_weights + optimizer.step succeed cleanly
        dst_params = [p for layer in dst_layers for _, p in layer.wrapper.iter_full_weight_named_params()]
        dst_opt = torch.optim.AdamW(dst_params, lr=1e-4)
        dst_opt.load_state_dict(torch.load(opt_path, map_location="cpu", weights_only=True))
        for layer in dst_layers:
            layer.wrapper.update_base_weights()
        for l, layer in enumerate(dst_layers):
            for name, p in layer.wrapper.iter_full_weight_named_params():
                assert _tensor_sha256(p) == expected_shas[(l, name)], f"Layer {l} {name} mismatch after packed resume"
        for p in dst_params:
            p.grad = torch.full_like(p, 0.01)
        dst_opt.step()
        dst_opt.zero_grad(set_to_none=True)
        for layer in dst_layers:
            layer.wrapper.update_base_weights()

    print(
        f"[L1 Case 19] PASS packed save/resume no extra staging copy: "
        f"single_layer={single_layer_bytes / (1024**2):.1f} MiB, "
        f"max_live_temp={max_live_temp / (1024**2):.1f} MiB, "
        f"max_single={max_single_temp / (1024**2):.1f} MiB, "
        f"peak_uss_delta={peak_uss_delta / (1024**2):.1f} MiB, "
        f"after_uss_delta={(uss_after - uss_before) / (1024**2):.1f} MiB"
    )


def main() -> int:
    tests = [
        test_case1_pack_unpack_pool_buffer_roundtrip,
        test_case2_unpack_forward_weights_to_full_bf16,
        test_case3_invalid_packed_config_rejected,
        test_case4_forward_weight_pool_layout_and_alignment,
        test_case5_packed_grad_bitwise_equivalent,
        test_case6_invalidate_weight_derived_caches_correctness,
        test_case7_invalidate_raises_on_nonempty_cache_stack,
        test_case8_real_30b_layer0_48threads_bitwise,
        test_case9_destructor_frees_pool_no_leak,
        test_case10_packed_param_view_and_moe_lifetime,
        test_case11_no_rowmajor_bf16_cpu_tensors_in_gc,
        test_case12_checkpoint_roundtrip_and_cross_layout,
        test_case13_layout_fingerprint_rejects_mismatched_optimizer_state,
        test_case14_invalid_python_packed_config_raises_value_error,
        test_case15_parameter_names_tp1_and_tp2,
        test_case16_resume_legacy_optimizer_into_packed_rejected_before_step,
        test_case17_resume_packed_optimizer_into_legacy_rejected_before_step,
        test_case18_packed_pool_alias_broken_raises_and_benchmark,
        test_case19_packed_resume_no_extra_staging_copy,
    ]
    for fn in tests:
        fn()
    print(f"PHASE1_L1_LAYOUT_PASS cases={len(tests)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
