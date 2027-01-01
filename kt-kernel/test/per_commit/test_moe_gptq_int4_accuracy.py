#!/usr/bin/env python
# coding=utf-8
"""GPTQ INT4 MoE accuracy tests for KT-Kernel backends."""

import importlib.util
import json
import os
import sys
import types
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))
if os.environ.get("KT_KERNEL_EXT_DIR"):
    sys.path.insert(0, os.environ["KT_KERNEL_EXT_DIR"])

register_cpu_ci(est_time=120, suite="default")

import pytest
import torch
import kt_kernel_ext

KT_KERNEL_ROOT = Path(__file__).resolve().parents[2]

expert_num = 8
hidden_size = 256
intermediate_size = 512
num_experts_per_tok = 2
max_len = 128
group_size = 128
validation_iter = 3
CPUINFER_PARAM = 16


def load_amx_utils():
    pkg_root = KT_KERNEL_ROOT / "python"
    utils_root = pkg_root / "utils"

    if "kt_kernel" not in sys.modules:
        kt_kernel_pkg = types.ModuleType("kt_kernel")
        kt_kernel_pkg.__path__ = [str(pkg_root)]
        kt_kernel_pkg.kt_kernel_ext = kt_kernel_ext
        sys.modules["kt_kernel"] = kt_kernel_pkg

    if "kt_kernel_ext" not in sys.modules:
        sys.modules["kt_kernel_ext"] = kt_kernel_ext

    if "kt_kernel.utils" not in sys.modules:
        utils_pkg = types.ModuleType("kt_kernel.utils")
        utils_pkg.__path__ = [str(utils_root)]
        sys.modules["kt_kernel.utils"] = utils_pkg

    module_specs = [
        ("kt_kernel.experts_base", pkg_root / "experts_base.py"),
        ("kt_kernel.utils.loader", utils_root / "loader.py"),
        ("kt_kernel.utils.amx", utils_root / "amx.py"),
    ]
    for module_name, module_path in module_specs:
        if module_name in sys.modules:
            continue
        spec = importlib.util.spec_from_file_location(module_name, module_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        assert spec.loader is not None
        spec.loader.exec_module(module)

    return sys.modules["kt_kernel.utils.amx"]


def gptq_sym_int4_quantize(weight_bf16):
    """Quantize [N, K] BF16 weight to GPTQ symmetric int4 layout."""
    n, k = weight_bf16.shape
    assert k % 8 == 0
    assert k % group_size == 0

    weight_fp32 = weight_bf16.float()
    qweight = torch.zeros((k // 8, n), dtype=torch.int32)
    scales = torch.zeros((k // group_size, n), dtype=torch.float32)

    for ni in range(n):
        for g in range(k // group_size):
            k_start = g * group_size
            k_end = k_start + group_size
            block = weight_fp32[ni, k_start:k_end]
            amax = block.abs().max().item()
            scale = amax / 7.0 if amax > 0 else 1.0
            scales[g, ni] = scale

            for kk in range(k_start, k_end, 8):
                packed = 0
                for nib in range(8):
                    q = int(round(weight_fp32[ni, kk + nib].item() / scale)) + 8
                    q = max(0, min(15, q))
                    packed |= q << (nib * 4)
                if packed >= 2**31:
                    packed -= 2**32
                qweight[kk // 8, ni] = packed

    return qweight, scales


def gptq_sym_int4_dequantize(qweight, scales, out_features, in_features):
    """Dequantize GPTQ qweight/scales back to fp32 [N, K]."""
    result = torch.zeros((out_features, in_features), dtype=torch.float32)
    for ni in range(out_features):
        for g in range(in_features // group_size):
            scale = scales[g, ni].item()
            k_start = g * group_size
            k_end = k_start + group_size
            for kk in range(k_start, k_end, 8):
                packed = int(qweight[kk // 8, ni].item())
                for nib in range(8):
                    result[ni, kk + nib] = (((packed >> (nib * 4)) & 0xF) - 8) * scale
    return result


def act_fn(x):
    return x / (1.0 + torch.exp(-x))


def mlp_torch(input_data, gate_proj, up_proj, down_proj):
    gate_buf = torch.mm(input_data, gate_proj.t())
    up_buf = torch.mm(input_data, up_proj.t())
    intermediate = act_fn(gate_buf) * up_buf
    return torch.mm(intermediate, down_proj.t())


def moe_torch(input_data, expert_ids, weights, gate_proj, up_proj, down_proj):
    cnts = expert_ids.new_zeros((expert_ids.shape[0], expert_num))
    cnts.scatter_(1, expert_ids, 1)
    tokens_per_expert = cnts.sum(dim=0)
    idxs = expert_ids.view(-1).argsort()
    sorted_tokens = input_data[idxs // expert_ids.shape[1]]
    outputs = []
    start_idx = 0
    for i, num_tokens in enumerate(tokens_per_expert):
        end_idx = start_idx + num_tokens
        if num_tokens == 0:
            continue
        tokens = sorted_tokens[start_idx:end_idx]
        out = mlp_torch(tokens, gate_proj[i], up_proj[i], down_proj[i])
        outputs.append(out)
        start_idx = end_idx
    outs = torch.cat(outputs, dim=0) if outputs else sorted_tokens.new_empty(0)
    new_x = torch.empty_like(outs)
    new_x[idxs] = outs
    return (new_x.view(*expert_ids.shape, -1).float().mul_(weights.unsqueeze(-1)).sum(1)).to(new_x.dtype)


def available_backends():
    backends = []
    if hasattr(kt_kernel_ext.moe, "AVX2GPTQInt4_MOE"):
        backends.append(("AVX2GPTQInt4_MOE", kt_kernel_ext.moe.AVX2GPTQInt4_MOE, 0.12))

    has_avx_vnni = False
    try:
        with open("/proc/cpuinfo", "r") as f:
            has_avx_vnni = any(("avx_vnni" in line or "avxvnni" in line) for line in f if line.startswith("flags"))
    except OSError:
        has_avx_vnni = False
    if hasattr(kt_kernel_ext.moe, "AVXVNNI256GPTQInt4_MOE") and has_avx_vnni:
        backends.append(("AVXVNNI256GPTQInt4_MOE", kt_kernel_ext.moe.AVXVNNI256GPTQInt4_MOE, 0.20))
    if hasattr(kt_kernel_ext.moe, "AVXVNNI256GPTQInt4Packed_MOE") and has_avx_vnni:
        backends.append(("AVXVNNI256GPTQInt4Packed_MOE", kt_kernel_ext.moe.AVXVNNI256GPTQInt4Packed_MOE, 0.20))
    if os.environ.get("KT_TEST_SYCL_GPTQ_INT4") == "1" and hasattr(kt_kernel_ext.moe, "SYCLGPTQInt4_MOE"):
        backends.append(("SYCLGPTQInt4_MOE", kt_kernel_ext.moe.SYCLGPTQInt4_MOE, 0.05))
    return backends


def avx2_cpu_infer(parts):
    pool = kt_kernel_ext.WorkerPoolConfig()
    pool.subpool_count = parts
    pool.subpool_numa_map = [0] * parts
    pool.subpool_thread_count = [2] * parts
    return kt_kernel_ext.CPUInfer(pool)


def run_backend_accuracy_test(backend_name, backend_cls, threshold, qlen_cases):
    torch.manual_seed(20260716)
    physical_to_logical_map = torch.tensor(range(expert_num), dtype=torch.int64).contiguous()
    # Keep the AVX2 split aligned regardless of the host's NUMA node count.
    cpu_infer = avx2_cpu_infer(2) if backend_name == "AVX2GPTQInt4_MOE" else kt_kernel_ext.CPUInfer(CPUINFER_PARAM)

    with torch.inference_mode():
        gate_bf16 = (torch.randn((expert_num, intermediate_size, hidden_size), dtype=torch.float32) / 10.0).to(
            torch.bfloat16
        )
        up_bf16 = (torch.randn((expert_num, intermediate_size, hidden_size), dtype=torch.float32) / 10.0).to(
            torch.bfloat16
        )
        down_bf16 = (torch.randn((expert_num, hidden_size, intermediate_size), dtype=torch.float32) / 10.0).to(
            torch.bfloat16
        )

        gate_qw_list, gate_scale_list = [], []
        up_qw_list, up_scale_list = [], []
        down_qw_list, down_scale_list = [], []

        for e in range(expert_num):
            qw, sc = gptq_sym_int4_quantize(gate_bf16[e])
            gate_qw_list.append(qw)
            gate_scale_list.append(sc)

            qw, sc = gptq_sym_int4_quantize(up_bf16[e])
            up_qw_list.append(qw)
            up_scale_list.append(sc)

            qw, sc = gptq_sym_int4_quantize(down_bf16[e])
            down_qw_list.append(qw)
            down_scale_list.append(sc)

        gate_qw = torch.stack(gate_qw_list).contiguous()
        gate_scales = torch.stack(gate_scale_list).contiguous()
        up_qw = torch.stack(up_qw_list).contiguous()
        up_scales = torch.stack(up_scale_list).contiguous()
        down_qw = torch.stack(down_qw_list).contiguous()
        down_scales = torch.stack(down_scale_list).contiguous()

        gate_deq = torch.stack(
            [
                gptq_sym_int4_dequantize(gate_qw_list[e], gate_scale_list[e], intermediate_size, hidden_size)
                for e in range(expert_num)
            ]
        )
        up_deq = torch.stack(
            [
                gptq_sym_int4_dequantize(up_qw_list[e], up_scale_list[e], intermediate_size, hidden_size)
                for e in range(expert_num)
            ]
        )
        down_deq = torch.stack(
            [
                gptq_sym_int4_dequantize(down_qw_list[e], down_scale_list[e], hidden_size, intermediate_size)
                for e in range(expert_num)
            ]
        )

        config = kt_kernel_ext.moe.MOEConfig(expert_num, num_experts_per_tok, hidden_size, intermediate_size, 0)
        config.max_len = max_len
        config.gate_proj = gate_qw.data_ptr()
        config.up_proj = up_qw.data_ptr()
        config.down_proj = down_qw.data_ptr()
        config.gate_scale = gate_scales.data_ptr()
        config.up_scale = up_scales.data_ptr()
        config.down_scale = down_scales.data_ptr()
        config.quant_config.bits = 4
        config.quant_config.group_size = group_size
        config.quant_config.zero_point = False
        config.pool = cpu_infer.backend_

        moe = backend_cls(config)
        cpu_infer.submit(moe.load_weights_task(physical_to_logical_map.data_ptr()))
        cpu_infer.sync()

        for qlen, fixed_experts in qlen_cases:
            print(f"\n--- {backend_name} (qlen={qlen}) ---")
            for i in range(validation_iter):
                if fixed_experts:
                    expert_ids = torch.tensor([[0, 1]] * qlen, dtype=torch.int64).contiguous()
                else:
                    expert_ids = torch.stack(
                        [torch.randperm(expert_num)[:num_experts_per_tok] for _ in range(qlen)]
                    ).contiguous()
                weights = torch.rand((qlen, num_experts_per_tok), dtype=torch.float32).contiguous()
                input_data = (
                    (torch.randn((qlen, hidden_size), dtype=torch.float32) / 100.0).to(torch.bfloat16).contiguous()
                )
                output = torch.empty((qlen, hidden_size), dtype=torch.bfloat16).contiguous()

                bsz_tensor = torch.tensor([qlen], dtype=torch.int32)
                cpu_infer.submit(
                    moe.forward_task(
                        bsz_tensor.data_ptr(),
                        num_experts_per_tok,
                        expert_ids.data_ptr(),
                        weights.data_ptr(),
                        input_data.data_ptr(),
                        output.data_ptr(),
                        False,
                    )
                )
                cpu_infer.sync()

                ref_output = moe_torch(input_data.float(), expert_ids, weights, gate_deq, up_deq, down_deq).to(
                    torch.bfloat16
                )
                diff = torch.mean(torch.abs(output.float() - ref_output.float())) / (
                    torch.mean(torch.abs(ref_output.float())) + 1e-8
                )
                print(f"  Iteration {i}: diff = {diff.item():.6f}")
                assert diff < threshold, f"{backend_name} accuracy test failed: diff={diff.item():.6f} >= {threshold}"


def test_gptq_int4_accuracy():
    backends = available_backends()
    if not backends:
        print("Skipping GPTQ INT4 accuracy tests: no GPTQ backend available")
        return

    for backend_name, backend_cls, threshold in backends:
        qlen_cases = [(1, False), (16, False)]
        if backend_name == "SYCLGPTQInt4_MOE":
            # Reuse one instance across decode, sparse/dense threshold edges,
            # dense prefill, and decode again to exercise scratch state changes.
            qlen_cases.extend([(32, True), (33, True), (40, True), (1, False)])
        run_backend_accuracy_test(backend_name, backend_cls, threshold, qlen_cases)


AVX2_GROUP_CASES = [
    (4, 256, 512, 1, "positive multiple of 8"),
    (32, 256, 512, 1, None),
    (12, 192, 384, 1, "positive multiple of 8"),
    (128, 192, 512, 1, "hidden_size=192"),
    # Two subpools split the down projection at 192, inside the second 128-value group.
    (128, 256, 384, 2, "per-TP intermediate_size=192"),
    (128, 256, 384, 1, None),
    (8, 256, 384, 2, None),
]


@pytest.mark.parametrize("gs,hidden,intermediate,parts,error", AVX2_GROUP_CASES)
def test_avx2_gptq_int4_group_alignment(gs, hidden, intermediate, parts, error):
    if not hasattr(kt_kernel_ext.moe, "AVX2GPTQInt4_MOE"):
        pytest.skip("AVX2 GPTQ INT4 backend not available")

    cpu_infer = avx2_cpu_infer(parts)
    config = kt_kernel_ext.moe.MOEConfig(2, 1, hidden, intermediate, 0)
    config.max_len = 8
    config.quant_config.bits = 4
    config.quant_config.group_size = gs
    config.pool = cpu_infer.backend_

    if error is None:
        kt_kernel_ext.moe.AVX2GPTQInt4_MOE(config)
    else:
        with pytest.raises(RuntimeError, match=error):
            kt_kernel_ext.moe.AVX2GPTQInt4_MOE(config)


def test_sycl_preflight_honors_oneapi_device_selector(monkeypatch):
    amx_utils = load_amx_utils()
    monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", "level_zero:0")
    monkeypatch.setattr(amx_utils.glob, "glob", lambda _: ["/dev/dri/renderD128"])
    monkeypatch.setattr(amx_utils.os, "access", lambda *_: False)

    amx_utils._preflight_sycl_device()


def test_sycl_preflight_rejects_inaccessible_render_nodes(monkeypatch):
    amx_utils = load_amx_utils()
    monkeypatch.delenv("ONEAPI_DEVICE_SELECTOR", raising=False)
    monkeypatch.setattr(amx_utils.glob, "glob", lambda _: ["/dev/dri/renderD128"])
    monkeypatch.setattr(amx_utils.os, "access", lambda *_: False)

    with pytest.raises(RuntimeError, match="ONEAPI_DEVICE_SELECTOR"):
        amx_utils._preflight_sycl_device()


def test_sycl_preflight_accepts_accessible_render_node(monkeypatch):
    amx_utils = load_amx_utils()
    monkeypatch.delenv("ONEAPI_DEVICE_SELECTOR", raising=False)
    monkeypatch.setattr(amx_utils.glob, "glob", lambda _: ["/dev/dri/renderD128"])
    monkeypatch.setattr(amx_utils.os, "access", lambda *_: True)

    amx_utils._preflight_sycl_device()


def test_sycl_preflight_accepts_missing_render_nodes(monkeypatch):
    amx_utils = load_amx_utils()
    monkeypatch.delenv("ONEAPI_DEVICE_SELECTOR", raising=False)
    monkeypatch.setattr(amx_utils.glob, "glob", lambda _: [])

    amx_utils._preflight_sycl_device()


@pytest.mark.parametrize(
    "build, backend, holds",
    [("xpu", "avx2", True), ("cpu", "avx2", False), ("xpu", "amx", False)],
    ids=["xpu-avx2", "other-build-avx2", "xpu-copying-backend"],
)
def test_the_avx2_moe_is_given_the_weights_it_borrows_on_xpu_builds(monkeypatch, build, backend, holds):
    """AVX2 RAWINT4 reads the per-expert weights in place. On an XPU build, queued and recorded work keeps the MoE
    alive after its wrapper is gone, so the wrapper hands the MoE the weights' owners to hold. Other builds, whose
    MoE constructors take the config only, and the backends that copy the weights are constructed as before."""
    amx_utils = load_amx_utils()
    made = []

    class Backend:
        def __init__(self, config, *borrowed):
            made.append(borrowed)

        def load_weights_task(self, expert_map_ptr):
            return "load"

    class Loader:
        def load_experts(self, base_key):
            per_expert = lambda make: [make() for _ in range(2)]  # noqa: E731
            weights = {n: per_expert(lambda: torch.zeros(64, dtype=torch.uint8)) for n in ("gate", "up", "down")}
            for n in ("gate", "up", "down"):
                weights[n + "_scale"] = per_expert(lambda: torch.zeros(64, 2, dtype=torch.bfloat16))
            return weights

        def close_all_handles(self):
            pass

    class Config(types.SimpleNamespace):
        def __init__(self, *args):
            super().__init__(quant_config=types.SimpleNamespace())

    monkeypatch.setattr(amx_utils, "MOEConfig", Config)
    monkeypatch.setattr(amx_utils, "AVX2RawInt4_MOE", Backend if backend == "avx2" else object())
    monkeypatch.setattr(amx_utils, "_select_rawint4_backend", lambda group_size: Backend)
    monkeypatch.setattr(amx_utils, "_MOE_HOLDS_BORROWED", build == "xpu", raising=False)
    wrapper = object.__new__(amx_utils.NativeMoEWrapper)
    wrapper.__dict__.update(
        loader=Loader(),
        method="RAWINT4",
        weight_path=None,
        layer_idx=0,
        num_experts=2,
        num_experts_per_tok=1,
        hidden_size=64,
        moe_intermediate_size=64,
        gpu_experts_mask=torch.zeros(2, dtype=torch.bool),
        cpu_infer=types.SimpleNamespace(backend_=None, submit=lambda task: None, sync=lambda: None),
        chunked_prefill_size=8,
        swiglu_limit=0.0,
    )
    wrapper.load_weights(torch.arange(2, dtype=torch.int64))

    if holds:
        assert len(made) == 1 and len(made[0]) == 1, made
        gate, up, down = made[0][0]
        assert gate is wrapper.gate_weights and up is wrapper.up_weights and down is wrapper.down_weights
    else:
        assert made == [()], made


def test_gptq_int4_backend_selection_falls_back_to_avx2_for_large_group_size(monkeypatch):
    amx_utils = load_amx_utils()
    fake_avx2_backend = object()
    fake_avxvnni_backend = object()

    monkeypatch.setattr(amx_utils, "AVX2GPTQInt4_MOE", fake_avx2_backend)
    monkeypatch.setattr(amx_utils, "AVXVNNI256GPTQInt4_MOE", fake_avxvnni_backend)
    monkeypatch.setattr(amx_utils, "_HAS_AVX2_GPTQ_INT4_SUPPORT", True)
    monkeypatch.setattr(amx_utils, "_HAS_AVXVNNI256_GPTQ_INT4_SUPPORT", True)
    # Pinned off: this test exercises the pre-unpacked-backend routing only.
    monkeypatch.setattr(amx_utils, "_HAS_AVXVNNI256_PACKED_GPTQ_INT4_SUPPORT", False)
    monkeypatch.setattr(amx_utils, "_HOST_HAS_AVX_VNNI", True)
    monkeypatch.delenv("KT_GPTQ_INT4_BACKEND", raising=False)

    assert amx_utils._select_gptq_int4_backend(512) is fake_avx2_backend
    assert amx_utils._select_gptq_int4_backend(128) is fake_avxvnni_backend


def test_gptq_int4_backend_selection_rejects_forced_avxvnni_with_large_group_size(monkeypatch):
    amx_utils = load_amx_utils()

    monkeypatch.setattr(amx_utils, "_HAS_AVXVNNI256_GPTQ_INT4_SUPPORT", True)
    monkeypatch.setattr(amx_utils, "_HOST_HAS_AVX_VNNI", True)
    monkeypatch.setenv("KT_GPTQ_INT4_BACKEND", "avxvnni")

    with pytest.raises(RuntimeError, match="group_size=512 is unsupported"):
        amx_utils._select_gptq_int4_backend(512)


def test_gptq_int4_backend_selection_prefers_packed_backend(monkeypatch):
    amx_utils = load_amx_utils()
    fake_avx2_backend = object()
    fake_avxvnni_backend = object()
    fake_packed_backend = object()

    monkeypatch.setattr(amx_utils, "AVX2GPTQInt4_MOE", fake_avx2_backend)
    monkeypatch.setattr(amx_utils, "AVXVNNI256GPTQInt4_MOE", fake_avxvnni_backend)
    monkeypatch.setattr(amx_utils, "AVXVNNI256GPTQInt4Packed_MOE", fake_packed_backend)
    monkeypatch.setattr(amx_utils, "_HAS_AVX2_GPTQ_INT4_SUPPORT", True)
    monkeypatch.setattr(amx_utils, "_HAS_AVXVNNI256_GPTQ_INT4_SUPPORT", True)
    monkeypatch.setattr(amx_utils, "_HAS_AVXVNNI256_PACKED_GPTQ_INT4_SUPPORT", True)
    monkeypatch.setattr(amx_utils, "_HOST_HAS_AVX_VNNI", True)
    monkeypatch.delenv("KT_GPTQ_INT4_BACKEND", raising=False)

    # Default: the packed (int4-resident) backend wins, including group sizes
    # beyond the pre-unpacked VNNI backend's 256 cap.
    assert amx_utils._select_gptq_int4_backend(128) is fake_packed_backend
    assert amx_utils._select_gptq_int4_backend(512) is fake_packed_backend

    # Forced values: avxvnni keeps the pre-unpacked backend (escape hatch),
    # packed forces the packed backend, avx2 forces the plain AVX2 backend.
    monkeypatch.setenv("KT_GPTQ_INT4_BACKEND", "avxvnni")
    assert amx_utils._select_gptq_int4_backend(128) is fake_avxvnni_backend
    monkeypatch.setenv("KT_GPTQ_INT4_BACKEND", "packed")
    assert amx_utils._select_gptq_int4_backend(512) is fake_packed_backend
    monkeypatch.setenv("KT_GPTQ_INT4_BACKEND", "avx2")
    assert amx_utils._select_gptq_int4_backend(128) is fake_avx2_backend


def test_gptq_int4_backend_selection_packed_falls_back_without_vnni(monkeypatch):
    amx_utils = load_amx_utils()
    fake_avx2_backend = object()

    monkeypatch.setattr(amx_utils, "AVX2GPTQInt4_MOE", fake_avx2_backend)
    monkeypatch.setattr(amx_utils, "_HAS_AVX2_GPTQ_INT4_SUPPORT", True)
    monkeypatch.setattr(amx_utils, "_HAS_AVXVNNI256_PACKED_GPTQ_INT4_SUPPORT", True)
    monkeypatch.setattr(amx_utils, "_HOST_HAS_AVX_VNNI", False)
    monkeypatch.delenv("KT_GPTQ_INT4_BACKEND", raising=False)

    assert amx_utils._select_gptq_int4_backend(128) is fake_avx2_backend


def test_gptq_int4_backend_selection_rejects_forced_packed_with_bad_group_size(monkeypatch):
    amx_utils = load_amx_utils()

    monkeypatch.setattr(amx_utils, "_HAS_AVXVNNI256_PACKED_GPTQ_INT4_SUPPORT", True)
    monkeypatch.setattr(amx_utils, "_HOST_HAS_AVX_VNNI", True)
    monkeypatch.setenv("KT_GPTQ_INT4_BACKEND", "packed")

    with pytest.raises(RuntimeError, match="group_size=4096 is unsupported"):
        amx_utils._select_gptq_int4_backend(4096)
    with pytest.raises(RuntimeError, match="group_size=100 is unsupported"):
        amx_utils._select_gptq_int4_backend(100)


@pytest.mark.parametrize("setting,mode", [("1", None), ("1", "late28"), ("yes", "hot")])
def test_xmx_vnni_requires_hot_prefill(monkeypatch, setting, mode):
    amx_utils = load_amx_utils()
    monkeypatch.setenv("KT_SYCL_XMX_VNNI_PREFILL", setting)
    if mode is None:
        monkeypatch.delenv("KT_SYCL_NPU_PREFILL", raising=False)
    else:
        monkeypatch.setenv("KT_SYCL_NPU_PREFILL", mode)
    with pytest.raises(ValueError, match="KT_SYCL_XMX_VNNI_PREFILL"):
        amx_utils._xmx_npu_requested("/unused", (), None)


def test_xmx_npu_prefill_requires_profile_shape_and_build(monkeypatch, tmp_path):
    monkeypatch.delenv("KT_SYCL_XMX_VNNI_PREFILL", raising=False)
    amx_utils = load_amx_utils()
    shape = (256, 8, 2048, 512, 2048, 1)
    config = dict(
        model_type="qwen3_5_moe",
        text_config=dict(num_hidden_layers=40),
        quantization_config=dict(quant_method="gptq", bits=4, group_size=128, sym=True, desc_act=False),
    )
    (tmp_path / "config.json").write_text(json.dumps(config))

    class Xmx:
        pass

    monkeypatch.delitem(sys.modules, "sglang.srt.server_args", raising=False)
    monkeypatch.setattr(amx_utils, "_select_sycl_int4_backend", lambda: Xmx)
    monkeypatch.delenv("KT_SYCL_NPU_PREFILL", raising=False)
    monkeypatch.delenv("KT_SYCL_XMX_PROFILE", raising=False)
    assert amx_utils._xmx_npu_requested(tmp_path, shape, None) is None
    monkeypatch.setenv("KT_SYCL_NPU_PREFILL", "hot")
    with pytest.raises(ValueError, match="panther-lake"):
        amx_utils._xmx_npu_requested(tmp_path, shape, None)
    monkeypatch.setenv("KT_SYCL_XMX_PROFILE", "panther-lake")
    monkeypatch.setenv("KT_SYCL_XMX_GRAPH", "1")
    with pytest.raises(ValueError, match="graph disabled"):
        amx_utils._xmx_npu_requested(tmp_path, shape, None)
    monkeypatch.setenv("KT_SYCL_XMX_GRAPH", "0")
    with pytest.raises(RuntimeError, match="CPUINFER_USE_INTEL_NPU=1"):
        amx_utils._xmx_npu_requested(tmp_path, shape, None)
    monkeypatch.setattr(Xmx, "enable_hot_npu_prefill", lambda self: None, raising=False)
    assert amx_utils._xmx_npu_requested(tmp_path, shape, None) == "hot"
    assert amx_utils._xmx_npu_requested(tmp_path, (*shape[:4], 1024, 1), None) == "hot"
    with pytest.raises(ValueError, match="chunk 1024/2048"):
        amx_utils._xmx_npu_requested(tmp_path, (*shape[:4], 512, 1), None)
    monkeypatch.setenv("KT_SYCL_NPU_PREFILL", "late28")
    with pytest.raises(ValueError, match="must be hot or unset"):
        amx_utils._xmx_npu_requested(tmp_path, shape, None)


def test_only_xmx_hot_allows_single_token_cuda_graph(monkeypatch, tmp_path):
    monkeypatch.delenv("KT_SYCL_XMX_VNNI_PREFILL", raising=False)
    amx_utils = load_amx_utils()
    shape = (256, 8, 2048, 512, 2048, 1)
    config = dict(
        model_type="qwen3_5_moe",
        text_config=dict(num_hidden_layers=40),
        quantization_config=dict(quant_method="gptq", bits=4, group_size=128, sym=True, desc_act=False),
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    args = types.SimpleNamespace(
        max_running_requests=1,
        kt_num_gpu_experts=8,
        tp_size=1,
        pp_size=1,
        dp_size=1,
        speculative_algorithm=None,
        disable_cuda_graph=False,
        cuda_graph_bs=[1],
        cuda_graph_max_bs=1,
        enable_piecewise_cuda_graph=False,
        enable_eplb=False,
    )
    monkeypatch.setitem(
        sys.modules, "sglang.srt.server_args", types.SimpleNamespace(get_global_server_args=lambda: args)
    )
    xmx = types.SimpleNamespace(enable_hot_npu_prefill=True)
    monkeypatch.setattr(amx_utils, "_select_sycl_int4_backend", lambda: xmx)
    monkeypatch.setenv("KT_SYCL_XMX_PROFILE", "panther-lake")
    monkeypatch.setenv("KT_SYCL_XMX_GRAPH", "0")
    monkeypatch.setenv("KT_SYCL_NPU_PREFILL", "hot")
    assert amx_utils._xmx_npu_requested(tmp_path, shape, None) == "hot"
    for key, value in [
        ("cuda_graph_bs", [1, 2]),
        ("cuda_graph_bs", None),
        ("cuda_graph_max_bs", 2),
        ("enable_piecewise_cuda_graph", True),
        ("speculative_algorithm", "NEXTN"),
        ("max_running_requests", 2),
        ("enable_eplb", True),
        ("kt_num_gpu_experts", 7),
        ("kt_gpu_experts_ratio", 0.1),
        ("kt_enable_dynamic_expert_update", True),
        ("kt_expert_placement_strategy", "frequency"),
    ]:
        with monkeypatch.context() as patch:
            patch.setattr(args, key, value, raising=False)
            with pytest.raises(ValueError, match="XMX NPU prefill"):
                amx_utils._xmx_npu_requested(tmp_path, shape, None)
    with pytest.raises(ValueError, match="chunk 2048"):
        amx_utils._xmx_npu_requested(tmp_path, (*shape[:4], 1024, 1), None)
    monkeypatch.setenv("KT_VNNI_NPU_PREFILL", "hot")
    with pytest.raises(ValueError, match="disable-cuda-graph"):
        amx_utils._vnni_npu_requested(tmp_path, shape, None)
    args.disable_cuda_graph = True
    assert amx_utils._xmx_npu_requested(tmp_path, shape, None) == "hot"


def test_vnni_npu_prefill_is_opt_in(monkeypatch):
    amx_utils = load_amx_utils()
    monkeypatch.delenv("KT_VNNI_NPU_PREFILL", raising=False)
    assert not amx_utils._vnni_npu_requested("/does-not-exist", (), None)
    monkeypatch.setenv("KT_VNNI_NPU_PREFILL", "auto")
    with pytest.raises(ValueError, match="must be hot or unset"):
        amx_utils._vnni_npu_requested("/does-not-exist", (), None)


def test_vnni_npu_prefill_checks_checkpoint_and_packed_build(monkeypatch, tmp_path):
    amx_utils = load_amx_utils()
    shape = (256, 8, 2048, 512, 2048, 1)
    config = dict(
        model_type="qwen3_5_moe",
        text_config=dict(num_hidden_layers=40),
        quantization_config=dict(quant_method="gptq", bits=4, group_size=128, sym=True, desc_act=False),
    )
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))

    class PackedWithNpu:
        pass

    monkeypatch.setenv("KT_VNNI_NPU_PREFILL", "1")
    monkeypatch.delitem(sys.modules, "sglang.srt.server_args", raising=False)
    monkeypatch.setattr(amx_utils, "AVXVNNI256GPTQInt4Packed_MOE", PackedWithNpu)
    monkeypatch.setattr(amx_utils, "_select_gptq_int4_backend", lambda _: PackedWithNpu)
    with pytest.raises(ValueError, match="must be hot or unset"):
        amx_utils._vnni_npu_requested(tmp_path, shape, None)
    monkeypatch.setenv("KT_VNNI_NPU_PREFILL", "hot")
    with pytest.raises(RuntimeError, match="CPUINFER_USE_INTEL_NPU=1"):
        amx_utils._vnni_npu_requested(tmp_path, shape, None)
    monkeypatch.setattr(PackedWithNpu, "enable_hot_npu_prefill", lambda self: None, raising=False)
    for chunk in (512, 1024, 2048):
        assert amx_utils._vnni_npu_requested(tmp_path, (*shape[:4], chunk, 1), None) == "hot"
    with pytest.raises(ValueError, match="chunk"):
        amx_utils._vnni_npu_requested(tmp_path, (*shape[:4], 1536, 1), None)
    with pytest.raises(ValueError, match="one NUMA pool"):
        amx_utils._vnni_npu_requested(tmp_path, (*shape[:-1], 2), None)
    with pytest.raises(ValueError, match="no deferred experts"):
        amx_utils._vnni_npu_requested(tmp_path, shape, 1)

    monkeypatch.setattr(amx_utils, "_select_gptq_int4_backend", lambda _: object())
    with pytest.raises(ValueError, match="KT_GPTQ_INT4_BACKEND=packed"):
        amx_utils._vnni_npu_requested(tmp_path, shape, None)
    monkeypatch.setattr(amx_utils, "AVXVNNI256GPTQInt4Packed_MOE", object)
    monkeypatch.setattr(amx_utils, "_select_gptq_int4_backend", lambda _: object)
    with pytest.raises(RuntimeError, match="CPUINFER_USE_INTEL_NPU=1"):
        amx_utils._vnni_npu_requested(tmp_path, shape, None)

    config["quantization_config"]["desc_act"] = True
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="symmetric GPTQ"):
        amx_utils._vnni_npu_requested(tmp_path, shape, None)


def test_gptq_int4_packed_backend_large_hidden_heap_staging(monkeypatch):
    """hidden_size > 2048 exercises the packed backend's heap staging path
    (k <= 2048 stages in L1-resident stack buffers; larger k auto-sizes a
    heap buffer, so no hidden/intermediate limit exists)."""
    packed = [(n, c, t) for (n, c, t) in available_backends() if n == "AVXVNNI256GPTQInt4Packed_MOE"]
    if not packed:
        pytest.skip("packed backend not available on this host")
    name, backend_cls, threshold = packed[0]
    monkeypatch.setattr(sys.modules[__name__], "hidden_size", 2176)  # > 2048 -> heap staging
    run_backend_accuracy_test(name, backend_cls, threshold, [(1, False), (16, False)])


def test_gptq_int4_packed_backend_nonaligned_task_split(monkeypatch):
    """hidden_size=544 with group_size=32 makes the down projection's output
    dimension not divisible by 64: the packed backend splits tasks at
    8-column jb-block granularity, so the remainder blocks distribute across
    tasks and every task still owns whole 8-column blocks."""
    packed = [(n, c, t) for (n, c, t) in available_backends() if n == "AVXVNNI256GPTQInt4Packed_MOE"]
    if not packed:
        pytest.skip("packed backend not available on this host")
    name, backend_cls, threshold = packed[0]
    mod = sys.modules[__name__]
    monkeypatch.setattr(mod, "hidden_size", 544)  # %32 == 0 but %64 != 0
    monkeypatch.setattr(mod, "group_size", 32)
    run_backend_accuracy_test(name, backend_cls, threshold, [(1, False), (16, False)])


if __name__ == "__main__":
    print("=" * 60)
    print("GPTQ INT4 MoE Accuracy Test")
    print("=" * 60)
    if hasattr(kt_kernel_ext.moe, "AVX2GPTQInt4_MOE"):
        for case in AVX2_GROUP_CASES:
            test_avx2_gptq_int4_group_alignment(*case)
    test_gptq_int4_accuracy()
    print("PASSED")
