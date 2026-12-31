import glob
import json
import os
import sys
import weakref
import torch
import ctypes
from typing import List, Optional

# Use relative imports for package structure
from ..experts_base import BaseMoEWrapper
from .loader import (
    SafeTensorLoader,
    CompressedSafeTensorLoader,
    FP8SafeTensorLoader,
    BF16SafeTensorLoader,
    GPTQSafeTensorLoader,
    MXFP4SafeTensorLoader,
    NVFP4SafeTensorLoader,
    MXFP8SafeTensorLoader,
)
import kt_kernel_ext
from kt_kernel_ext.moe import MOEConfig
import kt_kernel_ext.moe as _moe_mod

AMXInt4_MOE = getattr(_moe_mod, "AMXInt4_MOE", None)
AMXInt8_MOE = getattr(_moe_mod, "AMXInt8_MOE", None)
AMXInt4_KGroup_MOE = getattr(_moe_mod, "AMXInt4_KGroup_MOE", None)
AMXInt4_KGroupBlocked_MOE = getattr(_moe_mod, "AMXInt4_KGroupBlocked_MOE", None)
AMXFP4_KGroup_MOE = getattr(_moe_mod, "AMXFP4_KGroup_MOE", None)
AMXMXFP8_KGroup_MOE = getattr(_moe_mod, "AMXMXFP8_KGroup_MOE", None)
AMXFP8_MOE = getattr(_moe_mod, "AMXFP8_MOE", None)
AMXBF16_MOE = getattr(_moe_mod, "AMXBF16_MOE", None)
AMXFP8PerChannel_MOE = getattr(_moe_mod, "AMXFP8PerChannel_MOE", None)
AVX2BF16_MOE = getattr(_moe_mod, "AVX2BF16_MOE", None)
AVX2FP8_MOE = getattr(_moe_mod, "AVX2FP8_MOE", None)
AVX2GPTQInt4_MOE = getattr(_moe_mod, "AVX2GPTQInt4_MOE", None)
AVX2RawInt4_MOE = getattr(_moe_mod, "AVX2RawInt4_MOE", None)
AVX2MXFP4_MOE = getattr(_moe_mod, "AVX2MXFP4_MOE", None)
AVX2MXFP8_MOE = getattr(_moe_mod, "AVX2MXFP8_MOE", None)
AVXVNNI256GPTQInt4_MOE = getattr(_moe_mod, "AVXVNNI256GPTQInt4_MOE", None)
AVXVNNI256GPTQInt4Packed_MOE = getattr(_moe_mod, "AVXVNNI256GPTQInt4Packed_MOE", None)
AVXVNNI256RawInt4_MOE = getattr(_moe_mod, "AVXVNNI256RawInt4_MOE", None)
SYCLGPTQInt4_MOE = getattr(_moe_mod, "SYCLGPTQInt4_MOE", None)
SYCLXMXGPTQInt4_MOE = getattr(_moe_mod, "SYCLXMXGPTQInt4_MOE", None)

_HAS_AMXINT4_SUPPORT = AMXInt4_MOE is not None
_HAS_AMXINT8_SUPPORT = AMXInt8_MOE is not None
_HAS_RAWINT4_SUPPORT = AMXInt4_KGroup_MOE is not None
_HAS_RAWINT4_BLOCKED_SUPPORT = AMXInt4_KGroupBlocked_MOE is not None
_HAS_MXFP4_SUPPORT = AMXFP4_KGroup_MOE is not None
_HAS_MXFP8_SUPPORT = AMXMXFP8_KGroup_MOE is not None
_HAS_FP8_SUPPORT = AMXFP8_MOE is not None
_HAS_BF16_SUPPORT = AMXBF16_MOE is not None
_HAS_FP8_PERCHANNEL_SUPPORT = AMXFP8PerChannel_MOE is not None
_HAS_AVX2_BF16_SUPPORT = AVX2BF16_MOE is not None
_HAS_AVX2_FP8_SUPPORT = AVX2FP8_MOE is not None
_HAS_AVX2_GPTQ_INT4_SUPPORT = AVX2GPTQInt4_MOE is not None
_HAS_AVX2_RAWINT4_SUPPORT = AVX2RawInt4_MOE is not None
# An XPU build's MoE constructors take a second argument, the owner of memory the MoE reads in place, and hold it for
# as long as the MoE lives: queued and recorded work keep the MoE alive after its wrapper is gone.
_MOE_HOLDS_BORROWED = getattr(kt_kernel_ext, "gpu_backend", None) == "xpu"
_HAS_AVX2_MXFP4_SUPPORT = AVX2MXFP4_MOE is not None
_HAS_AVX2_MXFP8_SUPPORT = AVX2MXFP8_MOE is not None
_HAS_AVXVNNI256_GPTQ_INT4_SUPPORT = AVXVNNI256GPTQInt4_MOE is not None
_HAS_AVXVNNI256_PACKED_GPTQ_INT4_SUPPORT = AVXVNNI256GPTQInt4Packed_MOE is not None
_HAS_AVXVNNI256_RAW_INT4_SUPPORT = AVXVNNI256RawInt4_MOE is not None
_HAS_SYCL_GPTQ_INT4_SUPPORT = SYCLGPTQInt4_MOE is not None
_AVXVNNI256_GPTQ_INT4_MAX_GROUP_SIZE = 256
_AVXVNNI256_PACKED_GPTQ_INT4_MAX_GROUP_SIZE = 2048
_AVXVNNI256_RAW_INT4_MAX_GROUP_SIZE = 256


def _host_has_cpu_flag(*flag_names: str) -> bool:
    try:
        with open("/proc/cpuinfo", "r") as f:
            for line in f:
                if line.startswith("flags"):
                    flags = set(line.split(":", 1)[1].strip().split())
                    return any(name in flags for name in flag_names)
    except OSError:
        return False
    return False


_HOST_HAS_AVX_VNNI = _host_has_cpu_flag("avx_vnni", "avxvnni")


def _preflight_sycl_device() -> None:
    """Report the common Linux render-node permission error before C++ initialization."""
    if os.getenv("ONEAPI_DEVICE_SELECTOR", "").strip():
        return

    render_nodes = sorted(glob.glob("/dev/dri/renderD*"))
    if render_nodes and not any(os.access(path, os.R_OK | os.W_OK) for path in render_nodes):
        raise RuntimeError(
            "SYCL_GPTQ_INT4 selects a GPU by default, but the current user cannot access "
            "/dev/dri/renderD*. Add the user to the render group and re-login, or set "
            "ONEAPI_DEVICE_SELECTOR to an accessible SYCL GPU."
        )


def _supports_avxvnni256_gptq_int4_group_size(group_size: Optional[int]) -> bool:
    if group_size is None:
        return True
    return group_size > 0 and group_size % 32 == 0 and group_size <= _AVXVNNI256_GPTQ_INT4_MAX_GROUP_SIZE


def _supports_avxvnni256_packed_gptq_int4_group_size(group_size: Optional[int]) -> bool:
    if group_size is None:
        return True
    return group_size > 0 and group_size % 32 == 0 and group_size <= _AVXVNNI256_PACKED_GPTQ_INT4_MAX_GROUP_SIZE


def _supports_avxvnni256_rawint4_group_size(group_size: Optional[int]) -> bool:
    if group_size is None:
        return True
    return group_size > 0 and group_size % 32 == 0 and group_size <= _AVXVNNI256_RAW_INT4_MAX_GROUP_SIZE


def _select_sycl_int4_backend():
    """Keep the experimental XMX executor opt-in; never silently fall back."""
    profile = os.getenv("KT_SYCL_XMX_PROFILE")
    if profile is not None and profile != "panther-lake":
        raise ValueError("KT_SYCL_XMX_PROFILE must be panther-lake or unset")
    backend = os.getenv("KT_SYCL_INT4_BACKEND", "xmx" if profile else "legacy").strip().lower()
    if profile and backend != "xmx":
        raise ValueError("KT_SYCL_XMX_PROFILE=panther-lake requires the xmx backend")
    if backend == "legacy":
        cls = SYCLGPTQInt4_MOE
    elif backend == "xmx":
        cls = SYCLXMXGPTQInt4_MOE
    else:
        raise ValueError("KT_SYCL_INT4_BACKEND must be legacy or xmx")
    if cls is None:
        raise RuntimeError(f"SYCL {backend} backend not compiled; rebuild kt-kernel with CPUINFER_USE_SYCL=1")
    if profile and getattr(cls, "implementation_revision", lambda: 0)() < 7:
        raise RuntimeError(
            "Panther Lake profile requires XMX revision >= 7; rebuild kt-kernel with ./install.sh --sycl"
        )
    return cls


def _xmx_npu_requested(weight_path: str, shape: tuple[int, ...], deferred: Optional[int]) -> Optional[str]:
    mode = os.getenv("KT_SYCL_NPU_PREFILL")
    cpu = os.getenv("KT_SYCL_XMX_VNNI_PREFILL", "0")
    if cpu not in ("0", "1") or (cpu == "1" and mode != "hot"):
        raise ValueError("KT_SYCL_XMX_VNNI_PREFILL must be 0 or 1; enabling it requires KT_SYCL_NPU_PREFILL=hot")
    if mode is None:
        return None
    if mode != "hot":
        raise ValueError("KT_SYCL_NPU_PREFILL must be hot or unset")
    if os.getenv("KT_SYCL_XMX_PROFILE") != "panther-lake" or os.getenv("KT_SYCL_XMX_GRAPH", "0") != "0":
        raise ValueError("XMX NPU prefill requires KT_SYCL_XMX_PROFILE=panther-lake and XMX graph disabled")
    if not hasattr(_select_sycl_int4_backend(), "enable_hot_npu_prefill"):
        raise RuntimeError("Rebuild with CPUINFER_USE_INTEL_NPU=1 ./install.sh --sycl for XMX NPU prefill")
    _validate_intel_npu_prefill(weight_path, shape, deferred, "XMX NPU prefill", (1024, 2048), allow_decode_graph=True)
    return mode


def _vnni_npu_requested(weight_path: str, shape: tuple[int, ...], deferred: Optional[int]) -> Optional[str]:
    mode = os.getenv("KT_VNNI_NPU_PREFILL")
    if mode is None:
        return None
    if mode != "hot":
        raise ValueError("KT_VNNI_NPU_PREFILL must be hot or unset")
    _validate_intel_npu_prefill(weight_path, shape, deferred, "VNNI NPU prefill", (512, 1024, 2048))
    backend_cls = _select_gptq_int4_backend(128)
    if backend_cls is None or backend_cls is not AVXVNNI256GPTQInt4Packed_MOE:
        raise ValueError("VNNI NPU prefill requires KT_GPTQ_INT4_BACKEND=packed")
    if not hasattr(backend_cls, "enable_hot_npu_prefill"):
        raise RuntimeError("Rebuild kt-kernel with CPUINFER_USE_INTEL_NPU=1 for VNNI NPU prefill")
    return mode


def _validate_intel_npu_prefill(
    weight_path: str,
    shape: tuple[int, ...],
    deferred: Optional[int],
    mode: str,
    chunks: tuple[int, ...] = (2048,),
    *,
    allow_decode_graph: bool = False,
) -> None:
    if shape not in [(256, 8, 2048, 512, chunk, 1) for chunk in chunks] or deferred:
        raise ValueError(
            f"{mode} requires Qwen3.5-35B-A3B dimensions, chunk {'/'.join(map(str, chunks))}, "
            "one NUMA pool and no deferred experts"
        )

    with open(os.path.join(weight_path, "config.json")) as file:
        config = json.load(file)
    quant = config.get("quantization_config", {})
    if (
        config.get("model_type") != "qwen3_5_moe"
        or config.get("text_config", {}).get("num_hidden_layers") != 40
        or quant.get("quant_method") != "gptq"
        or quant.get("bits") != 4
        or quant.get("group_size") != 128
        or quant.get("sym") is not True
        or quant.get("desc_act") is not False
    ):
        raise ValueError(f"{mode} requires the symmetric GPTQ INT4 Qwen3.5-35B-A3B checkpoint (group 128)")

    # SGLang passes only a token count into the KT wrapper. Restrict the
    # service configuration so an eligible forward always denotes prefill.
    server_args = sys.modules.get("sglang.srt.server_args")
    if server_args is not None:
        args = server_args.get_global_server_args()
        # The packed views borrow fixed host weights. Moving experts after
        # loading would invalidate the placement assumed by the NPU planner.
        if (
            getattr(args, "kt_enable_dynamic_expert_update", False)
            or getattr(args, "kt_expert_placement_strategy", "uniform") != "uniform"
            or getattr(args, "kt_num_gpu_experts", None) != 8
            or getattr(args, "kt_gpu_experts_ratio", None) is not None
        ):
            raise ValueError(f"{mode} requires fixed uniform placement with --kt-num-gpu-experts 8")
        if (
            args.max_running_requests != 1
            or args.tp_size != 1
            or args.pp_size != 1
            or args.dp_size != 1
            or args.speculative_algorithm is not None
            or getattr(args, "enable_piecewise_cuda_graph", False)
            or args.enable_eplb
        ):
            raise ValueError(
                f"{mode} requires single-request TP/PP/DP=1, no speculation, piecewise CUDA graphs or EPLB"
            )
        # SGLang retains KT buffers by captured token count. With no speculation
        # a batch-one decode graph replays only the single-row XMX path, never
        # the 1024/2048-row NPU prefill path. Keep other profiles eager-only.
        if not args.disable_cuda_graph:
            if not allow_decode_graph:
                raise ValueError(f"{mode} requires --disable-cuda-graph")
            if (
                shape[4] != 2048
                or getattr(args, "cuda_graph_bs", None) != [1]
                or getattr(args, "cuda_graph_max_bs", None) != 1
            ):
                raise ValueError(f"{mode} requires --disable-cuda-graph or --cuda-graph-bs 1 with chunk 2048")


def _validate_gptq_int4_tensors(
    gate_weights,
    up_weights,
    down_weights,
    gate_scales,
    up_scales,
    down_scales,
    hidden_size: int,
    intermediate_size: int,
    method: str = "GPTQ_INT4",
) -> int:
    if hidden_size <= 0 or intermediate_size <= 0 or hidden_size % 8 != 0 or intermediate_size % 8 != 0:
        raise ValueError(
            f"{method} requires positive hidden_size and intermediate_size divisible by 8, "
            f"got hidden_size={hidden_size}, intermediate_size={intermediate_size}"
        )
    lists = (gate_weights, up_weights, down_weights, gate_scales, up_scales, down_scales)
    num_experts = len(gate_weights)
    if num_experts == 0 or any(len(seq) != num_experts for seq in lists):
        raise ValueError(
            f"{method} requires non-empty expert weight/scale lists of matching length, "
            f"got {[len(seq) for seq in lists]}"
        )
    if gate_scales[0].ndim != 2 or gate_scales[0].shape[0] <= 0:
        raise ValueError(
            f"{method} gate_scales[0] must be 2D with positive group count, got shape {tuple(gate_scales[0].shape)}"
        )
    num_groups = gate_scales[0].shape[0]
    if hidden_size % num_groups != 0:
        raise ValueError(f"{method} hidden_size={hidden_size} is not divisible by num_groups={num_groups}")
    actual_gs = hidden_size // num_groups
    if actual_gs % 8 != 0:
        raise ValueError(f"{method} requires group_size divisible by 8, got group_size={actual_gs}")
    if intermediate_size % actual_gs != 0:
        raise ValueError(f"{method} intermediate_size={intermediate_size} is not divisible by group_size={actual_gs}")

    expected_gu_qw = (hidden_size // 8, intermediate_size)
    expected_down_qw = (intermediate_size // 8, hidden_size)
    expected_gu_sc = (hidden_size // actual_gs, intermediate_size)
    expected_down_sc = (intermediate_size // actual_gs, hidden_size)
    for exp_id in range(num_experts):
        for name, tensor, expected_shape in (
            ("gate_weights", gate_weights[exp_id], expected_gu_qw),
            ("up_weights", up_weights[exp_id], expected_gu_qw),
            ("down_weights", down_weights[exp_id], expected_down_qw),
        ):
            if tensor.dtype != torch.int32:
                raise TypeError(f"{method} {name}[{exp_id}] expected torch.int32, got {tensor.dtype}")
            if tuple(tensor.shape) != expected_shape:
                raise ValueError(
                    f"{method} {name}[{exp_id}] requires 4-bit int32 packing [K // 8, N] "
                    f"with shape {expected_shape}, got {tuple(tensor.shape)}"
                )
        for name, tensor, expected_shape in (
            ("gate_scales", gate_scales[exp_id], expected_gu_sc),
            ("up_scales", up_scales[exp_id], expected_gu_sc),
            ("down_scales", down_scales[exp_id], expected_down_sc),
        ):
            if tensor.dtype != torch.float32:
                raise TypeError(f"{method} {name}[{exp_id}] expected torch.float32, got {tensor.dtype}")
            if tuple(tensor.shape) != expected_shape:
                raise ValueError(
                    f"{method} {name}[{exp_id}] expected shape {expected_shape}, got {tuple(tensor.shape)}"
                )
    return actual_gs


def _select_gptq_int4_backend(group_size: Optional[int] = None):
    forced = os.getenv("KT_GPTQ_INT4_BACKEND", "").strip().lower()
    avxvnni_group_supported = _supports_avxvnni256_gptq_int4_group_size(group_size)
    packed_group_supported = _supports_avxvnni256_packed_gptq_int4_group_size(group_size)

    # The packed backend keeps the int4 weights resident (~0.56 B/weight incl.
    # scales + c2) instead of pre-unpacking them into an int8 [N, K] copy
    # (~1.05 B/weight), so it is preferred whenever it is available. Shape
    # limits beyond group_size (the k % group_size / k % 8 alignment) are
    # enforced by the C++ BufferA/BufferB init with the real config; there is
    # no hidden/intermediate size cap (the kernel staging auto-sizes).
    if forced in {"packed", "avxvnni-packed", "avxvnni256-packed"}:
        if not _HAS_AVXVNNI256_PACKED_GPTQ_INT4_SUPPORT:
            raise RuntimeError(
                "KT_GPTQ_INT4_BACKEND=packed requested, but AVXVNNI256GPTQInt4Packed_MOE is not compiled in."
            )
        if not _HOST_HAS_AVX_VNNI:
            raise RuntimeError("KT_GPTQ_INT4_BACKEND=packed requested, but the current CPU does not support avx_vnni.")
        if not packed_group_supported:
            raise RuntimeError(
                "KT_GPTQ_INT4_BACKEND=packed requested, but "
                f"group_size={group_size} is unsupported. The packed AVX-VNNI-256 GPTQ_INT4 backend supports "
                f"positive multiples of 32 up to {_AVXVNNI256_PACKED_GPTQ_INT4_MAX_GROUP_SIZE}."
            )
        return AVXVNNI256GPTQInt4Packed_MOE

    if forced in {"avxvnni", "avxvnni256"}:
        # Escape hatch: keep the pre-unpacked (int8-resident) AVX-VNNI backend.
        if not _HAS_AVXVNNI256_GPTQ_INT4_SUPPORT:
            raise RuntimeError("KT_GPTQ_INT4_BACKEND=avxvnni requested, but AVXVNNI256GPTQInt4_MOE is not compiled in.")
        if not _HOST_HAS_AVX_VNNI:
            raise RuntimeError("KT_GPTQ_INT4_BACKEND=avxvnni requested, but the current CPU does not support avx_vnni.")
        if not avxvnni_group_supported:
            raise RuntimeError(
                "KT_GPTQ_INT4_BACKEND=avxvnni requested, but "
                f"group_size={group_size} is unsupported. AVX-VNNI-256 GPTQ_INT4 only supports "
                f"positive multiples of 32 up to {_AVXVNNI256_GPTQ_INT4_MAX_GROUP_SIZE}."
            )
        return AVXVNNI256GPTQInt4_MOE

    if forced == "avx2":
        if not _HAS_AVX2_GPTQ_INT4_SUPPORT:
            raise RuntimeError("KT_GPTQ_INT4_BACKEND=avx2 requested, but AVX2GPTQInt4_MOE is not compiled in.")
        return AVX2GPTQInt4_MOE

    if _HAS_AVXVNNI256_PACKED_GPTQ_INT4_SUPPORT and _HOST_HAS_AVX_VNNI and packed_group_supported:
        return AVXVNNI256GPTQInt4Packed_MOE
    if _HAS_AVXVNNI256_GPTQ_INT4_SUPPORT and _HOST_HAS_AVX_VNNI and avxvnni_group_supported:
        return AVXVNNI256GPTQInt4_MOE
    if _HAS_AVX2_GPTQ_INT4_SUPPORT:
        return AVX2GPTQInt4_MOE
    return None


def _select_rawint4_backend(group_size: Optional[int] = None):
    forced = os.getenv("KT_RAWINT4_BACKEND", "").strip().lower()
    avxvnni_group_supported = _supports_avxvnni256_rawint4_group_size(group_size)

    if forced == "amx":
        if not _HAS_RAWINT4_SUPPORT:
            raise RuntimeError("KT_RAWINT4_BACKEND=amx requested, but AMXInt4_KGroup_MOE is not compiled in.")
        return AMXInt4_KGroup_MOE

    if forced in {"amx_blocked", "blocked"}:
        if not _HAS_RAWINT4_BLOCKED_SUPPORT:
            raise RuntimeError(
                "KT_RAWINT4_BACKEND=amx_blocked requested, but AMXInt4_KGroupBlocked_MOE is not compiled in."
            )
        return AMXInt4_KGroupBlocked_MOE

    if forced in {"avxvnni", "avxvnni256"}:
        if not _HAS_AVXVNNI256_RAW_INT4_SUPPORT:
            raise RuntimeError("KT_RAWINT4_BACKEND=avxvnni requested, but AVXVNNI256RawInt4_MOE is not compiled in.")
        if not _HOST_HAS_AVX_VNNI:
            raise RuntimeError("KT_RAWINT4_BACKEND=avxvnni requested, but the current CPU does not support avx_vnni.")
        if not avxvnni_group_supported:
            raise RuntimeError(
                "KT_RAWINT4_BACKEND=avxvnni requested, but "
                f"group_size={group_size} is unsupported. AVX-VNNI-256 RAWINT4 only supports "
                f"positive multiples of 32 up to {_AVXVNNI256_RAW_INT4_MAX_GROUP_SIZE}."
            )
        return AVXVNNI256RawInt4_MOE

    if forced == "avx2":
        if not _HAS_AVX2_RAWINT4_SUPPORT:
            raise RuntimeError("KT_RAWINT4_BACKEND=avx2 requested, but AVX2RawInt4_MOE is not compiled in.")
        return AVX2RawInt4_MOE

    if _HAS_RAWINT4_SUPPORT:
        return AMXInt4_KGroup_MOE
    if _HAS_AVXVNNI256_RAW_INT4_SUPPORT and _HOST_HAS_AVX_VNNI and avxvnni_group_supported:
        return AVXVNNI256RawInt4_MOE
    if _HAS_AVX2_RAWINT4_SUPPORT:
        return AVX2RawInt4_MOE
    return None


def _select_mxfp4_backend():
    """Select MXFP4 backend: AMX/AVX-512 (preferred) > AVX2 (fallback).

    Override with KT_MXFP4_BACKEND=avx2|amx.
    Returns None if no MXFP4 backend is available.
    """
    forced = os.getenv("KT_MXFP4_BACKEND", "").strip().lower()

    if forced == "amx":
        if not _HAS_MXFP4_SUPPORT:
            raise RuntimeError(
                "KT_MXFP4_BACKEND=amx requested, but AMXFP4_KGroup_MOE is not compiled in. "
                "Recompile with AVX512F + AVX512BW + AVX512_BF16 enabled."
            )
        return AMXFP4_KGroup_MOE

    if forced == "avx2":
        if not _HAS_AVX2_MXFP4_SUPPORT:
            raise RuntimeError(
                "KT_MXFP4_BACKEND=avx2 requested, but AVX2MXFP4_MOE is not compiled in. "
                "Recompile with AVX2 + FMA enabled."
            )
        return AVX2MXFP4_MOE

    if _HAS_MXFP4_SUPPORT:
        return AMXFP4_KGroup_MOE
    if _HAS_AVX2_MXFP4_SUPPORT:
        return AVX2MXFP4_MOE
    return None


def _select_mxfp8_backend():
    """Select MXFP8 backend: AMX/AVX-512 (preferred) > AVX2 (fallback).

    Override with KT_MXFP8_BACKEND=avx2|amx.
    Returns None if no MXFP8 backend is available.
    """
    forced = os.getenv("KT_MXFP8_BACKEND", "").strip().lower()

    if forced == "amx":
        if not _HAS_MXFP8_SUPPORT:
            raise RuntimeError(
                "KT_MXFP8_BACKEND=amx requested, but AMXMXFP8_KGroup_MOE is not compiled in. "
                "Recompile with AVX512F + AVX512BW + AVX512_BF16 + AVX512_VBMI enabled."
            )
        if not _host_has_cpu_flag("amx_tile", "amx_bf16"):
            raise RuntimeError(
                "KT_MXFP8_BACKEND=amx requested, but the host CPU lacks AMX (amx_tile / amx_bf16). "
                "This would SIGILL at first forward. Unset the env to fall back to AVX2."
            )
        return AMXMXFP8_KGroup_MOE

    if forced == "avx2":
        if not _HAS_AVX2_MXFP8_SUPPORT:
            raise RuntimeError(
                "KT_MXFP8_BACKEND=avx2 requested, but AVX2MXFP8_MOE is not compiled in. "
                "Recompile with AVX2 + FMA enabled."
            )
        return AVX2MXFP8_MOE

    # Auto-select: prefer AMX iff the .so was built with it AND the runtime CPU has AMX.
    # Compile-time-only check would SIGILL on AVX-512 CPUs lacking AMX (pre-Sapphire Rapids).
    if _HAS_MXFP8_SUPPORT and _host_has_cpu_flag("amx_tile", "amx_bf16"):
        return AMXMXFP8_KGroup_MOE
    if _HAS_AVX2_MXFP8_SUPPORT:
        return AVX2MXFP8_MOE
    return None


class AMXMoEWrapper(BaseMoEWrapper):
    """
    AMX-based MoE wrapper implementation.
    Supports AMXINT4 and AMXINT8 quantization methods.
    """

    def __init__(
        self,
        layer_idx: int,
        num_experts: int,
        num_experts_per_tok: int,
        hidden_size: int,
        moe_intermediate_size: int,
        gpu_experts_mask: Optional[torch.Tensor],
        cpuinfer_threads: int,
        threadpool_count: int,
        weight_path: str,
        chunked_prefill_size: int,
        cpu_save: bool = False,
        max_deferred_experts_per_token: Optional[int] = None,
        method: str = "AMXINT4",
        numa_nodes: Optional[List[int]] = None,
    ):
        """
        Initialize AMX MoE Wrapper.

        Args:
            layer_idx: Layer index
            num_experts: Total number of experts
            num_experts_per_tok: Number of experts per token (top-k)
            hidden_size: Hidden dimension size
            moe_intermediate_size: MoE intermediate size
            gpu_experts_mask: Boolean mask indicating which experts are on GPU.
                              Shape: [num_experts], dtype: torch.bool.
                              mask[i] = True means expert i is on GPU.
                              If None, all experts are on CPU.
            cpuinfer_threads: Number of CPU inference threads
            threadpool_count: Number of NUMA subpools
            weight_path: Path to AMX weights (SafeTensor format)
            chunked_prefill_size: Maximum prefill chunk size
            cpu_save: Whether to save weights to CPU memory
            max_deferred_experts_per_token: Number of experts per token to defer. Defaults to 0.
            method: AMX quantization method ("AMXINT4" or "AMXINT8")
        """
        if method == "AMXINT4" and not _HAS_AMXINT4_SUPPORT:
            raise RuntimeError(
                "AMXINT4 backend not available. Required ISA:\n"
                "  - AVX512F + AVX512BW (VNNI optional)\n"
                "Please recompile kt_kernel_ext with AVX512 enabled."
            )
        if method == "AMXINT8" and not _HAS_AMXINT8_SUPPORT:
            raise RuntimeError(
                "AMXINT8 backend not available. Required ISA:\n"
                "  - AVX512F + AVX512BW (VNNI optional)\n"
                "Please recompile kt_kernel_ext with AVX512 enabled."
            )

        # Initialize base class
        super().__init__(
            layer_idx=layer_idx,
            num_experts=num_experts,
            num_experts_per_tok=num_experts_per_tok,
            hidden_size=hidden_size,
            moe_intermediate_size=moe_intermediate_size,
            gpu_experts_mask=gpu_experts_mask,
            cpuinfer_threads=cpuinfer_threads,
            threadpool_count=threadpool_count,
            weight_path=weight_path,
            chunked_prefill_size=chunked_prefill_size,
            cpu_save=cpu_save,
            max_deferred_experts_per_token=max_deferred_experts_per_token,
            method=method,
            numa_nodes=numa_nodes,
        )

        # AMX-specific: Check if we should load merged safetensor weights
        self.load_merged_weight = False
        import glob

        if glob.glob(os.path.join(weight_path, "*.safetensors")):
            self.load_merged_weight = True

        if self.load_merged_weight:
            self.safetensor_loader = SafeTensorLoader.for_checkpoint(weight_path)

        # AMX-specific weight storage
        self.gate_weights = None
        self.up_weights = None
        self.down_weights = None
        self.gate_scales = None
        self.up_scales = None
        self.down_scales = None

    def load_weights_from_tensors(
        self,
        gate_proj: torch.Tensor,
        up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        physical_to_logical_map_cpu: torch.Tensor,
    ):
        """
        Load and quantize weights from BF16/FP16 tensors (online quantization).

        Args:
            gate_proj: Gate projection weights [num_experts, intermediate_size, hidden_size]
            up_proj: Up projection weights [num_experts, intermediate_size, hidden_size]
            down_proj: Down projection weights [num_experts, hidden_size, intermediate_size]
            physical_to_logical_map_cpu: Mapping from physical to logical expert IDs
        """
        # Store tensors as instance variables to keep them alive
        self.gate_proj = gate_proj.contiguous()
        self.up_proj = up_proj.contiguous()
        self.down_proj = down_proj.contiguous()

        # Configure MoE with online quantization (cpu_save mode)
        moe_config = MOEConfig(
            self.num_experts,
            self.num_experts_per_tok,
            self.hidden_size,
            self.moe_intermediate_size,
            self.gpu_experts_mask.data_ptr(),
        )
        moe_config.layer_idx = self.layer_idx
        moe_config.pool = self.cpu_infer.backend_
        moe_config.max_len = self.chunked_prefill_size

        # Enable save mode for online quantization
        moe_config.save = True
        moe_config.load = False

        # Set weight pointers
        moe_config.gate_proj = self.gate_proj.data_ptr()
        moe_config.up_proj = self.up_proj.data_ptr()
        moe_config.down_proj = self.down_proj.data_ptr()

        # Set output path for quantized weights
        moe_config.path = self.weight_path

        # Create MoE module based on AMX method
        if self.method == "AMXINT4":
            self.moe = AMXInt4_MOE(moe_config)
        elif self.method == "AMXINT8":
            self.moe = AMXInt8_MOE(moe_config)
        else:
            raise NotImplementedError(f"Unsupported AMX method: {self.method}")

        # Submit quantization and save task
        self.cpu_infer.submit(self.moe.load_weights_task(physical_to_logical_map_cpu.data_ptr()))
        self.cpu_infer.sync()

    def load_weights(self, physical_to_logical_map_cpu: torch.Tensor):
        """
        Load weights for this layer and initialize the MoE module.

        Args:
            physical_to_logical_map_cpu: Mapping from physical to logical expert IDs
        """
        gate_ptr = 0
        up_ptr = 0
        down_ptr = 0

        gate_ptrs = []
        up_ptrs = []
        down_ptrs = []

        gate_scale_ptrs = []
        up_scale_ptrs = []
        down_scale_ptrs = []

        if self.load_merged_weight:
            base_key = f"blk.{self.layer_idx}"
            w = self.safetensor_loader.load_experts(base_key)

            self.gate_weights = w["gate"]
            self.up_weights = w["up"]
            self.down_weights = w["down"]
            self.gate_scales = w["gate_scale"]
            self.up_scales = w["up_scale"]
            self.down_scales = w["down_scale"]

            # Get pointers to weight arrays
            gate_ptrs = [
                [
                    ctypes.addressof(ctypes.cast(et.ctypes.data, ctypes.POINTER(ctypes.c_uint64)).contents)
                    for et in numa_array
                ]
                for numa_array in self.gate_weights
            ]

            up_ptrs = [
                [
                    ctypes.addressof(ctypes.cast(et.ctypes.data, ctypes.POINTER(ctypes.c_uint64)).contents)
                    for et in numa_array
                ]
                for numa_array in self.up_weights
            ]

            down_ptrs = [
                [
                    ctypes.addressof(ctypes.cast(et.ctypes.data, ctypes.POINTER(ctypes.c_uint64)).contents)
                    for et in numa_array
                ]
                for numa_array in self.down_weights
            ]

            gate_scale_ptrs = [
                [
                    ctypes.addressof(ctypes.cast(et.ctypes.data, ctypes.POINTER(ctypes.c_uint64)).contents)
                    for et in numa_array
                ]
                for numa_array in self.gate_scales
            ]

            up_scale_ptrs = [
                [
                    ctypes.addressof(ctypes.cast(et.ctypes.data, ctypes.POINTER(ctypes.c_uint64)).contents)
                    for et in numa_array
                ]
                for numa_array in self.up_scales
            ]

            down_scale_ptrs = [
                [
                    ctypes.addressof(ctypes.cast(et.ctypes.data, ctypes.POINTER(ctypes.c_uint64)).contents)
                    for et in numa_array
                ]
                for numa_array in self.down_scales
            ]

        # Configure MoE
        moe_config = MOEConfig(
            self.num_experts,
            self.num_experts_per_tok,
            self.hidden_size,
            self.moe_intermediate_size,
            self.gpu_experts_mask.data_ptr(),
        )
        moe_config.layer_idx = self.layer_idx
        moe_config.pool = self.cpu_infer.backend_
        moe_config.max_len = self.chunked_prefill_size

        moe_config.gate_proj = gate_ptr
        moe_config.up_proj = up_ptr
        moe_config.down_proj = down_ptr
        moe_config.gate_projs = gate_ptrs
        moe_config.up_projs = up_ptrs
        moe_config.down_projs = down_ptrs
        moe_config.gate_scales = gate_scale_ptrs
        moe_config.up_scales = up_scale_ptrs
        moe_config.down_scales = down_scale_ptrs

        if self.cpu_save:
            moe_config.save = True
            moe_config.load = False
            base_key = f"model.layers.{self.layer_idx}"
            try:
                w = self.safetensor_loader.load_experts(base_key)
            except (ValueError, KeyError):
                base_key = f"model.language_model.layers.{self.layer_idx}"
                w = self.safetensor_loader.load_experts(base_key)

            self.gate_proj = torch.cat(w["gate_weight"], dim=0).contiguous()
            self.up_proj = torch.cat(w["up_weight"], dim=0).contiguous()
            self.down_proj = torch.cat(w["down_weight"], dim=0).contiguous()

            moe_config.gate_proj = self.gate_proj.data_ptr()
            moe_config.up_proj = self.up_proj.data_ptr()
            moe_config.down_proj = self.down_proj.data_ptr()
        else:
            moe_config.load = True

        if not self.load_merged_weight:
            moe_config.path = self.weight_path

        # Create MoE module based on AMX method
        if self.method == "AMXINT4":
            self.moe = AMXInt4_MOE(moe_config)
        elif self.method == "AMXINT8":
            self.moe = AMXInt8_MOE(moe_config)
        else:
            raise NotImplementedError(f"Unsupported AMX method: {self.method}")

        # Load weights
        self.cpu_infer.submit(self.moe.load_weights_task(physical_to_logical_map_cpu.data_ptr()))
        self.cpu_infer.sync()

        # Clean up temporary weight storage if using merged weights
        if self.load_merged_weight:
            del self.gate_weights
            del self.up_weights
            del self.down_weights
            del self.gate_scales
            del self.up_scales
            del self.down_scales


class NativeMoEWrapper(BaseMoEWrapper):
    """Wrapper for native CPU/SYCL experts stored in compressed SafeTensor format."""

    # Pending layer wrappers own the index; the cache must not extend its lifetime.
    _native_loader_cache = None

    def __init__(
        self,
        layer_idx: int,
        num_experts: int,
        num_experts_per_tok: int,
        hidden_size: int,
        moe_intermediate_size: int,
        gpu_experts_mask: Optional[torch.Tensor],
        cpuinfer_threads: int,
        threadpool_count: int,
        weight_path: str,
        chunked_prefill_size: int,
        cpu_save: bool = False,
        max_deferred_experts_per_token: Optional[int] = None,
        method: str = "RAWINT4",
        numa_nodes: Optional[List[int]] = None,
        swiglu_limit: float = 0.0,
        swiglu_alpha: float = 0.0,
    ):
        self._swiglu_alpha = float(swiglu_alpha)
        # Defence in depth: reject swiglu_limit on methods whose native MoE
        # activation contract has not been validated.  The block-FP8 backend
        # shares the same MOEConfig/act_fn path as MXFP4/MXFP8 and is required
        # by GLM-5-Next's E4M3 + FP32 [128, 128] checkpoint format.
        # if the experts.py guard is bypassed (e.g., by a future caller
        # that constructs NativeMoEWrapper directly). Origin: kt-sglang 耦合.
        if swiglu_limit != 0.0 and method not in ("FP8", "MXFP4", "MXFP8"):
            raise ValueError(
                f"NativeMoEWrapper received swiglu_limit={swiglu_limit} with "
                f"method={method!r}; the clamp is supported only by "
                "FP8/MXFP4/MXFP8. "
                f"This indicates a missing guard in the caller."
            )
        if method == "RAWINT4" and not (
            _HAS_RAWINT4_SUPPORT or _HAS_AVX2_RAWINT4_SUPPORT or _HAS_AVXVNNI256_RAW_INT4_SUPPORT
        ):
            raise RuntimeError(
                "RAWINT4 backend not available. Required ISA:\n"
                "  - AVX512F + AVX512BW (for AMX backend), or\n"
                "  - AVX2 + FMA (for AVX2 fallback backend)\n"
                "AVX-VNNI-256 will be selected automatically when available on the current CPU.\n"
                "Please recompile kt_kernel_ext with AVX512 or AVX2 enabled."
            )
        if method == "FP8" and not _HAS_FP8_SUPPORT and not _HAS_AVX2_FP8_SUPPORT:
            raise RuntimeError(
                "FP8 backend not available. Required ISA:\n"
                "  - AVX512F + AVX512BW + AVX512_BF16 + AVX512_VBMI (for AMX), or\n"
                "  - AVX2 + FMA (for AVX2 fallback)\n"
                "Please recompile kt_kernel_ext with AVX512 + BF16 + VBMI enabled."
            )
        if method == "FP8_PERCHANNEL" and not _HAS_FP8_PERCHANNEL_SUPPORT:
            raise RuntimeError(
                "FP8_PERCHANNEL backend not available. Required ISA:\n"
                "  - AVX512F + AVX512BW + AVX512_BF16 + AVX512_VBMI\n"
                "Please recompile kt_kernel_ext with AVX512 + BF16 + VBMI enabled."
            )
        if method == "BF16" and not _HAS_BF16_SUPPORT and not _HAS_AVX2_BF16_SUPPORT:
            raise RuntimeError(
                "BF16 backend not available. Required ISA:\n"
                "  - AVX512F + AVX512BW + AVX512_BF16 (for AMX backend), or\n"
                "  - AVX2 + FMA (for AVX2 fallback backend)\n"
                "Please recompile kt_kernel_ext with AVX512+BF16 or AVX2 enabled."
            )
        if method == "GPTQ_INT4" and not (
            _HAS_AVX2_GPTQ_INT4_SUPPORT or _HAS_AVXVNNI256_GPTQ_INT4_SUPPORT or _HAS_AVXVNNI256_PACKED_GPTQ_INT4_SUPPORT
        ):
            raise RuntimeError(
                "GPTQ_INT4 backend not available.\n"
                "Please recompile kt_kernel_ext with GPTQ INT4 support enabled.\n"
                "The packed AVX-VNNI-256 backend is selected automatically when available on the current CPU."
            )
        if method == "SYCL_GPTQ_INT4" and not _HAS_SYCL_GPTQ_INT4_SUPPORT:
            raise RuntimeError(
                "SYCL_GPTQ_INT4 backend not available. Rebuild kt_kernel_ext with "
                "CPUINFER_USE_SYCL=1 using a SYCL compiler such as icpx."
            )
        if method == "NVFP4" and not _HAS_AVX2_MXFP4_SUPPORT:
            raise RuntimeError("NVFP4 needs the AVX2 FP4 backend (AVX2MXFP4_MOE), which is not compiled in.")
        if method == "MXFP4" and not (_HAS_MXFP4_SUPPORT or _HAS_AVX2_MXFP4_SUPPORT):
            raise RuntimeError(
                "MXFP4 backend not available. Required ISA (any one of):\n"
                "  - AVX512F + AVX512BW + AVX512_BF16 (for AMX/AVX-512 backend)\n"
                "  - AVX2 + FMA (for AVX2 fallback backend)\n"
                "Please recompile kt_kernel_ext with one of the above enabled."
            )
        if method == "MXFP8" and not (_HAS_MXFP8_SUPPORT or _HAS_AVX2_MXFP8_SUPPORT):
            raise RuntimeError(
                "MXFP8 backend not available. Required ISA (any one of):\n"
                "  - AVX512F + AVX512BW + AVX512_BF16 + AVX512_VBMI (for AMX/AVX-512 backend)\n"
                "  - AVX2 + FMA (for AVX2 fallback backend)\n"
                "Please recompile kt_kernel_ext with one of the above enabled."
            )

        weight_path = os.path.abspath(weight_path)
        npu_shape = (
            num_experts,
            num_experts_per_tok,
            hidden_size,
            moe_intermediate_size,
            chunked_prefill_size,
            threadpool_count,
        )
        self._xmx_npu = method == "SYCL_GPTQ_INT4" and _xmx_npu_requested(
            weight_path, npu_shape, max_deferred_experts_per_token
        )
        self._vnni_npu = method == "GPTQ_INT4" and _vnni_npu_requested(
            weight_path, npu_shape, max_deferred_experts_per_token
        )
        super().__init__(
            layer_idx=layer_idx,
            num_experts=num_experts,
            num_experts_per_tok=num_experts_per_tok,
            hidden_size=hidden_size,
            moe_intermediate_size=moe_intermediate_size,
            gpu_experts_mask=gpu_experts_mask,
            cpuinfer_threads=cpuinfer_threads,
            threadpool_count=threadpool_count,
            weight_path=weight_path,
            chunked_prefill_size=chunked_prefill_size,
            cpu_save=cpu_save,
            max_deferred_experts_per_token=max_deferred_experts_per_token,
            method=method,
            numa_nodes=numa_nodes,
            swiglu_limit=swiglu_limit,
        )

        loader_key = (method, weight_path)
        cached_loader = NativeMoEWrapper._native_loader_cache
        loader = cached_loader[1]() if cached_loader is not None and cached_loader[0] == loader_key else None
        if loader is None:
            loader = NativeMoEWrapper._create_loader(method, weight_path)
            NativeMoEWrapper._native_loader_cache = (loader_key, weakref.ref(loader))
        self.loader = loader

        self.gate_weights = None
        self.up_weights = None
        self.down_weights = None
        self.gate_scales = None
        self.up_scales = None
        self.down_scales = None

    @staticmethod
    def _create_loader(method: str, weight_path: str):
        if method == "RAWINT4":
            return CompressedSafeTensorLoader(weight_path)
        elif method == "FP8":
            return FP8SafeTensorLoader(weight_path)
        elif method == "FP8_PERCHANNEL":
            return FP8SafeTensorLoader(weight_path, scale_suffix="weight_scale")
        elif method == "BF16":
            return BF16SafeTensorLoader(weight_path)
        elif method in ("GPTQ_INT4", "SYCL_GPTQ_INT4"):
            return GPTQSafeTensorLoader(weight_path)
        elif method == "MXFP4":
            return MXFP4SafeTensorLoader(weight_path)
        elif method == "NVFP4":
            return NVFP4SafeTensorLoader(weight_path)
        elif method == "MXFP8":
            return MXFP8SafeTensorLoader(weight_path)
        else:
            raise NotImplementedError(f"Unsupported method for NativeMoEWrapper: {method}")

    @staticmethod
    def force_release_loader():
        """Close cached shard handles; pending layers retain their checkpoint index."""
        cached_loader = NativeMoEWrapper._native_loader_cache
        NativeMoEWrapper._native_loader_cache = None
        if cached_loader is not None:
            loader = cached_loader[1]()
            if loader is not None:
                loader.close_all_handles()

    def load_weights_from_tensors(
        self,
        gate_proj: torch.Tensor,
        up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        physical_to_logical_map_cpu: torch.Tensor,
    ):
        raise NotImplementedError("RAWINT4 wrapper expects pre-quantized safetensor weights.")

    def load_weights(self, physical_to_logical_map_cpu: torch.Tensor):
        import time

        loader = self.loader
        if loader is None:
            loader = NativeMoEWrapper._create_loader(self.method, self.weight_path)

        # On memory-constrained hosts the initial GPU checkpoint scan can
        # leave most shards in the page cache. Release clean, unmapped pages
        # before allocating more packed weights; never change global VM policy.
        if (
            self.method in ("GPTQ_INT4", "SYCL_GPTQ_INT4")
            and os.getenv("KT_GPTQ_DROP_CACHE") == "1"
            and self.layer_idx % (2 if self.method == "SYCL_GPTQ_INT4" else 10) == 0
            and hasattr(os, "posix_fadvise")
            and hasattr(os, "POSIX_FADV_DONTNEED")
        ):
            for path in set(loader.tensor_file_map.values()):
                try:
                    with open(path, "rb") as shard:
                        os.posix_fadvise(shard.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass  # Advisory only; network filesystems may not support it.

        t0 = time.time()
        _candidates = [
            f"model.layers.{self.layer_idx}",
            f"language_model.model.layers.{self.layer_idx}",
            f"model.language_model.layers.{self.layer_idx}",
        ]
        try:
            weights = None
            for base_key in _candidates:
                try:
                    weights = loader.load_experts(base_key)
                    break
                except (ValueError, KeyError):
                    continue
            if weights is None:
                raise ValueError(f"No experts found for layer {self.layer_idx} under any prefix: {_candidates}")
        finally:
            # Returned tensors own their storage through the native load and sync below.
            self.loader = None
            cached_loader = NativeMoEWrapper._native_loader_cache
            if cached_loader is not None and cached_loader[1]() is loader:
                NativeMoEWrapper._native_loader_cache = None
            loader.close_all_handles()
        t1 = time.time()

        # Keep individual tensors instead of stacking - avoid expensive memory copy
        # weights["gate"], weights["up"], weights["down"] are lists of tensors per expert
        self.gate_weights = weights["gate"]  # list of tensors
        self.up_weights = weights["up"]
        self.down_weights = weights["down"]

        # BF16 has no scales, others have scales
        if self.method == "BF16":
            # BF16 doesn't have scales
            self.gate_scales = None
            self.up_scales = None
            self.down_scales = None
        else:
            # Convert scales to bf16 individually
            # self.gate_scales = [t.to(torch.bfloat16).contiguous() for t in weights["gate_scale"]]
            # self.up_scales = [t.to(torch.bfloat16).contiguous() for t in weights["up_scale"]]
            # self.down_scales = [t.to(torch.bfloat16).contiguous() for t in weights["down_scale"]]
            self.gate_scales = weights["gate_scale"]
            self.up_scales = weights["up_scale"]
            self.down_scales = weights["down_scale"]
            if self.method == "RAWINT4":
                assert self.gate_scales[0].dtype == torch.bfloat16, "Expected bf16 scales for RAWINT4"
            elif self.method == "FP8":
                if self.gate_scales[0].dtype != torch.float32:
                    self.gate_scales = [t.to(torch.float32).contiguous() for t in weights["gate_scale"]]
                    self.up_scales = [t.to(torch.float32).contiguous() for t in weights["up_scale"]]
                    self.down_scales = [t.to(torch.float32).contiguous() for t in weights["down_scale"]]
                assert self.gate_scales[0].dtype == torch.float32, "Expected float32 scales for FP8"
            elif self.method == "FP8_PERCHANNEL":
                if self.gate_scales[0].dtype != torch.float32:
                    self.gate_scales = [t.to(torch.float32).contiguous() for t in weights["gate_scale"]]
                    self.up_scales = [t.to(torch.float32).contiguous() for t in weights["up_scale"]]
                    self.down_scales = [t.to(torch.float32).contiguous() for t in weights["down_scale"]]
                assert self.gate_scales[0].dtype == torch.float32, "Expected float32 scales for FP8_PERCHANNEL"
            elif self.method == "MXFP4":
                # ue8m0 is losslessly representable in bf16 (8-bit exponent, 0 mantissa);
                # the loader has already done that conversion.
                assert self.gate_scales[0].dtype == torch.bfloat16, "Expected bf16 scales for MXFP4"
            elif self.method == "NVFP4":
                # e4m3 block scale x per-tensor global, folded to bf16 by the loader.
                assert self.gate_scales[0].dtype == torch.bfloat16, "Expected bf16 scales for NVFP4"
            elif self.method == "MXFP8":
                # ue8m0 scales stay as uint8; C++ convert_ue8m0_to_fp32 handles conversion.
                assert self.gate_scales[0].dtype == torch.uint8, "Expected uint8 (ue8m0) scales for MXFP8"

        t2 = time.time()

        # Build pointer lists: [numa_id][expert_id] -> pointer
        # Since RAWINT4/FP8/BF16 has no numa sharding, numa dimension is 1
        gate_ptrs = [[t.data_ptr() for t in self.gate_weights]]
        up_ptrs = [[t.data_ptr() for t in self.up_weights]]
        down_ptrs = [[t.data_ptr() for t in self.down_weights]]

        # BF16 has no scales, pass empty lists (will use 0/nullptr for consistency)
        if self.method == "BF16":
            gate_scale_ptrs = [[0 for _ in self.gate_weights]]
            up_scale_ptrs = [[0 for _ in self.up_weights]]
            down_scale_ptrs = [[0 for _ in self.down_weights]]
        else:
            gate_scale_ptrs = [[t.data_ptr() for t in self.gate_scales]]
            up_scale_ptrs = [[t.data_ptr() for t in self.up_scales]]
            down_scale_ptrs = [[t.data_ptr() for t in self.down_scales]]
        t3 = time.time()

        moe_config = MOEConfig(
            self.num_experts,
            self.num_experts_per_tok,
            self.hidden_size,
            self.moe_intermediate_size,
            self.gpu_experts_mask.data_ptr(),
        )
        moe_config.layer_idx = self.layer_idx
        moe_config.pool = self.cpu_infer.backend_
        moe_config.max_len = self.chunked_prefill_size
        # Clamp-before-SiLU; 0.0 = disabled. Read by `act_fn` in
        # operators/amx/la/amx.hpp via
        # `apply_activation` in operators/amx/moe_base.hpp. Re-checked here
        # (defence in depth) so a future caller that bypasses both the
        # experts.py and the __init__ guards still cannot apply the clamp on
        # unvalidated RAWINT4 / BF16 / FP8_PERCHANNEL / GPTQ_INT4 paths.
        # Origin: kt-sglang 耦合.
        if self.swiglu_limit != 0.0 and self.method not in (
            "FP8",
            "MXFP4",
            "MXFP8",
        ):
            raise ValueError(
                f"NativeMoEWrapper.load_weights: swiglu_limit="
                f"{self.swiglu_limit} with method={self.method!r}; clamp is "
                f"only valid for FP8/MXFP4/MXFP8."
            )
        moe_config.swiglu_limit = self.swiglu_limit

        # Use gate_projs instead of gate_proj for per-expert pointers
        moe_config.gate_projs = gate_ptrs
        moe_config.up_projs = up_ptrs
        moe_config.down_projs = down_ptrs
        moe_config.gate_scales = gate_scale_ptrs
        moe_config.up_scales = up_scale_ptrs
        moe_config.down_scales = down_scale_ptrs

        # Infer group_size from scale shape (column-major layout)
        # For gate/up projection: in_features = hidden_size
        # So: group_size = hidden_size / scale.shape[1]

        retain_source_weights = False
        if self.method == "RAWINT4":
            group_size = self.hidden_size // self.gate_scales[0].shape[1]
            moe_config.quant_config.bits = 4
            moe_config.quant_config.group_size = group_size
            moe_config.quant_config.zero_point = False
            backend_cls = _select_rawint4_backend(group_size)
            if backend_cls is None:
                raise RuntimeError(
                    "No RAWINT4 backend is available after runtime selection for "
                    f"group_size={group_size}. AMX (AMXInt4_KGroup_MOE) is preferred; "
                    f"AVX-VNNI-256 supports positive multiples of 32 up to "
                    f"{_AVXVNNI256_RAW_INT4_MAX_GROUP_SIZE}; AVX2 (AVX2RawInt4_MOE) is used as the final fallback."
                )
            retain_source_weights = backend_cls is AVX2RawInt4_MOE
            if retain_source_weights and _MOE_HOLDS_BORROWED:
                # It reads these weights in place, also from work still queued or recorded once this wrapper is gone.
                self.moe = backend_cls(moe_config, (self.gate_weights, self.up_weights, self.down_weights))
            else:
                self.moe = backend_cls(moe_config)
        elif self.method == "MXFP4":
            # MXFP4: E2M1 nibble-packed weights, ue8m0/bf16 per-32 group scale
            # (e.g. DeepSeek-V4-Flash routed experts)
            group_size = self.hidden_size // self.gate_scales[0].shape[1]
            moe_config.quant_config.bits = 4
            moe_config.quant_config.group_size = group_size
            moe_config.quant_config.zero_point = False
            backend_cls = _select_mxfp4_backend()
            if backend_cls is None:
                raise RuntimeError(
                    "No MXFP4 backend available after runtime selection. "
                    "Compile with AVX512_BF16 (AMXFP4_KGroup_MOE) or AVX2 (AVX2MXFP4_MOE)."
                )
            self.moe = backend_cls(moe_config)
        elif self.method == "NVFP4":
            # NVFP4: same E2M1 nibble packing as MXFP4, but a per-16 block scale
            # in E4M3 times a per-tensor global scale. The loader has already
            # folded both into one bf16 scale per group, so the FP4 kernel runs
            # this unchanged -- only group_size differs (16 vs 32).
            group_size = self.hidden_size // self.gate_scales[0].shape[1]
            if group_size != 16:
                raise RuntimeError(
                    f"NVFP4 expects group_size 16, derived {group_size} from "
                    f"hidden_size={self.hidden_size} and scale shape "
                    f"{tuple(self.gate_scales[0].shape)}."
                )
            moe_config.quant_config.bits = 4
            moe_config.quant_config.group_size = group_size
            moe_config.quant_config.zero_point = False
            backend_cls = _select_mxfp4_backend()
            if backend_cls is None:
                raise RuntimeError(
                    "No FP4 backend available for NVFP4 after runtime selection. "
                    "Compile with AVX512_BF16 (AMXFP4_KGroup_MOE) or AVX2 (AVX2MXFP4_MOE)."
                )
            if backend_cls is not AVX2MXFP4_MOE:
                # Only the AVX2 kernel has the group-16 path; the AMX FP4 kernel
                # is built around a 32-value k-group.
                raise RuntimeError(
                    "NVFP4 (group_size 16) currently requires the AVX2 FP4 backend. "
                    "Set KT_MXFP4_BACKEND=avx2, or extend the AMX kernel to group-16."
                )
            self.moe = backend_cls(moe_config)
        elif self.method == "MXFP8":
            # MXFP8: FP8 E4M3fn byte weights, ue8m0/uint8 per-32 group scale
            # (e.g. MiniMax-M3-Preview)
            group_size = self.hidden_size // self.gate_scales[0].shape[1]
            moe_config.quant_config.bits = 8
            moe_config.quant_config.group_size = group_size
            moe_config.quant_config.zero_point = False
            moe_config.swiglu_alpha = getattr(self, "_swiglu_alpha", 0.0)
            backend_cls = _select_mxfp8_backend()
            if backend_cls is None:
                raise RuntimeError(
                    "No MXFP8 backend available after runtime selection. "
                    "Compile with AVX512+VBMI (AMXMXFP8_KGroup_MOE) or AVX2 (AVX2MXFP8_MOE)."
                )
            self.moe = backend_cls(moe_config)
        elif self.method == "FP8":
            moe_config.quant_config.bits = 8
            moe_config.quant_config.group_size = 128
            moe_config.quant_config.zero_point = False
            if _HAS_FP8_SUPPORT:
                self.moe = AMXFP8_MOE(moe_config)
            else:
                self.moe = AVX2FP8_MOE(moe_config)
        elif self.method == "FP8_PERCHANNEL":
            moe_config.quant_config.bits = 8
            moe_config.quant_config.per_channel = True
            moe_config.quant_config.zero_point = False
            self.moe = AMXFP8PerChannel_MOE(moe_config)
        elif self.method == "GPTQ_INT4":
            # GPTQ symmetric INT4: qweight (int32) + scales (fp32)
            actual_gs = _validate_gptq_int4_tensors(
                self.gate_weights,
                self.up_weights,
                self.down_weights,
                self.gate_scales,
                self.up_scales,
                self.down_scales,
                self.hidden_size,
                self.moe_intermediate_size,
                method=self.method,
            )
            moe_config.quant_config.bits = 4
            moe_config.quant_config.group_size = actual_gs
            moe_config.quant_config.zero_point = False
            backend_cls = _select_gptq_int4_backend(actual_gs)
            if backend_cls is None:
                raise RuntimeError(
                    "No GPTQ_INT4 backend is available after runtime selection for "
                    f"group_size={actual_gs}. AVX-VNNI-256 supports positive multiples of 32 up to "
                    f"{_AVXVNNI256_GPTQ_INT4_MAX_GROUP_SIZE}; AVX2 is used as the fallback when available."
                )
            self.moe = backend_cls(moe_config)
            if self._vnni_npu:
                self.moe.enable_hot_npu_prefill()
        elif self.method == "SYCL_GPTQ_INT4":
            # Same symmetric GPTQ tensor layout as GPTQ_INT4; execution is on
            # the selected SYCL device.
            actual_gs = _validate_gptq_int4_tensors(
                self.gate_weights,
                self.up_weights,
                self.down_weights,
                self.gate_scales,
                self.up_scales,
                self.down_scales,
                self.hidden_size,
                self.moe_intermediate_size,
                method=self.method,
            )
            moe_config.quant_config.bits = 4
            moe_config.quant_config.group_size = actual_gs
            moe_config.quant_config.zero_point = False
            _preflight_sycl_device()
            self.moe = _select_sycl_int4_backend()(moe_config)
            if self._xmx_npu:
                self.moe.enable_hot_npu_prefill()
        elif self.method == "BF16":
            # BF16 has no quantization config needed
            # Prefer AMX backend, fall back to AVX2
            if _HAS_BF16_SUPPORT:
                self.moe = AMXBF16_MOE(moe_config)
            else:
                self.moe = AVX2BF16_MOE(moe_config)
        t4 = time.time()

        self.cpu_infer.submit(self.moe.load_weights_task(physical_to_logical_map_cpu.data_ptr()))
        self.cpu_infer.sync()
        t5 = time.time()

        # AVX2 RAWINT4 borrows the per-expert mmap pointers instead of copying
        # weights. Keep their tensor owners alive for the lifetime of this wrapper
        # (and, on XPU builds, of the MoE, which holds them too).
        if not retain_source_weights:
            del self.gate_weights
            del self.up_weights
            del self.down_weights
        if self.gate_scales is not None:
            del self.gate_scales
            del self.up_scales
            del self.down_scales

        if self.method == "SYCL_GPTQ_INT4" and (self._xmx_npu or os.getenv("KT_SYCL_XMX_LOW_MEMORY") == "1"):
            # Return the unused host heap pages from unpacked loader metadata
            # and FP32 source scales before constructing the next layer.
            del weights
            trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
            if trim is not None:
                trim(0)

        t6 = time.time()

        print(
            f"[NativeMoEWrapper Layer {self.layer_idx}] "
            f"load_experts: {(t1-t0)*1000:.1f}ms, "
            f"prepare_tensors: {(t2-t1)*1000:.1f}ms, "
            f"build_ptrs: {(t3-t2)*1000:.1f}ms, "
            f"create_moe: {(t4-t3)*1000:.1f}ms, "
            f"cpp_load_weights: {(t5-t4)*1000:.1f}ms, "
            f"cleanup: {(t6-t5)*1000:.1f}ms, "
            f"total: {(t6-t0)*1000:.1f}ms"
        )

    def submit_write_weight_scale_to_buffer(
        self,
        gpu_tp_count: int,
        expert_id: int,
        w13_weight_ptrs,
        w13_scale_ptrs,
        w2_weight_ptrs,
        w2_scale_ptrs,
    ):
        """
        Submit the write_weight_scale_to_buffer task for RAWINT4 KGroup AMX implementation.

        This method submits the C++-exposed task `write_weight_scale_to_buffer_task` to the
        shared CPUInfer queue. The pointer lists should be plain integer lists (e.g. from
        tensor.data_ptr()).
        """
        if self.moe is None:
            raise RuntimeError("MoE instance not initialized; cannot submit write_weight_scale_to_buffer task.")

        if not hasattr(self.moe, "write_weight_scale_to_buffer_task"):
            raise NotImplementedError(
                "write_weight_scale_to_buffer_task is not available for this backend implementation."
            )

        self.cpu_infer.submit(
            self.moe.write_weight_scale_to_buffer_task(
                gpu_tp_count,
                expert_id,
                w13_weight_ptrs,
                w13_scale_ptrs,
                w2_weight_ptrs,
                w2_scale_ptrs,
            )
        )

    def sync_write_weight_scale_to_buffer(self):
        """
        Block until previously submitted write_weight_scale_to_buffer tasks finish.
        """
        # The CPUInfer.sync() call blocks until pending tasks complete.
        self.cpu_infer.sync()

    def run_layerwise_fp8_batch(
        self,
        transport,
        epoch: int,
        layer_id: int,
        expert_count: int,
    ):
        """Run one block-FP8 layer's native writer/H2D transport pipeline.

        The transport owns the hot per-expert protocol.  Python enters once per
        layer, while the C++ producer overlaps writing expert ``e + 1`` with
        each rank's local H2D copy of expert ``e``.
        """
        if self.method != "FP8":
            raise RuntimeError("run_layerwise_fp8_batch is only valid for the block-FP8 NativeMoEWrapper backend")
        if self.moe is None:
            raise RuntimeError("MoE instance not initialized; cannot run FP8 layerwise transport.")
        if not hasattr(self.moe, "run_layerwise_fp8_batch"):
            raise NotImplementedError("The installed kt-kernel extension does not expose run_layerwise_fp8_batch.")
        # The native batch calls the shared NUMA distributor directly.  Drain
        # CPUInfer first so it cannot race a previously queued task against the
        # non-reentrant distributor state.
        self.cpu_infer.sync()
        return self.moe.run_layerwise_fp8_batch(
            transport,
            epoch,
            layer_id,
            expert_count,
        )
