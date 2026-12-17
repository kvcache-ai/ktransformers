# Full-weight checkpoint utilities for KT SFT
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import gc
import hashlib
import json
import logging
import math
import os
import uuid
import weakref
from typing import Any

import torch

from .dist_utils import _distributed_rank_world_size

logger = logging.getLogger(__name__)

FULL_WEIGHT_CHECKPOINT_FORMAT = "kt_full_experts"
FULL_WEIGHT_CHECKPOINT_VERSION = 1
PACKED_POOL_FORMAT_VERSION = 1
FULL_WEIGHT_INDEX_NAME = "kt_full_experts.index.json"
_PROJECTION_NAMES = ("gate_proj", "up_proj", "down_proj")
_SHORT_PROJ = {"gate_proj": "gate", "up_proj": "up", "down_proj": "down"}
_DTYPE_NAME = "BF16"


def _is_packed_wrapper(wrapper: Any) -> bool:
    return bool(getattr(getattr(wrapper, "wrapper", None), "is_packed_full_weight", False))


def _physical_map_sha256(backend: Any, expert_num: int) -> str:
    p2l = getattr(backend, "_physical_to_logical_map_cpu", None)
    if isinstance(p2l, torch.Tensor):
        arr = p2l.detach().to(device="cpu", dtype=torch.int64).contiguous()
    else:
        arr = torch.arange(expert_num, dtype=torch.int64, device="cpu")
    return hashlib.sha256(memoryview(arr.view(torch.uint8).numpy())).hexdigest()


def build_full_weight_layout(wrappers: list[Any]) -> dict[str, Any]:
    """Build the storage layout fingerprint stored in kt_full_experts.index.json."""
    full_wrappers = sorted(_full_weight_wrappers(wrappers), key=lambda item: int(item.layer_idx))
    if not full_wrappers:
        raise RuntimeError("No full-weight KT wrappers provided")
    storages: set[str] = set()
    backends: set[str] = set()
    tp_counts: set[int] = set()
    layer_layouts: dict[str, dict[str, Any]] = {}
    for wrapper in full_wrappers:
        backend = getattr(wrapper, "wrapper", None)
        if backend is None:
            raise RuntimeError(f"Layer {wrapper.layer_idx}: rank 0 does not own the KT Full backend")
        storage = "packed" if _is_packed_wrapper(wrapper) else "legacy"
        storages.add(storage)
        backends.add(str(getattr(backend, "method", "AMXBF16_SFT")))
        tp_counts.add(int(getattr(backend, "threadpool_count", 1)))
        shapes = _expected_shapes(wrapper)
        expert_num = int(wrapper.moe_config.expert_num)
        layer_layouts[str(int(wrapper.layer_idx))] = {
            "expert_num": expert_num,
            "projections": {name: [shapes[name][1], shapes[name][2]] for name in _PROJECTION_NAMES},
            "physical_to_logical_map_sha256": _physical_map_sha256(backend, expert_num),
        }
    if len(storages) != 1:
        raise RuntimeError(f"Mixed full-weight storage modes are unsupported: {sorted(storages)}")
    storage = next(iter(storages))
    first = next(iter(layer_layouts.values()))
    uniform_e = len({v["expert_num"] for v in layer_layouts.values()}) == 1
    uniform_p = len({json.dumps(v["projections"], sort_keys=True) for v in layer_layouts.values()}) == 1
    uniform_m = len({v["physical_to_logical_map_sha256"] for v in layer_layouts.values()}) == 1
    return {
        "storage": storage,
        "backend": next(iter(backends)) if len(backends) == 1 else "per_layer",
        "tp_count": next(iter(tp_counts)) if len(tp_counts) == 1 else "per_layer",
        "pool_format_version": PACKED_POOL_FORMAT_VERSION if storage == "packed" else 0,
        "expert_num": first["expert_num"] if uniform_e else "per_layer",
        "projections": first["projections"] if uniform_p else "per_layer",
        "physical_to_logical_map_sha256": first["physical_to_logical_map_sha256"] if uniform_m else "per_layer",
        "layers": layer_layouts,
    }


def _backend_packed_parameters(wrapper: Any) -> dict[str, tuple[torch.nn.Parameter, ...]]:
    backend = getattr(wrapper, "wrapper", None)
    if backend is None:
        raise RuntimeError(f"Layer {wrapper.layer_idx}: rank 0 does not own the KT Full backend")
    tp_count = int(getattr(backend, "threadpool_count", 1))
    packed_map = getattr(backend, "_packed_proj_params", None) or {}
    out: dict[str, tuple[torch.nn.Parameter, ...]] = {}
    for name in _PROJECTION_NAMES:
        parts = packed_map.get(name)
        if not parts or len(parts) != tp_count or not all(isinstance(p, torch.nn.Parameter) for p in parts):
            raise RuntimeError(f"Layer {wrapper.layer_idx}: missing packed Parameters for {name} (tp_count={tp_count})")
        out[name] = tuple(parts)
    return out


def _validate_packed_parameter_set(wrapper: Any, packed_params: dict[str, tuple[torch.nn.Parameter, ...]]) -> None:
    backend = wrapper.wrapper
    moe = getattr(backend, "moe", None)
    if moe is None:
        raise RuntimeError(f"Layer {wrapper.layer_idx}: missing C++ MOE instance for packed full-weight storage")
    expected_shapes = _expected_shapes(wrapper)
    tp_count = int(getattr(backend, "threadpool_count", 1))
    for name, parts in packed_params.items():
        total_expected_bytes = int(expected_shapes[name][0] * expected_shapes[name][1] * expected_shapes[name][2] * 2)
        seen_bytes = 0
        for tp_part, param in enumerate(parts):
            ptr, pool_nbytes = moe.forward_weight_pool(_SHORT_PROJ[name], tp_part)
            if param.ndim != 1 or int(param.numel()) * 2 != int(pool_nbytes):
                raise RuntimeError(
                    f"Layer {wrapper.layer_idx} {name}.tp{tp_part} packed byte-size mismatch: "
                    f"got shape={tuple(param.shape)} ({param.numel() * 2} B), expected 1-D ({pool_nbytes} B)"
                )
            if int(param.data_ptr()) != int(ptr):
                raise RuntimeError(
                    f"Layer {wrapper.layer_idx} {name}.tp{tp_part} Parameter does not alias C++ forward pool"
                )
            if (
                param.dtype != torch.bfloat16
                or param.device.type != "cpu"
                or not param.is_contiguous()
                or not param.requires_grad
            ):
                raise RuntimeError(
                    f"Layer {wrapper.layer_idx} {name}.tp{tp_part} must be a contiguous CPU BF16 trainable Parameter"
                )
            seen_bytes += int(pool_nbytes)
        if seen_bytes != total_expected_bytes or len(parts) != tp_count:
            raise RuntimeError(
                f"Layer {wrapper.layer_idx} {name} total packed bytes mismatch: got {seen_bytes}, expected {total_expected_bytes}"
            )


def _ensure_staging(
    staging: dict[str, torch.Tensor] | None, expected_shapes: dict[str, tuple[int, ...]]
) -> dict[str, torch.Tensor]:
    if staging is not None and all(tuple(staging[n].shape) == expected_shapes[n] for n in _PROJECTION_NAMES):
        return staging
    return {name: torch.empty(expected_shapes[name], dtype=torch.bfloat16, device="cpu") for name in _PROJECTION_NAMES}


def validate_full_weight_optimizer_state(
    wrappers: list[Any],
    checkpoint_path: str | os.PathLike[str],
    optimizer_state_dict: dict[str, Any] | None = None,
    optimizer_params: list[tuple[str, torch.nn.Parameter]] | None = None,
) -> None:
    """Reject loading optimizer state when checkpoint layout fingerprint or tensor shape mismatches runtime."""
    full_wrappers = _full_weight_wrappers(wrappers)
    if not full_wrappers:
        return
    checkpoint_dir = resolve_full_weight_checkpoint(checkpoint_path)
    if checkpoint_dir is None:
        raise FileNotFoundError(f"No {FULL_WEIGHT_INDEX_NAME} found at {checkpoint_path}")
    index = _read_index(checkpoint_dir)
    expected = build_full_weight_layout(full_wrappers)
    saved = index.get("layout")
    if saved is None:
        if expected["storage"] == "packed":
            raise ValueError(
                "Refusing to load optimizer state into packed full-weight storage: checkpoint index predates "
                "the 'layout' field (legacy 3-D [E, I, H] checkpoint). Parameter safetensors remain compatible "
                "and may be loaded without optimizer state."
            )
    elif saved != expected:
        diffs = [
            f"{k}: checkpoint={saved.get(k)!r} != runtime={expected.get(k)!r}"
            for k in sorted(set(saved) | set(expected))
            if saved.get(k) != expected.get(k)
        ]
        raise ValueError(
            "Refusing to load optimizer state due to full-weight layout fingerprint mismatch "
            f"({'; '.join(diffs)}). Parameter safetensors remain compatible without optimizer state."
        )
    if optimizer_state_dict is None:
        return
    if optimizer_params is None:
        optimizer_params = [
            (f"kt.layers.{int(w.layer_idx)}.experts.base.{rel}", p)
            for w in sorted(full_wrappers, key=lambda item: int(item.layer_idx))
            for rel, p in (
                w.wrapper.iter_full_weight_named_params()
                if hasattr(w.wrapper, "iter_full_weight_named_params")
                else _backend_parameters(w).items()
            )
        ]
    state = optimizer_state_dict.get("state", {})
    groups = optimizer_state_dict.get("param_groups") or []
    ordered_keys = [pid for grp in groups for pid in grp.get("params", ())]
    if not ordered_keys:
        ordered_keys = list(range(len(optimizer_params)))
    for (pname, param), pid in zip(optimizer_params, ordered_keys):
        entry = state.get(pid) or state.get(str(pid)) or {}
        for sk, sv in entry.items():
            if not isinstance(sv, torch.Tensor) or sv.ndim == 0:
                continue
            if tuple(sv.shape) != tuple(param.shape):
                hint = (
                    " (appears to be a legacy 3-D row-major [E, I, H]/[E, H, I] optimizer state)"
                    if expected["storage"] == "packed" and sv.ndim == 3
                    else ""
                )
                raise ValueError(
                    f"Refusing to load optimizer state tensor '{sk}' for '{pname}': "
                    f"checkpoint shape {tuple(sv.shape)} != runtime {expected['storage']} shape "
                    f"{tuple(param.shape)}{hint}."
                )


_ACTIVE_FULL_WEIGHT_BACKENDS: weakref.WeakSet[Any] = weakref.WeakSet()
_OPTIMIZER_LAYOUT_PRE_HOOK_HANDLE: Any = None


def _ensure_optimizer_layout_pre_hook() -> None:
    global _OPTIMIZER_LAYOUT_PRE_HOOK_HANDLE
    if _OPTIMIZER_LAYOUT_PRE_HOOK_HANDLE is not None:
        return
    import torch.optim.optimizer as _opt_mod

    register = getattr(_opt_mod, "register_optimizer_step_pre_hook", None)
    if register is not None:
        _OPTIMIZER_LAYOUT_PRE_HOOK_HANDLE = register(_kt_full_weight_optimizer_step_pre_hook)


def register_full_weight_backend_for_layout_check(backend: Any) -> None:
    """Register a full-weight KT backend so pre-step layout checks guard resumed optimizer state."""
    if backend is None:
        return
    if not getattr(backend, "_full_weight_grad", False) and not hasattr(backend, "gate_proj_buf"):
        return
    try:
        _ACTIVE_FULL_WEIGHT_BACKENDS.add(backend)
    except TypeError:
        return
    _ensure_optimizer_layout_pre_hook()


def _iter_backend_params(backend: Any) -> list[tuple[str, torch.nn.Parameter]]:
    if hasattr(backend, "iter_full_weight_named_params"):
        return list(backend.iter_full_weight_named_params())
    return [
        (name, param)
        for name in _PROJECTION_NAMES
        if isinstance((param := getattr(backend, f"{name}_buf", None)), torch.nn.Parameter)
    ]


def _expected_backend_param_spec(
    backend: Any, rel_name: str, param: torch.nn.Parameter
) -> tuple[str, tuple[int, ...], int]:
    if ".tp" in rel_name:
        base_proj, tp_suffix = rel_name.rsplit(".tp", 1)
        tp_part = int(tp_suffix)
    else:
        base_proj = rel_name
        tp_part = 0
    if bool(getattr(backend, "is_packed_full_weight", False)):
        moe = getattr(backend, "moe", None)
        if moe is None:
            raise RuntimeError(
                f"Layer {getattr(backend, 'layer_idx', '?')}: missing C++ MOE instance during layout validation"
            )
        _, pool_nbytes = moe.forward_weight_pool(_SHORT_PROJ[base_proj], tp_part)
        expected_numel = int(pool_nbytes) // 2
        return "packed", (expected_numel,), expected_numel
    if (
        hasattr(backend, "num_experts")
        and hasattr(backend, "moe_intermediate_size")
        and hasattr(backend, "hidden_size")
    ):
        expert_num = int(backend.num_experts)
        intermediate_size = int(backend.moe_intermediate_size)
        hidden_size = int(backend.hidden_size)
        if base_proj in ("gate_proj", "up_proj"):
            shape = (expert_num, intermediate_size, hidden_size)
        elif base_proj == "down_proj":
            shape = (expert_num, hidden_size, intermediate_size)
        else:
            raise ValueError(
                f"Layer {getattr(backend, 'layer_idx', '?')}: unexpected full-weight projection {rel_name!r}"
            )
        return "legacy", shape, int(math.prod(shape))
    shape = tuple(int(d) for d in param.shape)
    return "legacy", shape, int(param.numel())


def _state_has_moment_tensors(entry: Any) -> bool:
    if not isinstance(entry, dict):
        return False
    return isinstance(entry.get("exp_avg"), torch.Tensor) or isinstance(entry.get("exp_avg_sq"), torch.Tensor)


def _find_optimizers_with_state_for_backends(backends: list[Any]) -> list[torch.optim.Optimizer]:
    seen_ids: set[int] = set()
    found: list[torch.optim.Optimizer] = []
    for backend in backends:
        for _, param in _iter_backend_params(backend):
            refs = gc.get_referrers(param)
            try:
                for ref in refs:
                    if not isinstance(ref, dict) or param not in ref:
                        continue
                    if not _state_has_moment_tensors(ref.get(param)):
                        continue
                    r2_list = gc.get_referrers(ref)
                    try:
                        for r2 in r2_list:
                            if not isinstance(r2, dict) or r2.get("state") is not ref:
                                continue
                            r3_list = gc.get_referrers(r2)
                            try:
                                for r3 in r3_list:
                                    if isinstance(r3, torch.optim.Optimizer) and r3.state is ref:
                                        oid = id(r3)
                                        if oid not in seen_ids:
                                            seen_ids.add(oid)
                                            found.append(r3)
                            finally:
                                del r3_list
                    finally:
                        del r2_list
            finally:
                del refs
            if found:
                return found
    return found


def _validate_index_layout_diffs(expected: dict[str, Any], saved_layout: Any) -> list[str]:
    if saved_layout is None:
        if expected["storage"] == "packed":
            return [
                "index layout mismatch: checkpoint index predates the 'layout' field "
                "(legacy 3-D [E, I, H] checkpoint) != runtime storage='packed'"
            ]
        return []
    if not isinstance(saved_layout, dict):
        return [
            f"index layout mismatch: invalid checkpoint layout {saved_layout!r} != runtime storage={expected['storage']!r}"
        ]
    if saved_layout == expected:
        return []
    diffs: list[str] = []
    for k in sorted((set(saved_layout) | set(expected)) - {"layers"}):
        if saved_layout.get(k) != expected.get(k):
            diffs.append(f"layout.{k}: checkpoint={saved_layout.get(k)!r} != runtime={expected.get(k)!r}")
    saved_layers = saved_layout.get("layers") if isinstance(saved_layout.get("layers"), dict) else {}
    exp_layers = expected.get("layers") if isinstance(expected.get("layers"), dict) else {}
    if saved_layers != exp_layers:
        for lk in sorted(
            set(saved_layers) | set(exp_layers),
            key=lambda x: (int(x) if str(x).isdigit() else -1, str(x)),
        ):
            if saved_layers.get(lk) != exp_layers.get(lk):
                diffs.append(
                    f"layout.layers[{lk}]: checkpoint={saved_layers.get(lk)!r} != runtime={exp_layers.get(lk)!r}"
                )
                if len(diffs) >= 8:
                    break
    return diffs


def _validate_backend_optimizer_tensors(backend: Any, optimizer: torch.optim.Optimizer) -> list[str]:
    errors: list[str] = []
    layer_idx = getattr(backend, "layer_idx", "?")
    for rel_name, param in _iter_backend_params(backend):
        entry = optimizer.state.get(param)
        if not isinstance(entry, dict):
            continue
        storage_mode, expected_shape, expected_numel = _expected_backend_param_spec(backend, rel_name, param)
        for state_key in ("exp_avg", "exp_avg_sq"):
            sv = entry.get(state_key)
            if not isinstance(sv, torch.Tensor):
                continue
            actual_shape = tuple(sv.shape)
            actual_numel = int(sv.numel())
            if actual_shape != expected_shape or actual_numel != expected_numel:
                errors.append(
                    f"layer {layer_idx} proj '{rel_name}' state '{state_key}': "
                    f"expected {storage_mode} shape={expected_shape} numel={expected_numel}, "
                    f"got shape={actual_shape} numel={actual_numel}"
                )
    return errors


def _optimizer_owns_any_backend_param(optimizer: torch.optim.Optimizer, backends: list[Any]) -> bool:
    backend_param_ids = {id(param) for backend in backends for _, param in _iter_backend_params(backend)}
    if not backend_param_ids:
        return False
    for group in optimizer.param_groups:
        for p in group.get("params", ()):
            if id(p) in backend_param_ids:
                return True
    return False


def validate_resumed_full_weight_optimizer_layout(
    backend: Any,
    optimizer: torch.optim.Optimizer | None = None,
) -> None:
    """Validate checkpoint layout fingerprint and resumed optimizer exp_avg/exp_avg_sq shapes before step."""
    meta = getattr(backend, "_pending_resume_checkpoint_meta", None)
    if meta is not None and meta.get("validated", False):
        return

    if meta is not None:
        backends = [b for ref in meta.get("backend_refs", ()) if (b := ref()) is not None]
        if not backends:
            backends = [backend]
    else:
        backends = [backend]

    if optimizer is None:
        optimizers = _find_optimizers_with_state_for_backends(backends)
        if not optimizers:
            return
    else:
        has_state = any(
            _state_has_moment_tensors(optimizer.state.get(param))
            for b in backends
            for _, param in _iter_backend_params(b)
        )
        if not has_state:
            if _optimizer_owns_any_backend_param(optimizer, backends):
                if meta is not None:
                    meta["validated"] = True
                for b in backends:
                    validated = getattr(b, "_validated_optimizers", None)
                    if validated is not None:
                        validated.add(optimizer)
            return
        optimizers = [optimizer]

    for opt in optimizers:
        errors: list[str] = []
        if meta is not None and not meta.get("validated", False):
            expected_layout = meta.get("expected_layout")
            if isinstance(expected_layout, dict):
                errors.extend(_validate_index_layout_diffs(expected_layout, meta.get("index_layout")))
        for b in backends:
            errors.extend(_validate_backend_optimizer_tensors(b, opt))
        if errors:
            raise ValueError(
                "Refusing to run optimizer step due to KT full-weight layout mismatch: "
                + "; ".join(errors)
                + ". Parameter safetensors remain cross-layout compatible only without optimizer state."
            )
        for b in backends:
            validated = getattr(b, "_validated_optimizers", None)
            if validated is not None:
                validated.add(opt)

    if meta is not None:
        meta["validated"] = True


def _kt_full_weight_optimizer_step_pre_hook(optimizer: torch.optim.Optimizer, args: Any, kwargs: Any) -> None:
    del args, kwargs
    live_backends = list(_ACTIVE_FULL_WEIGHT_BACKENDS)
    if not live_backends:
        return
    seen_meta_ids: set[int] = set()
    for backend in live_backends:
        meta = getattr(backend, "_pending_resume_checkpoint_meta", None)
        if meta is not None and not meta.get("validated", False):
            mid = id(meta)
            if mid in seen_meta_ids:
                continue
            seen_meta_ids.add(mid)
            validate_resumed_full_weight_optimizer_layout(backend, optimizer=optimizer)
            continue
        validated = getattr(backend, "_validated_optimizers", None)
        if validated is not None and optimizer in validated:
            continue
        if not optimizer.state:
            continue
        has_state = any(
            _state_has_moment_tensors(optimizer.state.get(param)) for _, param in _iter_backend_params(backend)
        )
        if not has_state:
            continue
        errors = _validate_backend_optimizer_tensors(backend, optimizer)
        if errors:
            raise ValueError(
                "Refusing to run optimizer step due to KT full-weight optimizer state shape mismatch: "
                + "; ".join(errors)
                + "."
            )
        if validated is not None:
            validated.add(optimizer)


def resolve_full_weight_checkpoint(path: str | os.PathLike[str] | None) -> str | None:
    """Return the checkpoint directory when *path* contains a KT Full index."""
    if path is None:
        return None
    candidate = os.fspath(path)
    if os.path.isfile(candidate):
        if os.path.basename(candidate) != FULL_WEIGHT_INDEX_NAME:
            return None
        return os.path.dirname(os.path.abspath(candidate))
    index_path = os.path.join(candidate, FULL_WEIGHT_INDEX_NAME)
    if os.path.isfile(index_path):
        return os.path.abspath(candidate)
    return None


def _full_weight_wrappers(wrappers: list[Any]) -> list[Any]:
    return [wrapper for wrapper in wrappers if bool(getattr(wrapper, "_full_weight_grad", False))]


def _expected_shapes(wrapper: Any) -> dict[str, tuple[int, ...]]:
    moe_config = wrapper.moe_config
    expert_num = int(moe_config.expert_num)
    intermediate_size = int(moe_config.intermediate_size)
    hidden_size = int(wrapper.hidden_size)
    return {
        "gate_proj": (expert_num, intermediate_size, hidden_size),
        "up_proj": (expert_num, intermediate_size, hidden_size),
        "down_proj": (expert_num, hidden_size, intermediate_size),
    }


def _backend_parameters(wrapper: Any) -> dict[str, torch.nn.Parameter]:
    backend = getattr(wrapper, "wrapper", None)
    if backend is None:
        raise RuntimeError(f"Layer {wrapper.layer_idx}: rank 0 does not own the KT Full backend")

    params: dict[str, torch.nn.Parameter] = {}
    for name in _PROJECTION_NAMES:
        param = getattr(backend, f"{name}_buf", None)
        if not isinstance(param, torch.nn.Parameter):
            raise RuntimeError(f"Layer {wrapper.layer_idx}: missing authoritative Parameter {name}_buf")
        params[name] = param
    return params


def _validate_parameter_set(wrapper: Any, params: dict[str, torch.nn.Parameter]) -> None:
    expected_shapes = _expected_shapes(wrapper)
    for name, param in params.items():
        if tuple(param.shape) != expected_shapes[name]:
            raise RuntimeError(
                f"Layer {wrapper.layer_idx} {name}_buf shape mismatch: "
                f"got {tuple(param.shape)}, expected {expected_shapes[name]}"
            )
        if param.dtype != torch.bfloat16:
            raise RuntimeError(
                f"Layer {wrapper.layer_idx} {name}_buf dtype mismatch: got {param.dtype}, expected torch.bfloat16"
            )
        if param.device.type != "cpu":
            raise RuntimeError(f"Layer {wrapper.layer_idx} {name}_buf must be on CPU, got device={param.device}")
        if not param.is_contiguous():
            raise RuntimeError(f"Layer {wrapper.layer_idx} {name}_buf must be contiguous")
        if not param.requires_grad:
            raise RuntimeError(f"Layer {wrapper.layer_idx} {name}_buf must require gradients")


def _read_index(checkpoint_dir: str) -> dict[str, Any]:
    index_path = os.path.join(checkpoint_dir, FULL_WEIGHT_INDEX_NAME)
    try:
        with open(index_path, encoding="utf-8") as handle:
            index = json.load(handle)
    except FileNotFoundError:
        raise FileNotFoundError(f"Missing KT Full checkpoint index: {index_path}") from None
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Failed to read KT Full checkpoint index {index_path}: {exc}") from exc

    if index.get("format") != FULL_WEIGHT_CHECKPOINT_FORMAT:
        raise RuntimeError(
            f"Unsupported KT Full checkpoint format {index.get('format')!r}; "
            f"expected {FULL_WEIGHT_CHECKPOINT_FORMAT!r}"
        )
    if index.get("version") != FULL_WEIGHT_CHECKPOINT_VERSION:
        raise RuntimeError(
            f"Unsupported KT Full checkpoint version {index.get('version')!r}; "
            f"expected {FULL_WEIGHT_CHECKPOINT_VERSION}"
        )
    if index.get("dtype") != _DTYPE_NAME:
        raise RuntimeError(f"Unsupported KT Full checkpoint dtype {index.get('dtype')!r}; expected {_DTYPE_NAME}")
    if not isinstance(index.get("generation"), str) or not index["generation"]:
        raise RuntimeError("KT Full checkpoint index must contain a non-empty generation")
    layers = index.get("layers")
    if not isinstance(layers, dict):
        raise RuntimeError("KT Full checkpoint index must contain a 'layers' object")
    return index


def _safe_shard_path(checkpoint_dir: str, filename: Any) -> str:
    if not isinstance(filename, str) or not filename:
        raise RuntimeError(f"Invalid KT Full checkpoint shard filename: {filename!r}")
    if os.path.basename(filename) != filename:
        raise RuntimeError(f"KT Full checkpoint shard must be a basename: {filename!r}")
    return os.path.join(checkpoint_dir, filename)


def _inspect_layer_shard(
    checkpoint_dir: str,
    layer_idx: int,
    layer_entry: Any,
    expected_shapes: dict[str, tuple[int, ...]],
    expected_generation: str,
) -> str:
    from safetensors import safe_open

    if not isinstance(layer_entry, dict):
        raise RuntimeError(f"Layer {layer_idx}: invalid KT Full checkpoint index entry")
    indexed_shapes = layer_entry.get("shapes")
    expected_index_shapes = {name: list(expected_shapes[name]) for name in _PROJECTION_NAMES}
    if indexed_shapes != expected_index_shapes:
        raise RuntimeError(
            f"Layer {layer_idx}: KT Full checkpoint index shapes mismatch: "
            f"got {indexed_shapes!r}, expected {expected_index_shapes!r}"
        )
    shard_path = _safe_shard_path(checkpoint_dir, layer_entry.get("file"))
    if not os.path.isfile(shard_path):
        raise FileNotFoundError(f"Layer {layer_idx}: missing KT Full checkpoint shard {shard_path}")
    expected_size = layer_entry.get("size_bytes")
    if not isinstance(expected_size, int) or expected_size <= 0:
        raise RuntimeError(f"Layer {layer_idx}: invalid shard size in KT Full checkpoint index")
    actual_size = os.path.getsize(shard_path)
    if actual_size != expected_size:
        raise RuntimeError(
            f"Layer {layer_idx}: KT Full checkpoint shard size mismatch: "
            f"got {actual_size}, expected {expected_size}"
        )

    try:
        with safe_open(shard_path, framework="pt", device="cpu") as handle:
            keys = set(handle.keys())
            expected_keys = set(_PROJECTION_NAMES)
            if keys != expected_keys:
                raise RuntimeError(
                    f"Layer {layer_idx}: KT Full checkpoint keys mismatch: "
                    f"got {sorted(keys)}, expected {sorted(expected_keys)}"
                )
            metadata = handle.metadata() or {}
            if metadata.get("format") != FULL_WEIGHT_CHECKPOINT_FORMAT:
                raise RuntimeError(f"Layer {layer_idx}: invalid KT Full checkpoint shard format metadata")
            if metadata.get("version") != str(FULL_WEIGHT_CHECKPOINT_VERSION):
                raise RuntimeError(f"Layer {layer_idx}: invalid KT Full checkpoint shard version metadata")
            if metadata.get("generation") != expected_generation:
                raise RuntimeError(f"Layer {layer_idx}: shard generation metadata does not match the index")
            if metadata.get("layer_idx") != str(layer_idx):
                raise RuntimeError(f"Layer {layer_idx}: shard layer metadata does not match the index")

            for name in _PROJECTION_NAMES:
                tensor_slice = handle.get_slice(name)
                shape = tuple(tensor_slice.get_shape())
                dtype = tensor_slice.get_dtype()
                if shape != expected_shapes[name]:
                    raise RuntimeError(
                        f"Layer {layer_idx} {name} shape mismatch: " f"got {shape}, expected {expected_shapes[name]}"
                    )
                if dtype != _DTYPE_NAME:
                    raise RuntimeError(f"Layer {layer_idx} {name} dtype mismatch: got {dtype}, expected {_DTYPE_NAME}")
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Layer {layer_idx}: failed to inspect KT Full checkpoint shard: {exc}") from exc
    return shard_path


def save_full_weight_checkpoint(wrappers: list[Any], output_dir: str) -> bool:
    """Atomically publish rank-0 Full/Hybrid expert Parameters as per-layer shards."""
    full_wrappers = _full_weight_wrappers(wrappers)
    if not full_wrappers:
        return False

    rank, _ = _distributed_rank_world_size()
    if rank != 0:
        return False

    from safetensors.torch import save_file

    os.makedirs(output_dir, exist_ok=True)
    generation = uuid.uuid4().hex
    layer_entries: dict[str, dict[str, Any]] = {}
    created_paths: list[str] = []
    temporary_paths: list[str] = []
    seen_layers: set[int] = set()
    previous_index = None
    previous_checkpoint = resolve_full_weight_checkpoint(output_dir)
    if previous_checkpoint is not None:
        try:
            previous_index = _read_index(previous_checkpoint)
        except Exception:
            logger.warning("Existing KT Full checkpoint index is invalid; it will not be cleaned up", exc_info=True)

    staging: dict[str, torch.Tensor] | None = None
    try:
        for wrapper in sorted(full_wrappers, key=lambda item: int(item.layer_idx)):
            layer_idx = int(wrapper.layer_idx)
            if layer_idx < 0:
                raise RuntimeError(f"Invalid negative KT Full layer index {layer_idx}")
            if layer_idx in seen_layers:
                raise RuntimeError(f"Duplicate KT Full wrapper for layer {layer_idx}")
            seen_layers.add(layer_idx)

            filename = f"kt_full_experts-{generation}-layer-{layer_idx:05d}.safetensors"
            shard_path = os.path.join(output_dir, filename)
            temp_path = f"{shard_path}.tmp"
            temporary_paths.append(temp_path)
            if _is_packed_wrapper(wrapper):
                _validate_packed_parameter_set(wrapper, _backend_packed_parameters(wrapper))
                expected_shapes = _expected_shapes(wrapper)
                staging = _ensure_staging(staging, expected_shapes)
                wrapper.wrapper.unpack_full_weights_into(staging["gate_proj"], staging["up_proj"], staging["down_proj"])
                tensors = staging
                saved_shapes = {name: list(expected_shapes[name]) for name in _PROJECTION_NAMES}
            else:
                params = _backend_parameters(wrapper)
                _validate_parameter_set(wrapper, params)
                tensors = {name: param.detach() for name, param in params.items()}
                saved_shapes = {name: list(params[name].shape) for name in _PROJECTION_NAMES}
            save_file(
                tensors,
                temp_path,
                metadata={
                    "format": FULL_WEIGHT_CHECKPOINT_FORMAT,
                    "version": str(FULL_WEIGHT_CHECKPOINT_VERSION),
                    "generation": generation,
                    "layer_idx": str(layer_idx),
                },
            )
            os.replace(temp_path, shard_path)
            temporary_paths.remove(temp_path)
            created_paths.append(shard_path)
            layer_entries[str(layer_idx)] = {
                "file": filename,
                "size_bytes": os.path.getsize(shard_path),
                "shapes": saved_shapes,
            }

        index = {
            "format": FULL_WEIGHT_CHECKPOINT_FORMAT,
            "version": FULL_WEIGHT_CHECKPOINT_VERSION,
            "dtype": _DTYPE_NAME,
            "generation": generation,
            "layout": build_full_weight_layout(full_wrappers),
            "layers": layer_entries,
        }
        index_path = os.path.join(output_dir, FULL_WEIGHT_INDEX_NAME)
        temp_index_path = f"{index_path}.{generation}.tmp"
        temporary_paths.append(temp_index_path)
        with open(temp_index_path, "w", encoding="utf-8") as handle:
            json.dump(index, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_index_path, index_path)
        temporary_paths.remove(temp_index_path)
    except Exception:
        for path in temporary_paths:
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
        for path in created_paths:
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
        raise
    finally:
        del staging

    if previous_index is not None:
        for entry in previous_index.get("layers", {}).values():
            if not isinstance(entry, dict):
                continue
            try:
                old_path = _safe_shard_path(output_dir, entry.get("file"))
            except RuntimeError:
                continue
            if old_path not in created_paths:
                try:
                    os.remove(old_path)
                except FileNotFoundError:
                    pass
                except OSError:
                    logger.warning("Failed to remove superseded KT Full checkpoint shard %s", old_path)

    logger.info(
        "Saved KT Full checkpoint generation %s with %d layer shards to %s",
        generation,
        len(layer_entries),
        output_dir,
    )
    return True


def load_full_weight_layer(
    checkpoint_path: str,
    *,
    layer_idx: int,
    expected_shapes: dict[str, tuple[int, ...]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load and validate one logical layer for initial KT backend construction."""
    from safetensors import safe_open

    checkpoint_dir = resolve_full_weight_checkpoint(checkpoint_path)
    if checkpoint_dir is None:
        raise FileNotFoundError(f"No {FULL_WEIGHT_INDEX_NAME} found at {checkpoint_path}")
    index = _read_index(checkpoint_dir)
    entry = index["layers"].get(str(int(layer_idx)))
    if entry is None:
        raise RuntimeError(f"Layer {layer_idx}: missing from KT Full checkpoint index")
    shard_path = _inspect_layer_shard(
        checkpoint_dir,
        int(layer_idx),
        entry,
        expected_shapes,
        index["generation"],
    )
    with safe_open(shard_path, framework="pt", device="cpu") as handle:
        tensors = tuple(handle.get_tensor(name).contiguous() for name in _PROJECTION_NAMES)
    return tensors


def _load_full_weight_checkpoint_rank0(full_wrappers: list[Any], checkpoint_dir: str) -> int:
    from safetensors import safe_open

    wrapper_map: dict[int, Any] = {}
    parameter_map: dict[int, dict[str, torch.nn.Parameter]] = {}
    shard_map: dict[int, str] = {}
    index = _read_index(checkpoint_dir)

    for wrapper in full_wrappers:
        layer_idx = int(wrapper.layer_idx)
        if layer_idx in wrapper_map:
            raise RuntimeError(f"Duplicate KT Full wrapper for layer {layer_idx}")
        wrapper_map[layer_idx] = wrapper
        if _is_packed_wrapper(wrapper):
            _validate_packed_parameter_set(wrapper, _backend_packed_parameters(wrapper))
        else:
            params = _backend_parameters(wrapper)
            _validate_parameter_set(wrapper, params)
            parameter_map[layer_idx] = params

    saved_layers: set[int] = set()
    for key in index["layers"]:
        try:
            layer_idx = int(key)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"Invalid layer key in KT Full checkpoint index: {key!r}") from exc
        if layer_idx < 0 or str(layer_idx) != key or layer_idx in saved_layers:
            raise RuntimeError(f"Non-canonical or duplicate layer key in KT Full checkpoint index: {key!r}")
        saved_layers.add(layer_idx)
    expected_layers = set(wrapper_map)
    if saved_layers != expected_layers:
        missing = sorted(expected_layers - saved_layers)
        unexpected = sorted(saved_layers - expected_layers)
        raise RuntimeError(f"KT Full checkpoint layer set mismatch: missing={missing}, unexpected={unexpected}")

    for layer_idx, wrapper in wrapper_map.items():
        shard_map[layer_idx] = _inspect_layer_shard(
            checkpoint_dir,
            layer_idx,
            index["layers"][str(layer_idx)],
            _expected_shapes(wrapper),
            index["generation"],
        )

    try:
        with torch.no_grad():
            for layer_idx in sorted(wrapper_map):
                wrapper = wrapper_map[layer_idx]
                with safe_open(shard_map[layer_idx], framework="pt", device="cpu") as handle:
                    if _is_packed_wrapper(wrapper):
                        gate_proj = handle.get_tensor("gate_proj")
                        up_proj = handle.get_tensor("up_proj")
                        down_proj = handle.get_tensor("down_proj")
                        try:
                            wrapper.wrapper.reload_packed_full_weights_from_tensors(gate_proj, up_proj, down_proj)
                        finally:
                            del gate_proj, up_proj, down_proj
                    else:
                        for name in _PROJECTION_NAMES:
                            parameter_map[layer_idx][name].copy_(handle.get_tensor(name))
        ordered_wrappers = [wrapper_map[idx] for idx in sorted(wrapper_map)]
        backend_refs: list[Any] = []
        for w in ordered_wrappers:
            try:
                backend_refs.append(weakref.ref(w.wrapper))
            except TypeError:
                pass
        resume_meta = {
            "checkpoint_dir": checkpoint_dir,
            "index_layout": copy.deepcopy(index.get("layout")),
            "expected_layout": build_full_weight_layout(ordered_wrappers),
            "validated": False,
            "backend_refs": backend_refs,
        }
        for wrapper in ordered_wrappers:
            wrapper.wrapper._base_weights_dirty = True
            wrapper.wrapper._kt_full_checkpoint_load_failed = False
            wrapper.wrapper._pending_resume_checkpoint_meta = resume_meta
            validated = getattr(wrapper.wrapper, "_validated_optimizers", None)
            if validated is not None:
                validated.clear()
            register_full_weight_backend_for_layout_check(wrapper.wrapper)
    except Exception:
        for wrapper in wrapper_map.values():
            wrapper.wrapper._kt_full_checkpoint_load_failed = True
        raise
    return len(wrapper_map)


def load_full_weight_checkpoint(
    wrappers: list[Any], checkpoint_path: str, *, validate_optimizer_layout: bool = False
) -> bool:
    """Restore Full/Hybrid Parameters in place and synchronize failure across ranks."""
    full_wrappers = _full_weight_wrappers(wrappers)
    if not full_wrappers:
        return False

    checkpoint_dir = resolve_full_weight_checkpoint(checkpoint_path)
    rank, world_size = _distributed_rank_world_size()
    error_text: str | None = None
    loaded_layers = 0

    if rank == 0:
        if checkpoint_dir is None:
            error_text = f"No {FULL_WEIGHT_INDEX_NAME} found at {checkpoint_path}"
        else:
            try:
                if validate_optimizer_layout:
                    validate_full_weight_optimizer_state(full_wrappers, checkpoint_dir)
                loaded_layers = _load_full_weight_checkpoint_rank0(full_wrappers, checkpoint_dir)
            except Exception as exc:
                error_text = f"{type(exc).__name__}: {exc}"

    if world_size > 1:
        import torch.distributed as dist

        if dist.is_initialized():
            status: list[Any] = [{"error": error_text, "loaded_layers": loaded_layers} if rank == 0 else None]
            dist.broadcast_object_list(status, src=0)
            error_text = status[0]["error"]
            loaded_layers = int(status[0]["loaded_layers"])

    if error_text is not None:
        raise RuntimeError(f"Failed to load KT Full checkpoint: {error_text}")
    logger.info("Loaded KT Full checkpoint for %d layers from %s", loaded_layers, checkpoint_path)
    return True
