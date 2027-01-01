# SPDX-License-Identifier: Apache-2.0

import contextlib
import hashlib
import importlib
import json
import os
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
import unittest.mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")

REPO_ROOT = Path(__file__).resolve().parents[3]
KT_KERNEL_PYTHON = REPO_ROOT / "kt-kernel" / "python"


def _write_bf16_safetensors(path: Path, tensors: dict[str, tuple[int, ...]]) -> None:
    header: dict[str, dict[str, object]] = {}
    payload = bytearray()
    offset = 0
    for name, shape in tensors.items():
        numel = 1
        for dim in shape:
            numel *= dim
        nbytes = numel * 2
        header[name] = {
            "dtype": "BF16",
            "shape": list(shape),
            "data_offsets": [offset, offset + nbytes],
        }
        payload.extend(b"\x00\x3f" * numel)
        offset += nbytes
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(payload))


def _load_sft_artifacts():
    try:
        from kt_kernel.sft import artifacts, backend

        return artifacts, backend, {}
    except ImportError:
        saved = {}
        names = [
            "safetensors",
            "kt_kernel",
            "kt_kernel.sft",
            "kt_kernel.sft.backend",
            "kt_kernel.sft.weight_manifest",
            "kt_kernel.sft.artifacts",
        ]
        for name in names:
            if name in sys.modules:
                saved[name] = sys.modules.pop(name)

        if "safetensors" not in saved:

            class _Slice:
                def __init__(self, meta: dict[str, object]):
                    self._meta = meta

                def get_dtype(self) -> str:
                    return str(self._meta["dtype"])

                def get_shape(self) -> list[int]:
                    return list(self._meta["shape"])  # type: ignore[arg-type]

            class _Reader:
                def __init__(self, path: os.PathLike[str] | str):
                    raw = Path(path).read_bytes()
                    (hlen,) = struct.unpack("<Q", raw[:8])
                    header = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
                    self._tensors = {k: v for k, v in header.items() if k != "__metadata__"}

                def keys(self):
                    return self._tensors.keys()

                def get_slice(self, key: str) -> _Slice:
                    return _Slice(self._tensors[key])

            @contextlib.contextmanager
            def _safe_open(path, framework="pt", device="cpu"):
                del framework, device
                yield _Reader(path)

            st_mod = types.ModuleType("safetensors")
            st_mod.safe_open = _safe_open
            sys.modules["safetensors"] = st_mod
        else:
            sys.modules["safetensors"] = saved["safetensors"]

        kt_pkg = types.ModuleType("kt_kernel")
        kt_pkg.__path__ = [str(KT_KERNEL_PYTHON)]
        sys.modules["kt_kernel"] = kt_pkg

        sft_pkg = types.ModuleType("kt_kernel.sft")
        sft_pkg.__path__ = [str(KT_KERNEL_PYTHON / "sft")]
        sys.modules["kt_kernel.sft"] = sft_pkg

        backend = importlib.import_module("kt_kernel.sft.backend")
        artifacts = importlib.import_module("kt_kernel.sft.artifacts")
        return artifacts, backend, saved


def _restore_modules(saved: dict[str, object]) -> None:
    if not saved:
        return
    for name in (
        "kt_kernel.sft.artifacts",
        "kt_kernel.sft.weight_manifest",
        "kt_kernel.sft.backend",
        "kt_kernel.sft",
        "kt_kernel",
        "safetensors",
    ):
        sys.modules.pop(name, None)
    sys.modules.update(saved)  # type: ignore[arg-type]


def _make_routed_int8_tree(root: Path, *, layout: str, numa_count: int) -> Path:
    root.mkdir(parents=True)
    hidden_size = 4
    intermediate_size = 4
    inter_per_numa = intermediate_size // numa_count
    sizes = {
        ("gate", "quant"): hidden_size * inter_per_numa,
        ("up", "quant"): hidden_size * inter_per_numa,
        ("down", "quant"): hidden_size * inter_per_numa,
        ("gate", "scale"): inter_per_numa * 4,
        ("up", "scale"): inter_per_numa * 4,
        ("down", "scale"): hidden_size * 4,
    }
    files = []
    for numa_idx in range(numa_count):
        numa_dir = root / "_layer_0" / f"_numa_{numa_idx}"
        numa_dir.mkdir(parents=True)
        for projection in ("gate", "up", "down"):
            for kind in ("quant", "scale"):
                size = sizes[(projection, kind)]
                fpath = numa_dir / f"INT8_{projection}_0_{size}Byte_{kind}_.kt"
                payload = bytes([(numa_idx + size) % 251]) * size
                fpath.write_bytes(payload)
                files.append(
                    {
                        "path": fpath.relative_to(root).as_posix(),
                        "size_bytes": size,
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    }
                )
    total_bytes = sum(item["size_bytes"] for item in files)
    manifest = {
        "schema_version": 2,
        "state": "ready",
        "layout": layout,
        "expert_weight_format": "int8",
        "threadpool_count": numa_count,
        "expert_num": 1,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "layers": [
            {
                "index": 0,
                "numa_count": numa_count,
                "state": "ready",
                "files": sorted(files, key=lambda item: item["path"]),
                "bytes": total_bytes,
            }
        ],
        "bytes": total_bytes,
    }
    (root / "kt-weight-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def _make_source_and_cache(base: Path, artifacts_mod) -> tuple[Path, Path]:
    source = base / "source"
    source.mkdir()
    (source / "config.json").write_text(
        json.dumps(
            {
                "model_type": "deepseek_v3",
                "num_hidden_layers": 1,
                "first_k_dense_replace": 0,
                "n_routed_experts": 1,
                "hidden_size": 4,
                "moe_intermediate_size": 4,
                "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
            }
        ),
        encoding="utf-8",
    )
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {}}),
        encoding="utf-8",
    )

    cache = base / "cache"
    cache.mkdir()
    shard = cache / "model-00001-of-00001.safetensors"
    _write_bf16_safetensors(shard, {"model.embed_tokens.weight": (2, 4)})
    (cache / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 16},
                "weight_map": {"model.embed_tokens.weight": shard.name},
            }
        ),
        encoding="utf-8",
    )
    with (
        unittest.mock.patch.object(artifacts_mod, "_fsync_directory", lambda _p: None)
        if os.name == "nt"
        else contextlib.nullcontext()
    ):
        artifacts_mod.write_kt_non_expert_cache_manifest(cache, source)
    return source, cache


class TestSftArtifactInt8NumaTpEnabled(unittest.TestCase):
    def test_tp_disabled_validates_effective_single_numa_layout(self):
        artifacts_mod, backend_mod, saved = _load_sft_artifacts()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                source, cache = _make_source_and_cache(base, artifacts_mod)
                routed_numa1 = _make_routed_int8_tree(
                    base / "routed_numa1",
                    layout=backend_mod.INT8_WEIGHT_LAYOUT,
                    numa_count=1,
                )
                routed_numa2 = _make_routed_int8_tree(
                    base / "routed_numa2",
                    layout=backend_mod.INT8_WEIGHT_LAYOUT,
                    numa_count=2,
                )

                # Control: kt_tp_enabled=False, kt_threadpool_count=1 -> validates 1-NUMA tree
                control_cfg = SimpleNamespace(
                    kt_expert_weight_format="int8",
                    kt_non_expert_weight_path=str(cache),
                    kt_weight_path=str(routed_numa1),
                    kt_tp_enabled=False,
                    kt_threadpool_count=1,
                )
                control_plan = artifacts_mod.resolve_kt_pretrained_artifacts(control_cfg, source)
                self.assertEqual(control_plan.routed_manifest["threadpool_count"], 1)

                # Trigger: kt_tp_enabled=False, kt_threadpool_count=2 -> effective TP is 1
                trigger_cfg = SimpleNamespace(
                    kt_expert_weight_format="int8",
                    kt_non_expert_weight_path=str(cache),
                    kt_weight_path=str(routed_numa1),
                    kt_tp_enabled=False,
                    kt_threadpool_count=2,
                )
                trigger_plan = artifacts_mod.resolve_kt_pretrained_artifacts(trigger_cfg, source)
                self.assertEqual(trigger_plan.routed_manifest["threadpool_count"], 1)

                # String "false" in mapping config must also use effective numa_count=1
                mapping_cfg = {
                    "kt_expert_weight_format": "int8",
                    "kt_non_expert_weight_path": str(cache),
                    "kt_weight_path": str(routed_numa1),
                    "kt_tp_enabled": "false",
                    "kt_threadpool_count": 2,
                }
                mapping_plan = artifacts_mod.resolve_kt_pretrained_artifacts(mapping_cfg, source)
                self.assertEqual(mapping_plan.routed_manifest["threadpool_count"], 1)

                # Mismatched 2-NUMA weights must be rejected when kt_tp_enabled=False
                mismatch_cfg = SimpleNamespace(
                    kt_expert_weight_format="int8",
                    kt_non_expert_weight_path=str(cache),
                    kt_weight_path=str(routed_numa2),
                    kt_tp_enabled=False,
                    kt_threadpool_count=2,
                )
                with self.assertRaises(artifacts_mod.KTArtifactError):
                    artifacts_mod.resolve_kt_pretrained_artifacts(mismatch_cfg, source)

                # When kt_tp_enabled=True, kt_threadpool_count=2 validates 2-NUMA tree
                tp2_cfg = SimpleNamespace(
                    kt_expert_weight_format="int8",
                    kt_non_expert_weight_path=str(cache),
                    kt_weight_path=str(routed_numa2),
                    kt_tp_enabled=True,
                    kt_threadpool_count=2,
                )
                tp2_plan = artifacts_mod.resolve_kt_pretrained_artifacts(tp2_cfg, source)
                self.assertEqual(tp2_plan.routed_manifest["threadpool_count"], 2)
        finally:
            _restore_modules(saved)


if __name__ == "__main__":
    unittest.main()
