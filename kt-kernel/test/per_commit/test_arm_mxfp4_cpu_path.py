"""Contract tests for the MXFP4 CPU-only path on Arm.

``NativeMoEWrapper`` historically only advertised the two x86 MXFP4 kernels
(``AMXFP4_KGroup_MOE`` / ``AVX2MXFP4_MOE``), so ``KTMoEWrapper(method="MXFP4")``
raised ``MXFP4 backend not available`` on aarch64 even though ``ext_bindings``
binds ``LLAMA_MOE_TP`` with a complete MXFP4 NEON kernel. These tests pin the
Arm wiring without needing a compiled ``kt_kernel_ext``: they inspect the source
the same way ``test_swiglu_limit_method_guards`` does.

They fail on the pre-fix tree because none of ``_IS_ARM``, ``pack_block`` or the
``block_mxfp4`` packing helpers exist there.
"""

from __future__ import annotations

import ast
import os
import sys
import unittest
from pathlib import Path

# Register this test for CPU CI, matching the other per_commit suites.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="default")

KT_KERNEL_ROOT = Path(__file__).resolve().parents[2]
AMX_PATH = KT_KERNEL_ROOT / "python/utils/amx.py"
LOADER_PATH = KT_KERNEL_ROOT / "python/utils/loader.py"
EXPERTS_BASE_PATH = KT_KERNEL_ROOT / "python/experts_base.py"


def _parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"))


def _source(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _class(path: Path, name: str) -> ast.ClassDef:
    return next(
        node
        for node in _parse(path).body
        if isinstance(node, ast.ClassDef) and node.name == name
    )


def _function(node, name: str):
    return next(
        child
        for child in ast.walk(node)
        if isinstance(child, ast.FunctionDef) and child.name == name
    )


class ArmPlatformFlagTest(unittest.TestCase):
    def test_arm_flag_exists(self):
        text = _source(AMX_PATH)
        self.assertIn("_IS_ARM", text, "amx.py must expose an Arm platform flag")
        self.assertIn("aarch64", text, "_IS_ARM must recognise aarch64")
        self.assertIn("arm64", text, "_IS_ARM must recognise arm64")

    def test_mxfp4_isa_guard_admits_arm(self):
        tree = _parse(AMX_PATH)
        guards = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.If)
            and "MXFP4" in ast.unparse(node.test)
            and "MXFP4 backend not available" in ast.unparse(node)
        ]
        self.assertTrue(guards, "the MXFP4 availability guard should still exist")
        guard = guards[0]
        body = ast.unparse(guard.test) + ast.unparse(guard)
        self.assertIn(
            "_IS_ARM",
            ast.unparse(guard.test),
            "the MXFP4 ISA guard must not reject Arm, where LLAMA_MOE provides the kernel",
        )


class PackedBlockLoaderTest(unittest.TestCase):
    def test_loader_accepts_pack_block(self):
        cls = _class(LOADER_PATH, "MXFP4SafeTensorLoader")
        init = _function(cls, "__init__")
        args = [a.arg for a in init.args.args] + [a.arg for a in init.args.kwonlyargs]
        self.assertIn(
            "pack_block",
            args,
            "MXFP4SafeTensorLoader must let the caller request block interleaving",
        )
        self.assertIn(
            "pack_block",
            ast.unparse(init),
            "pack_block must be stored on the instance",
        )

    def test_pack_helpers_exist(self):
        text = _source(LOADER_PATH)
        self.assertIn(
            "_pack_block_mxfp4",
            text,
            "a helper must interleave weight nibbles with the ue8m0 scale byte",
        )
        self.assertIn(
            "_bf16_to_ue8m0",
            text,
            "packing needs the inverse of _ue8m0_to_bf16 to recover the scale byte",
        )

    def test_packed_experts_share_one_allocation(self):
        cls = _class(LOADER_PATH, "MXFP4SafeTensorLoader")
        pack = _function(cls, "_pack_experts")
        body = ast.unparse(pack)
        self.assertIn(
            "reshape(-1)",
            body,
            "packed experts must come from one contiguous buffer: LLAMA_MOE walks "
            "experts as base + expert_id * stride and ignores per-expert pointers",
        )

    def test_amx_requests_packing_only_on_arm(self):
        tree = _parse(AMX_PATH)
        creators = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_create_loader"
        ]
        self.assertTrue(creators, "_create_loader should exist")
        body = ast.unparse(creators[0])
        self.assertIn(
            "pack_block=_IS_ARM",
            body,
            "x86 must keep the split weight/scale layout; only Arm uses block_mxfp4",
        )


class ArmMoeConfigTest(unittest.TestCase):
    def test_ggml_type_constants(self):
        text = _source(AMX_PATH)
        self.assertIn("GGML_TYPE_MXFP4 = 39", text)
        self.assertIn("GGML_TYPE_BF16 = 30", text)

    def test_arm_branch_sets_types_explicitly(self):
        cls = _class(AMX_PATH, "NativeMoEWrapper")
        load = _function(cls, "load_weights")
        body = ast.unparse(load)
        for field, value in (
            ("gate_type", "GGML_TYPE_MXFP4"),
            ("up_type", "GGML_TYPE_MXFP4"),
            ("down_type", "GGML_TYPE_MXFP4"),
            ("hidden_type", "GGML_TYPE_BF16"),
        ):
            self.assertIn(
                f"{field} = {value}",
                body,
                f"{field} defaults to uninitialised memory in MOEConfig, so the "
                f"Arm branch must assign {value} explicitly",
            )

    def test_arm_branch_uses_base_pointer(self):
        cls = _class(AMX_PATH, "NativeMoEWrapper")
        load = _function(cls, "load_weights")
        body = ast.unparse(load)
        self.assertIn(
            "gate_proj = gate_ptrs[0][0]",
            body,
            "LLAMA_MOE reads config.gate_proj and ignores the per-expert gate_projs",
        )

    def test_arm_branch_builds_plain_moe(self):
        cls = _class(AMX_PATH, "NativeMoEWrapper")
        load = _function(cls, "load_weights")
        body = ast.unparse(load)
        self.assertIn(
            "self.moe = MOE(moe_config)",
            body,
            "Arm needs the LLAMA_MOE class directly, not _select_mxfp4_backend()",
        )


class CpuSubmitTest(unittest.TestCase):
    def test_cpu_device_bypasses_stream_callback(self):
        tree = _parse(EXPERTS_BASE_PATH)
        fn = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
            and node.name == "_should_bypass_stream_callback"
        )
        body = ast.unparse(fn)
        self.assertIn(
            "device.type ==",
            body,
            "a CPU tensor has no stream to enqueue the host callback on, so "
            "submit_with_cuda_stream would queue the task and never fire it",
        )


class Mxfp4PackingLayoutTest(unittest.TestCase):
    def test_load_experts_repacks_consecutive_checkpoint_to_ggml_order(self):
        import importlib.util
        import tempfile

        import numpy as np
        import torch
        from safetensors.torch import save_file

        spec = importlib.util.spec_from_file_location("kt_mxfp4_loader", LOADER_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        loader_cls = module.MXFP4SafeTensorLoader

        rows, cols, experts = 3, 64, 2
        blocks = cols // 32
        rng = np.random.default_rng(20261225)
        source = rng.integers(0, 16, (experts, rows, cols), dtype=np.uint8)
        scales = rng.integers(1, 255, (experts, rows, blocks), dtype=np.uint8)
        consecutive = (source[:, :, ::2] & 0x0F) | ((source[:, :, 1::2] & 0x0F) << 4)

        tensors = {}
        for expert in range(experts):
            for proj in ("w1", "w3", "w2"):
                prefix = f"layers.0.ffn.ffn.experts.{expert}.{proj}"
                tensors[f"{prefix}.weight"] = torch.from_numpy(consecutive[expert].copy())
                tensors[f"{prefix}.scale"] = torch.from_numpy(scales[expert].copy())

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "experts.safetensors"
            save_file(tensors, str(path))
            loader = loader_cls(str(path), pack_block=True)
            packed = loader.load_experts("layers.0.ffn", device="cpu")

            for proj in ("gate", "up", "down"):
                self.assertIsNone(packed[f"{proj}_scale"])
                tensors_out = packed[proj]
                self.assertEqual(len(tensors_out), experts)
                ptrs = {t.untyped_storage().data_ptr() for t in tensors_out}
                self.assertEqual(len(ptrs), 1)
                stride = rows * blocks * 17
                self.assertEqual([t.storage_offset() for t in tensors_out], [i * stride for i in range(experts)])
                for expert, tensor in enumerate(tensors_out):
                    self.assertEqual(tensor.dtype, torch.uint8)
                    self.assertTrue(tensor.is_contiguous())
                    raw = tensor.numpy().reshape(rows, blocks, 17)
                    np.testing.assert_array_equal(raw[..., 0], scales[expert])
                    low = raw[..., 1:17] & 0x0F
                    high = raw[..., 1:17] >> 4
                    observed = np.concatenate((low, high), axis=-1).reshape(rows, cols)
                    np.testing.assert_array_equal(observed, source[expert])

        # The standalone helper must use the same source-order mapping.
        raw = loader._pack_block_mxfp4(consecutive[0], scales[0], rows, cols).reshape(rows, blocks, 17)
        np.testing.assert_array_equal(raw[..., 0], scales[0])
        low = raw[..., 1:17] & 0x0F
        high = raw[..., 1:17] >> 4
        observed = np.concatenate((low, high), axis=-1).reshape(rows, cols)
        np.testing.assert_array_equal(observed, source[0])


if __name__ == "__main__":
    unittest.main()