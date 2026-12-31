import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")

try:
    import kt_kernel  # noqa: F401
except Exception:
    _pkg = types.ModuleType("kt_kernel")
    _pkg.__path__ = [str(Path(__file__).resolve().parents[2] / "python")]
    sys.modules["kt_kernel"] = _pkg

from kt_kernel.cli.commands import run as run_cmd

SUPPORTED_METHODS = [
    "FP8",
    "BF16",
    "FP8_PERCHANNEL",
    "MXFP4",
    "NVFP4",
    "MXFP8",
]
UNSUPPORTED_METHODS = [
    "AMXINT4",
    "AMXINT8",
    "LLAMAFILE",
    "MOE_INT4",
    "MOE_INT8",
    "GPTQ_INT4",
    "SYCL_GPTQ_INT4",
    "RAWINT4",
]


class _SettingsStub:
    def __init__(self, values=None):
        self._values = values or {}

    def get(self, key, default=None):
        return self._values.get(key, default)


class TestGpuPrefillThresholdCapability(unittest.TestCase):
    def _build(self, method, threshold, **overrides):
        kwargs = {
            "model_path": Path("/models/demo"),
            "weights_path": None,
            "host": "127.0.0.1",
            "port": 30000,
            "gpu_experts": 1,
            "cpu_threads": 4,
            "numa_nodes": 1,
            "tensor_parallel_size": 1,
            "kt_method": method,
            "kt_gpu_prefill_threshold": threshold,
            "attention_backend": "flashinfer",
            "max_total_tokens": 40000,
            "max_running_requests": 32,
            "chunked_prefill_size": 4096,
            "mem_fraction_static": 0.98,
            "watchdog_timeout": 3000,
            "served_model_name": "",
            "disable_shared_experts_fusion": True,
            "kt_numa_nodes": None,
            "tool_call_parser": None,
            "reasoning_parser": None,
            "settings": _SettingsStub(),
        }
        kwargs.update(overrides)
        return run_cmd._build_sglang_command(**kwargs)

    @staticmethod
    def _threshold_value(cmd):
        flag = "--kt-gpu-prefill-token-threshold"
        if flag not in cmd:
            return None
        return cmd[cmd.index(flag) + 1]

    def test_capability_truth_table(self):
        from kt_kernel.cli.utils.method_capabilities import (
            WEIGHT_SCALE_BUFFER_WRITE_METHODS,
            supports_weight_scale_buffer_write,
        )

        for method in SUPPORTED_METHODS:
            self.assertTrue(supports_weight_scale_buffer_write(method), method)
        for method in UNSUPPORTED_METHODS:
            self.assertFalse(supports_weight_scale_buffer_write(method), method)

        self.assertEqual(WEIGHT_SCALE_BUFFER_WRITE_METHODS, frozenset(SUPPORTED_METHODS))
        self.assertTrue(WEIGHT_SCALE_BUFFER_WRITE_METHODS.isdisjoint(UNSUPPORTED_METHODS))

    def test_build_command_disables_threshold_for_methods_without_weight_buffer_write(self):
        for method in UNSUPPORTED_METHODS:
            with self.subTest(method=method):
                with patch.object(run_cmd, "print_warning") as warn:
                    cmd = self._build(method, 4096)

                self.assertEqual(self._threshold_value(cmd), "0")
                self.assertTrue(
                    any(method in str(call.args[0]) for call in warn.call_args_list),
                    f"expected warning naming {method}, got {warn.call_args_list}",
                )

    def test_build_command_keeps_threshold_for_supported_methods(self):
        for method in SUPPORTED_METHODS:
            with self.subTest(method=method):
                with patch.object(run_cmd, "print_warning") as warn:
                    cmd = self._build(method, 4096)

                self.assertEqual(self._threshold_value(cmd), "4096")
                warn.assert_not_called()

    def test_build_command_leaves_zero_threshold_unchanged(self):
        for method in SUPPORTED_METHODS + UNSUPPORTED_METHODS:
            with self.subTest(method=method):
                with patch.object(run_cmd, "print_warning") as warn:
                    cmd = self._build(method, 0)

                self.assertEqual(self._threshold_value(cmd), "0")
                warn.assert_not_called()


if __name__ == "__main__":
    unittest.main()
