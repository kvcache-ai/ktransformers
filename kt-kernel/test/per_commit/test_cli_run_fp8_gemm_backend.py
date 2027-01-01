import os
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")

try:
    import torch  # noqa: F401
except Exception:
    sys.modules["torch"] = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))

try:
    import kt_kernel  # noqa: F401
except Exception:
    _pkg = types.ModuleType("kt_kernel")
    _pkg.__path__ = [str(Path(__file__).resolve().parents[2] / "python")]
    sys.modules["kt_kernel"] = _pkg

from kt_kernel.cli.commands import run as run_cmd
from kt_kernel.cli.utils import run_interactive


class _FakeSettings:
    def get(self, key, default=None):
        return default


def _build_cmd(kt_method: str) -> list[str]:
    return run_cmd._build_sglang_command(
        model_path=Path("/tmp/model"),
        weights_path=Path("/tmp/weights"),
        host="0.0.0.0",
        port=30000,
        gpu_experts=1,
        cpu_threads=8,
        numa_nodes=1,
        tensor_parallel_size=1,
        kt_method=kt_method,
        kt_gpu_prefill_threshold=4096,
        attention_backend="flashinfer",
        max_total_tokens=40000,
        max_running_requests=32,
        chunked_prefill_size=4096,
        mem_fraction_static=0.98,
        watchdog_timeout=3000,
        served_model_name="",
        disable_shared_experts_fusion=True,
        kt_numa_nodes=None,
        tool_call_parser=None,
        reasoning_parser=None,
        settings=_FakeSettings(),
    )


class TestCliRunFp8GemmBackend(unittest.TestCase):
    def test_blockwise_fp8_injects_triton_fp8_gemm_backend(self):
        for method in ("FP8", "fp8"):
            with self.subTest(method=method):
                cmd = _build_cmd(method)
                self.assertIn("--fp8-gemm-backend", cmd)
                self.assertEqual(cmd[cmd.index("--fp8-gemm-backend") + 1], "triton")

                preview = "\n".join(
                    run_interactive._build_command_preview(
                        None,
                        {"model_path": "/m", "weights_path": "/w", "kt_method": method},
                    )
                )
                self.assertIn("--fp8-gemm-backend triton", preview)

    def test_non_blockwise_fp8_methods_do_not_inject_triton_fp8_gemm_backend(self):
        for method in ("MXFP8", "FP8_PERCHANNEL", "BF16", "AMXINT4"):
            with self.subTest(method=method):
                cmd = _build_cmd(method)
                self.assertNotIn("--fp8-gemm-backend", cmd)

                preview = "\n".join(
                    run_interactive._build_command_preview(
                        None,
                        {"model_path": "/m", "weights_path": "/w", "kt_method": method},
                    )
                )
                self.assertNotIn("--fp8-gemm-backend", preview)


if __name__ == "__main__":
    unittest.main()
