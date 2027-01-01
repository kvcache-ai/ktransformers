import os
import sys
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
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
from kt_kernel.cli.utils import sglang_checker


class _FakeSettings:
    def __init__(self, values=None):
        self._values = dict(values or {})

    def get(self, key, default=None):
        return self._values.get(key, default)

    def get_env_vars(self):
        return {}


def _build_cmd(*, gpu_experts: int, cpu_threads: int, gpu_experts_configured: bool = True, weights_path=None):
    return run_cmd._build_sglang_command(
        model_path=Path("/tmp/model"),
        weights_path=weights_path,
        host="0.0.0.0",
        port=30000,
        gpu_experts=gpu_experts,
        cpu_threads=cpu_threads,
        numa_nodes=1,
        tensor_parallel_size=1,
        kt_method="AMXINT4",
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
        gpu_experts_configured=gpu_experts_configured,
    )


class TestCliRunGpuExpertsFlag(unittest.TestCase):
    def test_explicit_gpu_experts_one_with_zero_cpu_threads_emits_kt_flags(self):
        control_cmd = _build_cmd(gpu_experts=2, cpu_threads=0)
        trigger_cmd = _build_cmd(gpu_experts=1, cpu_threads=0)

        for expected_experts, cmd in ((2, control_cmd), (1, trigger_cmd)):
            self.assertIn("--kt-num-gpu-experts", cmd)
            idx = cmd.index("--kt-num-gpu-experts")
            self.assertEqual(cmd[idx + 1], str(expected_experts))
            self.assertIn("--kt-cpuinfer", cmd)
            self.assertEqual(cmd[cmd.index("--kt-cpuinfer") + 1], "0")
            self.assertIn("--kt-weight-path", cmd)

    def test_unconfigured_gpu_experts_default_with_zero_cpu_threads_omits_kt_flags(self):
        unconfigured_cmd = _build_cmd(gpu_experts=1, cpu_threads=0, gpu_experts_configured=False)
        zero_experts_cmd = _build_cmd(gpu_experts=0, cpu_threads=0, gpu_experts_configured=True)

        self.assertNotIn("--kt-num-gpu-experts", unconfigured_cmd)
        self.assertNotIn("--kt-weight-path", unconfigured_cmd)
        self.assertNotIn("--kt-num-gpu-experts", zero_experts_cmd)
        self.assertNotIn("--kt-weight-path", zero_experts_cmd)

    def test_cli_dry_run_forwards_explicit_gpu_experts_one(self):
        with TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "model"
            model_dir.mkdir()
            captured = {}

            def capture_cmd(**kwargs):
                captured.update(kwargs)
                return run_cmd._build_sglang_command.__wrapped__(**kwargs)

            orig_build = run_cmd._build_sglang_command

            def spy_build(**kwargs):
                cmd = orig_build(**kwargs)
                captured["cmd"] = cmd
                return cmd

            fake_cpu = SimpleNamespace(name="Test CPU", cores=8, threads=16, numa_nodes=1)
            fake_gpus = [SimpleNamespace(id=0, name="gpu0", vram_gb=24)]
            fake_registry = SimpleNamespace(get_model=lambda _: None, find_by_path=lambda _: None)

            with (
                patch.object(sglang_checker, "check_sglang_installation", return_value={"installed": True}),
                patch.object(sglang_checker, "check_sglang_kt_kernel_support", return_value={"supported": True}),
                patch.object(run_cmd, "get_settings", return_value=_FakeSettings()),
                patch.object(run_cmd, "UserModelRegistry", return_value=fake_registry),
                patch.object(run_cmd, "detect_gpus", return_value=fake_gpus),
                patch.object(run_cmd, "detect_cpu_info", return_value=fake_cpu),
                patch.object(run_cmd, "detect_ram_gb", return_value=64.0),
                patch.object(run_cmd.sys, "stdin", new=SimpleNamespace(isatty=lambda: False)),
                patch.object(run_cmd, "_build_sglang_command", side_effect=spy_build),
            ):
                run_cmd.run.main(
                    [str(model_dir), "--gpu-experts", "1", "--cpu-threads", "0", "--dry-run"],
                    standalone_mode=False,
                )

            self.assertIn("--kt-num-gpu-experts", captured["cmd"])
            self.assertEqual(captured["cmd"][captured["cmd"].index("--kt-num-gpu-experts") + 1], "1")
            self.assertEqual(captured["cmd"][captured["cmd"].index("--kt-cpuinfer") + 1], "0")


if __name__ == "__main__":
    unittest.main()
