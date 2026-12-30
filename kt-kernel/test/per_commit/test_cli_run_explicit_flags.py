import os
import sys
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import typer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")

from kt_kernel.cli.commands import run as run_cmd
from kt_kernel.cli.utils import port_checker, run_configs, run_interactive, sglang_checker

NEW = {"method": "amx", "kt_method": "AMXINT8", "model_path": "/model", "weights_path": "/weights"}
SAVED = {
    **NEW,
    "method": "saved",
    "numa_nodes": 1,
    "cpu_threads": 8,
    "gpu_experts": 1,
    "tp_size": 1,
    "mem_fraction_static": 0.9,
    "host": "127.0.0.1",
    "port": 30000,
}
FLAGS = "m --port 8123 --gpu-experts 4 --kt-method AMXINT4 --tp 2 --max-total-tokens 1000".split()
GPUS = [{"id": i, "name": "gpu", "free_vram_gb": 24, "total_vram_gb": 24} for i in range(2)]


class TestRunExplicitFlags(unittest.TestCase):
    def run_wizard(self, method_config, flags=FLAGS, ports_available=(True,)):
        """Run the wizard, answering every prompt with its default."""

        def answer(text, default=None, **kwargs):
            self.prompts.append(text)
            return default

        self.prompts = []
        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ))
            for target, name, kwargs in (
                (sglang_checker, "check_sglang_installation", {"return_value": {"installed": True}}),
                (sglang_checker, "check_sglang_kt_kernel_support", {"return_value": {"supported": True}}),
                (run_cmd.sys, "stdin", {"new": SimpleNamespace(isatty=lambda: True)}),
                (run_interactive, "select_model", {"return_value": SimpleNamespace(id="m", name="m", path="/model")}),
                (run_interactive, "select_inference_method", {"return_value": dict(method_config)}),
                (run_interactive, "get_gpu_info", {"return_value": GPUS}),
                (run_interactive, "prompt_int_with_retry", {"side_effect": answer}),
                (run_interactive, "prompt_float_with_retry", {"side_effect": answer}),
                (run_interactive, "prompt_int_list_with_retry", {"return_value": [0, 1]}),
                (run_interactive.Prompt, "ask", {"side_effect": answer}),
                (run_interactive.Confirm, "ask", {"return_value": True}),
            ):
                stack.enter_context(patch.object(target, name, **kwargs))
            self.save = stack.enter_context(patch.object(run_configs.RunConfigManager, "save_config"))
            self.port_check = stack.enter_context(
                patch.object(port_checker, "is_port_available", side_effect=ports_available)
            )
            stack.enter_context(patch.object(port_checker, "find_available_port", return_value=(True, 8124)))
            build = stack.enter_context(patch.object(run_cmd, "_build_sglang_command", side_effect=SystemExit))
            with self.assertRaises((SystemExit, typer.Exit)):
                run_cmd.run.main(flags)
        return build.call_args.kwargs if build.called else None

    def assert_flags_used(self, used):
        self.assertEqual(used["port"], 8123)
        self.assertEqual(used["gpu_experts"], 4)
        self.assertEqual(used["kt_method"], "AMXINT4")
        self.assertEqual(used["tensor_parallel_size"], 2)
        self.assertEqual(used["max_total_tokens"], 1000)

    def test_flags_override_saved_config(self):
        used = self.run_wizard(SAVED)
        self.assert_flags_used(used)
        self.assertEqual(used["cpu_threads"], 8)
        self.port_check.assert_called_once_with("127.0.0.1", 8123)

    def test_flags_are_not_prompted_for_in_new_config(self):
        self.assert_flags_used(self.run_wizard(NEW))
        self.port_check.assert_called_once_with("0.0.0.0", 8123)
        self.assertFalse([p for p in self.prompts if p.startswith(("Server Port", "GPU Experts"))])
        saved = self.save.call_args.args[1]
        self.assertEqual((saved["port"], saved["gpu_experts"], saved["kv_cache"]), (8123, 4, 1000))

    def test_busy_port_flag_is_replaced(self):
        for method_config in (NEW, SAVED):
            with self.subTest(method_config["method"]):
                used = self.run_wizard(method_config, ports_available=(False, True))
                self.assertEqual(used["port"], self.port_check.call_args.args[1])
                self.assertNotEqual(used["port"], 8123)

    def test_more_tp_than_gpus_does_not_start(self):
        self.assertIsNone(self.run_wizard(NEW, ["m", "--tp", "4"]))


if __name__ == "__main__":
    unittest.main()
