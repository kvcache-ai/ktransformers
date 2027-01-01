"""Regression tests for interactive AMX method resolution from UserModel and config.json."""

import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="default")


def _load_run_interactive():
    try:
        import torch  # noqa: F401
    except ModuleNotFoundError:
        torch_stub = types.ModuleType("torch")
        torch_stub.cuda = SimpleNamespace(is_available=lambda: False, device_count=lambda: 0)
        sys.modules["torch"] = torch_stub

    try:
        import rich  # noqa: F401
    except ModuleNotFoundError:
        rich_pkg = types.ModuleType("rich")
        rich_pkg.box = SimpleNamespace(ROUNDED=None, SIMPLE=None)
        console_mod = types.ModuleType("rich.console")

        class _Console:
            def print(self, *args, **kwargs):
                pass

        console_mod.Console = _Console
        table_mod = types.ModuleType("rich.table")
        table_mod.Table = object
        panel_mod = types.ModuleType("rich.panel")
        panel_mod.Panel = object
        prompt_mod = types.ModuleType("rich.prompt")
        prompt_mod.Prompt = object
        prompt_mod.Confirm = object
        sys.modules["rich"] = rich_pkg
        sys.modules["rich.console"] = console_mod
        sys.modules["rich.table"] = table_mod
        sys.modules["rich.panel"] = panel_mod
        sys.modules["rich.prompt"] = prompt_mod

    if "kt_kernel" not in sys.modules:
        kt_pkg = types.ModuleType("kt_kernel")
        cli_pkg = types.ModuleType("kt_kernel.cli")
        i18n_mod = types.ModuleType("kt_kernel.cli.i18n")
        i18n_mod.t = lambda key, **kwargs: key
        utils_pkg = types.ModuleType("kt_kernel.cli.utils")
        validators_mod = types.ModuleType("kt_kernel.cli.utils.input_validators")
        validators_mod.prompt_int_with_retry = lambda *args, **kwargs: 1
        validators_mod.prompt_float_with_retry = lambda *args, **kwargs: 1.0
        validators_mod.prompt_choice_with_retry = lambda *args, **kwargs: "1"
        validators_mod.prompt_int_list_with_retry = lambda *args, **kwargs: [0]
        commands_pkg = types.ModuleType("kt_kernel.cli.commands")

        sys.modules["kt_kernel"] = kt_pkg
        sys.modules["kt_kernel.cli"] = cli_pkg
        sys.modules["kt_kernel.cli.i18n"] = i18n_mod
        sys.modules["kt_kernel.cli.utils"] = utils_pkg
        sys.modules["kt_kernel.cli.utils.input_validators"] = validators_mod
        sys.modules["kt_kernel.cli.commands"] = commands_pkg

    mod_path = Path(__file__).resolve().parents[2] / "python" / "cli" / "utils" / "run_interactive.py"
    spec = importlib.util.spec_from_file_location("test_target_run_interactive", mod_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


run_interactive = _load_run_interactive()


class TestCliInteractiveAmxMethod(unittest.TestCase):
    def _run_selection(self, amx_model, detected_numa=2):
        base_model = SimpleNamespace(name="base-model", path="/models/base")

        class _FakeRegistry:
            def list_models(self):
                return [amx_model]

        reg_mod = types.ModuleType("kt_kernel.cli.utils.user_model_registry")
        reg_mod.UserModelRegistry = _FakeRegistry
        model_cmd_mod = types.ModuleType("kt_kernel.cli.commands.model")
        model_cmd_mod.is_amx_weights = lambda _path: (True, detected_numa)

        with (
            patch.dict(
                sys.modules,
                {
                    "kt_kernel.cli.utils.user_model_registry": reg_mod,
                    "kt_kernel.cli.commands.model": model_cmd_mod,
                },
            ),
            patch.object(run_interactive, "prompt_int_with_retry", return_value=1),
            patch.object(run_interactive.console, "print"),
        ):
            return run_interactive._configure_amx_inference(base_model)

    def test_explicit_usermodel_amx_method_takes_precedence(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "config.json").write_text(
                json.dumps({"amx_quantization": {"converted": True, "method": "int4"}}),
                encoding="utf-8",
            )
            amx_model = SimpleNamespace(
                name="amx-explicit",
                path=tmpdir,
                format="safetensors",
                amx_source_model="base-model",
                amx_quant_method="int8",
                amx_numa_nodes=2,
            )
            cfg = self._run_selection(amx_model)
            self.assertIsNotNone(cfg)
            self.assertEqual(cfg["kt_method"], "AMXINT8")

    def test_config_json_method_used_when_usermodel_method_is_none(self):
        for payload in (
            {"amx_quantization": {"converted": True, "method": "int8", "numa_count": 2}},
            {"amx_quantization": {"method": "int8"}},
        ):
            with self.subTest(payload=payload), tempfile.TemporaryDirectory() as tmpdir:
                (Path(tmpdir) / "config.json").write_text(json.dumps(payload), encoding="utf-8")
                amx_model = SimpleNamespace(
                    name="amx-config-only",
                    path=tmpdir,
                    format="safetensors",
                    amx_source_model="base-model",
                    amx_quant_method=None,
                    amx_numa_nodes=None,
                )
                cfg = self._run_selection(amx_model, detected_numa=None)
                self.assertIsNotNone(cfg)
                self.assertEqual(cfg["kt_method"], "AMXINT8")
                if "numa_count" in payload["amx_quantization"]:
                    self.assertEqual(cfg["amx_numa_nodes"], 2)

    def test_unconverted_or_missing_config_falls_back_to_amxint4(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "config.json").write_text(
                json.dumps({"amx_quantization": {"converted": False, "method": "int8"}}),
                encoding="utf-8",
            )
            amx_model = SimpleNamespace(
                name="amx-unconverted",
                path=tmpdir,
                format="safetensors",
                amx_source_model="base-model",
                amx_quant_method=None,
                amx_numa_nodes=None,
            )
            cfg = self._run_selection(amx_model)
            self.assertIsNotNone(cfg)
            self.assertEqual(cfg["kt_method"], "AMXINT4")


if __name__ == "__main__":
    unittest.main()
