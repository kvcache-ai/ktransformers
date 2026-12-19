import os
import sys
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import typer
from typer.testing import CliRunner

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")

try:
    import kt_kernel  # noqa: F401
except Exception:
    _pkg = types.ModuleType("kt_kernel")
    _pkg.__path__ = [str(Path(__file__).resolve().parents[2] / "python")]
    sys.modules["kt_kernel"] = _pkg

from kt_kernel.cli.commands import quant as quant_cmd
from kt_kernel.cli.config.settings import Settings
from kt_kernel.cli.utils import analyze_moe_model as analyze_moe_mod
from kt_kernel.cli.utils import user_model_registry


class TestCliQuantMoeCheck(unittest.TestCase):
    def test_non_moe_model_exits_instead_of_continuing_with_yes(self):
        app = typer.Typer()
        app.command()(quant_cmd.quant)

        with TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "dense-model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            settings = Settings(Path(tmp) / "config.yaml")
            registry_file = Path(tmp) / "user_models.yaml"

            with (
                patch.dict(os.environ, {"KT_LANG": "en", "COLUMNS": "400"}),
                patch.object(quant_cmd, "get_settings", return_value=settings),
                patch.object(user_model_registry, "USER_MODELS_FILE", registry_file),
                patch("kt_kernel.cli.commands.model.is_amx_weights", return_value=(False, 0)),
                patch.object(analyze_moe_mod, "analyze_moe_model", return_value={"is_moe": False}),
                patch.object(quant_cmd, "detect_cpu_info") as mock_detect_cpu,
            ):
                result = CliRunner().invoke(
                    app,
                    [str(model_dir), "--method", "int4", "--cpu-threads", "4", "--numa-nodes", "1", "--yes"],
                )

            self.assertEqual(result.exit_code, 1, result.output)
            self.assertIn("Only MoE models can be quantized to AMX format", result.output)
            self.assertNotIn("Could not detect MoE information", result.output)
            mock_detect_cpu.assert_not_called()

    def test_moe_analysis_exception_warns_and_exits_when_declined(self):
        app = typer.Typer()
        app.command()(quant_cmd.quant)

        with TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "broken-model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            settings = Settings(Path(tmp) / "config.yaml")
            registry_file = Path(tmp) / "user_models.yaml"

            with (
                patch.dict(os.environ, {"KT_LANG": "en", "COLUMNS": "400"}),
                patch.object(quant_cmd, "get_settings", return_value=settings),
                patch.object(user_model_registry, "USER_MODELS_FILE", registry_file),
                patch("kt_kernel.cli.commands.model.is_amx_weights", return_value=(False, 0)),
                patch.object(analyze_moe_mod, "analyze_moe_model", side_effect=RuntimeError("boom")),
                patch.object(quant_cmd, "confirm", return_value=False),
                patch.object(quant_cmd, "detect_cpu_info") as mock_detect_cpu,
            ):
                result = CliRunner().invoke(
                    app,
                    [str(model_dir), "--method", "int4", "--cpu-threads", "4", "--numa-nodes", "1"],
                )

            self.assertEqual(result.exit_code, 1, result.output)
            self.assertIn("Could not detect MoE information: boom", result.output)
            mock_detect_cpu.assert_not_called()


if __name__ == "__main__":
    unittest.main()
