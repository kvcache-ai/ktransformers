import os
import sys
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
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

from typer.testing import CliRunner

from kt_kernel.cli.commands import model as model_cmd
from kt_kernel.cli.utils import analyze_moe_model, user_model_registry
from kt_kernel.cli.utils.user_model_registry import UserModel, UserModelRegistry


class TestModelListMoEAnalysisFailure(unittest.TestCase):
    def test_transient_analysis_failure_is_not_cached_as_non_moe(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry_file = root / "user_models.yaml"
            model_dir = root / "flakey-model"
            model_dir.mkdir()
            UserModelRegistry(registry_file).add_model(
                UserModel(name="flakey-model", path=str(model_dir), format="safetensors", is_moe=None)
            )
            success = {"is_moe": True, "num_experts": 8, "num_experts_per_tok": 2}
            with (
                patch.dict(os.environ, {"KT_LANG": "en", "COLUMNS": "400"}),
                patch.object(user_model_registry, "USER_MODELS_FILE", registry_file),
                patch.object(model_cmd, "is_amx_weights", return_value=(False, 0)),
                patch.object(
                    analyze_moe_model,
                    "analyze_moe_model",
                    side_effect=[RuntimeError("temporary read failure"), success],
                ) as analyze,
            ):
                runner = CliRunner()
                first = runner.invoke(model_cmd.app, ["list", "--all"])
                self.assertEqual(first.exit_code, 0, first.output)
                stored = UserModelRegistry(registry_file).get_model("flakey-model")
                self.assertIsNone(stored.is_moe)

                second = runner.invoke(model_cmd.app, ["list", "--all"])
                self.assertEqual(second.exit_code, 0, second.output)
                stored = UserModelRegistry(registry_file).get_model("flakey-model")
                self.assertTrue(stored.is_moe)
                self.assertEqual(stored.moe_num_experts, 8)
                self.assertEqual(analyze.call_count, 2)


if __name__ == "__main__":
    unittest.main()
