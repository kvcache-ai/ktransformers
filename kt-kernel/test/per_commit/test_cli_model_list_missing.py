import os
import sys
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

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

from kt_kernel.cli.commands import model as model_cmd
from kt_kernel.cli.utils import user_model_registry
from kt_kernel.cli.utils.user_model_registry import UserModel, UserModelRegistry


class TestModelListMissingPaths(unittest.TestCase):
    def test_list_keeps_registered_model_with_missing_path(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry_file = root / "user_models.yaml"
            missing_path = str(root / "unmounted-drive" / "Qwen3-30B")
            UserModelRegistry(registry_file).add_model(
                UserModel(name="missing-model", path=missing_path, format="safetensors")
            )

            with (
                patch.dict(os.environ, {"KT_LANG": "en", "COLUMNS": "400"}),
                patch.object(user_model_registry, "USER_MODELS_FILE", registry_file),
            ):
                result = CliRunner().invoke(model_cmd.app, ["list"])

            self.assertEqual(result.exit_code, 0, result.output)
            self.assertIn("missing-model", result.output)
            self.assertIn(missing_path, result.output)
            kept = UserModelRegistry(registry_file).list_models()
            self.assertEqual([model.name for model in kept], ["missing-model"])
            self.assertIsNone(kept[0].is_moe)

    def test_list_keeps_valid_and_missing_models_together(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry_file = root / "user_models.yaml"
            valid_path = root / "valid-gguf"
            valid_path.mkdir()
            (valid_path / "weights.gguf").write_bytes(b"gguf")
            missing_path = str(root / "unmounted-drive" / "missing-gguf")
            registry = UserModelRegistry(registry_file)
            registry.add_model(UserModel(name="valid-model", path=str(valid_path), format="gguf"))
            registry.add_model(UserModel(name="missing-model", path=missing_path, format="gguf"))

            with (
                patch.dict(os.environ, {"KT_LANG": "en", "COLUMNS": "400"}),
                patch.object(user_model_registry, "USER_MODELS_FILE", registry_file),
            ):
                result = CliRunner().invoke(model_cmd.app, ["list"])

            self.assertEqual(result.exit_code, 0, result.output)
            self.assertIn("valid-model", result.output)
            self.assertIn("missing-model", result.output)
            self.assertIn("Found 1 model(s) with non-existent paths", result.output)
            kept_names = sorted(model.name for model in UserModelRegistry(registry_file).list_models())
            self.assertEqual(kept_names, ["missing-model", "valid-model"])

    def test_list_verbose_keeps_missing_model(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry_file = root / "user_models.yaml"
            missing_path = str(root / "unmounted-drive" / "missing-gguf")
            UserModelRegistry(registry_file).add_model(
                UserModel(name="missing-model", path=missing_path, format="gguf")
            )

            with (
                patch.dict(os.environ, {"KT_LANG": "en", "COLUMNS": "400"}),
                patch.object(user_model_registry, "USER_MODELS_FILE", registry_file),
            ):
                result = CliRunner().invoke(model_cmd.app, ["list", "--verbose"])

            self.assertEqual(result.exit_code, 0, result.output)
            self.assertIn("missing-model", result.output)
            self.assertIn("Missing", result.output)
            kept = UserModelRegistry(registry_file).list_models()
            self.assertEqual([model.name for model in kept], ["missing-model"])


if __name__ == "__main__":
    unittest.main()
