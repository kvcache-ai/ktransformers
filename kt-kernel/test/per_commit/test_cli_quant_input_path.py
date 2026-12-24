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

from kt_kernel.cli.commands import quant as quant_cmd
from kt_kernel.cli.utils import user_model_registry
from kt_kernel.cli.utils.user_model_registry import UserModel, UserModelRegistry


class _Settings:
    def __init__(self, model_dirs):
        self._model_dirs = model_dirs

    def get_model_paths(self):
        return self._model_dirs


class TestCliQuantInputPath(unittest.TestCase):
    def test_resolves_registered_model_name(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry_file = root / "user_models.yaml"
            model_dir = root / "custom-model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            UserModelRegistry(registry_file).add_model(
                UserModel(name="MiniMind-Custom", path=str(model_dir), format="safetensors")
            )

            with patch.object(user_model_registry, "USER_MODELS_FILE", registry_file):
                resolved = quant_cmd._resolve_input_path("MiniMind-Custom", _Settings([]))

            self.assertEqual(resolved, model_dir)

    def test_resolves_direct_model_path(self):
        with TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "custom-model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text("{}", encoding="utf-8")

            resolved = quant_cmd._resolve_input_path(str(model_dir), _Settings([]))

            self.assertEqual(resolved, model_dir)

    def test_keeps_builtin_registry_fallback(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry_file = root / "user_models.yaml"
            model_dir = root / "DeepSeek-V3-0324"
            model_dir.mkdir()
            (model_dir / "config.json").write_text("{}", encoding="utf-8")

            with patch.object(user_model_registry, "USER_MODELS_FILE", registry_file):
                resolved = quant_cmd._resolve_input_path("dsv3", _Settings([root]))

            self.assertEqual(resolved, model_dir)


if __name__ == "__main__":
    unittest.main()
