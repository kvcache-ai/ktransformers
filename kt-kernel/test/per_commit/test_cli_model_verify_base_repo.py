import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from typer.testing import CliRunner

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")

from kt_kernel.cli.commands import model as model_cmd
from kt_kernel.cli.utils import user_model_registry
from kt_kernel.cli.utils.user_model_registry import UserModel


class _Registry:
    def __init__(self, model: UserModel):
        self._model = model

    def get_model(self, name: str):
        return self._model if self._model.name == name else None

    def list_models(self):
        return []


class TestModelVerifyBaseRepoGuard(unittest.TestCase):
    def test_verify_refuses_repo_that_is_readme_base_model(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model.safetensors").write_bytes(b"weights")
            (root / "README.md").write_text(
                "---\n"
                "license_link: https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/LICENSE\n"
                "base_model:\n- Qwen/Qwen3-30B-A3B\n"
                "---\n",
                encoding="utf-8",
            )
            model = UserModel(
                name="my-finetune",
                path=str(root),
                format="safetensors",
                repo_id="Qwen/Qwen3-30B-A3B",
                repo_type="huggingface",
            )

            with (
                patch.dict(os.environ, {"KT_LANG": "en"}),
                patch.object(user_model_registry, "UserModelRegistry", lambda: _Registry(model)),
            ):
                result = CliRunner().invoke(model_cmd.app, ["verify", "my-finetune"])

            self.assertEqual(result.exit_code, 0, result.output)
            self.assertIn("listed as base_model", result.output)
            self.assertIn("Refusing to verify or repair local weights against the base model", result.output)


if __name__ == "__main__":
    unittest.main()
