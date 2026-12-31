import copy
import io
import os
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import yaml
from typer.testing import CliRunner

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")

from kt_kernel.cli.commands import config as config_cmd
from kt_kernel.cli.config import settings as settings_module


def _write_config(root: Path, model_paths: list[Path], cache_dir: Path) -> Path:
    config_file = root / "config.yaml"
    config_file.write_text(
        yaml.safe_dump({"paths": {"models": [str(path) for path in model_paths], "cache": str(cache_dir)}}),
        encoding="utf-8",
    )
    return config_file


class TestSettingsDirectoryFallback(unittest.TestCase):
    def _unavailable_path(self, root: Path) -> Path:
        blocker = root / "not-a-directory"
        blocker.write_text("regular file", encoding="utf-8")
        return blocker / "models"

    def test_settings_creates_available_dirs_and_warns_for_unavailable(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            unavailable = self._unavailable_path(root)
            available = root / "models"
            cache_dir = root / "cache"
            config_file = _write_config(root, [available, unavailable], cache_dir)

            output = io.StringIO()
            with redirect_stdout(output):
                settings = settings_module.Settings(config_file)

            self.assertEqual(settings.get_model_paths(), [available, unavailable])
            self.assertTrue(available.is_dir())
            self.assertTrue(cache_dir.is_dir())
            self.assertIn("Failed to create directory", output.getvalue())
            self.assertIn(str(unavailable), output.getvalue())

    def test_set_saves_while_model_path_is_unavailable(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config_file = _write_config(root, [self._unavailable_path(root)], root / "cache")

            settings = settings_module.Settings(config_file)
            output = io.StringIO()
            with redirect_stdout(output):
                settings.set("server.port", 30001)

            saved = yaml.safe_load(config_file.read_text(encoding="utf-8"))
            self.assertEqual(saved["server"]["port"], 30001)
            self.assertIn("Failed to create directory", output.getvalue())

    def test_config_reset_recovers_from_unavailable_model_path(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            unavailable = self._unavailable_path(root)
            config_file = _write_config(root, [unavailable], root / "cache")
            defaults = copy.deepcopy(settings_module.DEFAULT_CONFIG)
            defaults["paths"]["models"] = str(root / "default-models")
            defaults["paths"]["cache"] = str(root / "default-cache")

            with (
                patch.object(settings_module, "DEFAULT_CONFIG", defaults),
                patch.object(settings_module, "DEFAULT_CONFIG_FILE", config_file),
                patch.object(settings_module, "_settings", None),
                patch.dict(os.environ, {"KT_LANG": "en"}),
            ):
                result = CliRunner().invoke(config_cmd.app, ["reset", "--yes"])

            self.assertEqual(result.exit_code, 0, result.output)
            saved = yaml.safe_load(config_file.read_text(encoding="utf-8"))
            self.assertEqual(saved["paths"]["models"], str(root / "default-models"))
            self.assertTrue((root / "default-models").is_dir())
            self.assertTrue((root / "default-cache").is_dir())


if __name__ == "__main__":
    unittest.main()
