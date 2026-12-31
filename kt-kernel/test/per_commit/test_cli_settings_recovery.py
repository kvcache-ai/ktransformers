import os
import shutil
import sys
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")

from kt_kernel.cli.config import settings as settings_mod
from kt_kernel.cli.config.settings import Settings


class TestSettingsRecovery(unittest.TestCase):
    def setUp(self):
        self.temp_dir = TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.config_path = self.root / "config.yaml"
        self.defaults = deepcopy(settings_mod.DEFAULT_CONFIG)
        self.defaults["paths"]["models"] = str(self.root / "models")
        self.defaults["paths"]["cache"] = str(self.root / "cache")
        patches = (
            patch.object(settings_mod, "DEFAULT_CONFIG", self.defaults),
            patch.object(settings_mod, "DEFAULT_MODELS_DIR", self.root / "models"),
            patch.object(settings_mod, "DEFAULT_CACHE_DIR", self.root / "cache"),
        )
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_valid_config_loads_without_backup(self):
        self.config_path.write_text("general:\n  language: zh\nserver:\n  port: 12345\n", encoding="utf-8")

        settings = Settings(self.config_path)

        self.assertEqual(settings.get("general.language"), "zh")
        self.assertEqual(settings.get("server.port"), 12345)
        self.assertFalse((self.root / "config.yaml.bak").exists())

        settings.set("general._completion_installed", True)

        self.assertFalse((self.root / "config.yaml.bak").exists())
        self.assertEqual(Settings(self.config_path).get("server.port"), 12345)

    def test_invalid_yaml_is_backed_up_before_saving_defaults(self):
        original = "general:\n  language: zh\npaths:\n  models: /tmp/custom\nadvanced: [broken\n"
        self.config_path.write_text(original, encoding="utf-8")

        load_output = StringIO()
        with redirect_stdout(load_output):
            settings = Settings(self.config_path)

        backup_path = self.root / "config.yaml.bak"
        self.assertFalse(backup_path.exists())
        self.assertIn("Failed to load config", load_output.getvalue())
        self.assertEqual(settings.get("general.language"), "auto")
        self.assertEqual(self.config_path.read_text(encoding="utf-8"), original)

        save_output = StringIO()
        with redirect_stdout(save_output):
            settings.set("general._completion_installed", True)

        self.assertEqual(backup_path.read_text(encoding="utf-8"), original)
        self.assertIn(str(backup_path), save_output.getvalue())
        reloaded = Settings(self.config_path)
        self.assertIs(reloaded.get("general._completion_installed"), True)

    def test_non_mapping_yaml_is_backed_up_without_crashing(self):
        original = "- not\n- a\n- mapping\n"
        self.config_path.write_text(original, encoding="utf-8")

        load_output = StringIO()
        with redirect_stdout(load_output):
            settings = Settings(self.config_path)

        self.assertEqual(settings.get("general.language"), "auto")
        self.assertEqual(self.config_path.read_text(encoding="utf-8"), original)
        self.assertIn("Failed to load config", load_output.getvalue())

        with redirect_stdout(StringIO()):
            settings.set("general.color", False)

        self.assertEqual((self.root / "config.yaml.bak").read_text(encoding="utf-8"), original)

    def test_existing_backup_is_not_overwritten(self):
        original = "general: [broken\n"
        self.config_path.write_text(original, encoding="utf-8")
        existing_backup = self.root / "config.yaml.bak"
        existing_backup.write_text("older backup\n", encoding="utf-8")

        with redirect_stdout(StringIO()):
            settings = Settings(self.config_path)
            settings.set("general.color", False)

        self.assertEqual(existing_backup.read_text(encoding="utf-8"), "older backup\n")
        self.assertEqual((self.root / "config.yaml.bak.1").read_text(encoding="utf-8"), original)

    def test_unbacked_invalid_config_is_never_overwritten(self):
        original = "general: [broken\n"
        self.config_path.write_text(original, encoding="utf-8")
        with redirect_stdout(StringIO()):
            settings = Settings(self.config_path)

        with patch.object(shutil, "copy2", side_effect=OSError("denied")):
            with self.assertRaises(RuntimeError):
                settings.set("general.color", False)

        self.assertEqual(self.config_path.read_text(encoding="utf-8"), original)


if __name__ == "__main__":
    unittest.main()
