"""Regression tests for `kt model clear-cache`.

The MoE analyzer writes its cache to ``moe_analysis_v2.json``, but the CLI
command used to look only for the pre-versioning ``moe_analysis.json``. On a
current installation the command therefore reported "No MoE cache found" and
left the file that is actually read behind, so stale analysis could not be
cleared from the CLI at all. The command must remove the analyzer's real cache
file and the legacy file when it is present.
"""

import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")


COMMANDS_DIR = Path(__file__).resolve().parents[2] / "python" / "cli"


def _module(name):
    module = sys.modules.get(name)
    if module is None:
        module = types.ModuleType(name)
        module.__path__ = []
        sys.modules[name] = module
    return module


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _install_package_stubs():
    for name in ("kt_kernel", "kt_kernel.cli", "kt_kernel.cli.config", "kt_kernel.cli.utils"):
        _module(name)

    i18n = _module("kt_kernel.cli.i18n")
    i18n.t = lambda key, **kwargs: key
    i18n.get_lang = lambda: "en"

    settings = _module("kt_kernel.cli.config.settings")
    settings.get_settings = lambda: types.SimpleNamespace(get=lambda key, default=None: default)

    console = _module("kt_kernel.cli.utils.console")
    console.confirm = lambda *args, **kwargs: False
    console.console = types.SimpleNamespace(print=lambda *args, **kwargs: None)
    console.print_error = lambda *args, **kwargs: None
    console.print_info = lambda *args, **kwargs: None
    console.print_step = lambda *args, **kwargs: None
    console.print_success = lambda *args, **kwargs: None
    console.print_warning = lambda *args, **kwargs: None
    console.prompt_choice = lambda *args, **kwargs: None

    # The command reads the cache path from the real analyzer module.
    _load_module(
        "kt_kernel.cli.utils.analyze_moe_model",
        COMMANDS_DIR / "utils" / "analyze_moe_model.py",
    )


def _load_model_command():
    _install_package_stubs()
    return _load_module("kt_model_command_under_test", COMMANDS_DIR / "commands" / "model.py")


class TestClearCache(unittest.TestCase):
    def setUp(self):
        self.model_command = _load_model_command()
        self._tmp = TemporaryDirectory()
        self.home = Path(self._tmp.name)
        self._home_patch = patch.object(Path, "home", classmethod(lambda cls: self.home))
        self._home_patch.start()
        self.cache_dir = self.home / ".ktransformers" / "cache"

    def tearDown(self):
        self._home_patch.stop()
        self._tmp.cleanup()

    def _write_cache(self, filename, payload):
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.cache_dir / filename
        path.write_text(json.dumps(payload))
        return path

    def _clear(self):
        with patch.object(self.model_command, "confirm", return_value=True):
            self.model_command.clear_cache()

    def test_removes_the_versioned_analyzer_cache(self):
        cache_file = self._write_cache("moe_analysis_v2.json", {"/model/a": {}})

        self._clear()

        self.assertFalse(cache_file.exists())

    def test_removes_both_versioned_and_legacy_cache_files(self):
        versioned = self._write_cache("moe_analysis_v2.json", {"/model/a": {}})
        legacy = self._write_cache("moe_analysis.json", {"/model/b": {}})

        self._clear()

        self.assertFalse(versioned.exists())
        self.assertFalse(legacy.exists())

    def test_leaves_caches_alone_when_the_user_declines(self):
        cache_file = self._write_cache("moe_analysis_v2.json", {"/model/a": {}})

        with patch.object(self.model_command, "confirm", return_value=False):
            self.model_command.clear_cache()

        self.assertTrue(cache_file.exists())


if __name__ == "__main__":
    unittest.main()
