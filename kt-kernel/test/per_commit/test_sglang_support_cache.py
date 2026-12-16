"""Regression tests for the SGLang kt-kernel support cache.

`kt run` probes `python -m sglang.launch_server --help` once and caches a
positive verdict under ``~/.ktransformers/cache`` so later launches skip the
slow probe. The cache file used to be a bare ``true`` flag shared by every
interpreter and SGLang installation on the machine. After switching virtual
environments or replacing the kvcache-ai fork with upstream SGLang, the stale
verdict made `kt run` skip the probe and launch SGLang with ``--kt-*`` flags
it does not support, which fails inside SGLang instead of at the CLI gate.

The cached verdict must be bound to the interpreter and SGLang package that
produced it, and a failed re-check must not leave the old verdict behind.
"""

import importlib.metadata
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


CHECKER_PATH = Path(__file__).resolve().parents[2] / "python" / "cli" / "utils" / "sglang_checker.py"
SUPPORT_FLAG = "--kt-gpu-prefill-token-threshold"


def _install_kt_kernel_stubs():
    """Provide the kt_kernel modules sglang_checker imports at module load."""

    def ensure(name):
        module = sys.modules.get(name)
        if module is None:
            module = types.ModuleType(name)
            module.__path__ = []
            sys.modules[name] = module
        return module

    for name in ("kt_kernel", "kt_kernel.cli", "kt_kernel.cli.utils"):
        ensure(name)

    i18n = ensure("kt_kernel.cli.i18n")
    i18n.t = lambda key, **kwargs: key

    console_module = ensure("kt_kernel.cli.utils.console")
    console_module.console = types.SimpleNamespace(print=lambda *args, **kwargs: None)
    console_module.print_step = lambda *args, **kwargs: None
    console_module.print_warning = lambda *args, **kwargs: None


def _load_checker():
    _install_kt_kernel_stubs()
    spec = importlib.util.spec_from_file_location("sglang_checker_under_test", CHECKER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _Probe:
    """Stub subprocess.run for `python -m sglang.launch_server --help`."""

    def __init__(self, supported=True):
        self.supported = supported
        self.calls = 0

    def __call__(self, cmd, **kwargs):
        self.calls += 1
        flag = f"  {SUPPORT_FLAG} INT" if self.supported else "  --other-flag INT"
        return types.SimpleNamespace(stdout=f"usage: sglang.launch_server\n{flag}\n", stderr="", returncode=0)


class TestSglangSupportCache(unittest.TestCase):
    def setUp(self):
        self.checker = _load_checker()
        self._tmp = TemporaryDirectory()
        self.home = Path(self._tmp.name)

        self._home_patch = patch.object(Path, "home", classmethod(lambda cls: self.home))
        self._home_patch.start()

        fake_sglang = types.ModuleType("sglang")
        fake_sglang.__file__ = str(self.home / "site-packages" / "sglang" / "__init__.py")
        self._sglang_patch = patch.dict(sys.modules, {"sglang": fake_sglang})
        self._sglang_patch.start()

    def tearDown(self):
        self._sglang_patch.stop()
        self._home_patch.stop()
        self._tmp.cleanup()

    def _cache_path(self):
        return self.home / ".ktransformers" / "cache" / "sglang_kt_kernel_supported"

    def _call(self, probe, python_executable, package, version=None):
        packages = package if isinstance(package, dict) else {package: version}

        def fake_version(name):
            if name in packages:
                return packages[name]
            raise importlib.metadata.PackageNotFoundError(name)

        with (
            patch.object(sys, "executable", python_executable),
            patch("importlib.metadata.version", side_effect=fake_version),
            patch("subprocess.run", probe),
        ):
            return self.checker.check_sglang_kt_kernel_support()

    def test_cache_is_reused_within_the_same_environment(self):
        first = _Probe(supported=True)
        self.assertTrue(self._call(first, "/env-a/bin/python", "sglang-kt", "0.7.3")["supported"])
        self.assertTrue(self._cache_path().exists())

        second = _Probe(supported=True)
        result = self._call(second, "/env-a/bin/python", "sglang-kt", "0.7.3")
        self.assertTrue(result["from_cache"])
        self.assertEqual(second.calls, 0)

    def test_cache_is_ignored_after_interpreter_changes(self):
        self._call(_Probe(supported=True), "/env-a/bin/python", "sglang-kt", "0.7.3")

        probe = _Probe(supported=True)
        result = self._call(probe, "/env-b/bin/python", "sglang-kt", "0.7.3")
        self.assertFalse(result["from_cache"])
        self.assertEqual(probe.calls, 1)

    def test_cache_is_ignored_after_sglang_package_changes(self):
        self._call(_Probe(supported=True), "/env-a/bin/python", "sglang-kt", "0.7.3")

        probe = _Probe(supported=True)
        result = self._call(probe, "/env-a/bin/python", "sglang", "0.5.0")
        self.assertFalse(result["from_cache"])
        self.assertEqual(probe.calls, 1)

    def test_plain_text_legacy_cache_is_ignored(self):
        cache_path = self._cache_path()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text("true")

        probe = _Probe(supported=True)
        result = self._call(probe, "/env-a/bin/python", "sglang-kt", "0.7.3")
        self.assertFalse(result["from_cache"])
        self.assertEqual(probe.calls, 1)

        payload = json.loads(cache_path.read_text())
        self.assertEqual(payload.get("interpreter"), "/env-a/bin/python")
        self.assertEqual(payload.get("package"), "sglang-kt")
        self.assertEqual(payload.get("version"), "0.7.3")
        self.assertIs(payload.get("supported"), True)

    def test_failed_recheck_drops_the_old_verdict(self):
        self._call(_Probe(supported=True), "/env-a/bin/python", "sglang-kt", "0.7.3")

        result = self._call(_Probe(supported=False), "/env-b/bin/python", "sglang", "0.5.0")
        self.assertFalse(result["supported"])

        probe = _Probe(supported=True)
        result = self._call(probe, "/env-a/bin/python", "sglang-kt", "0.7.3")
        self.assertFalse(result["from_cache"])
        self.assertEqual(probe.calls, 1)

    def test_cache_is_bypassed_when_both_sglang_distributions_are_installed(self):
        self._call(_Probe(supported=True), "/env-a/bin/python", "sglang-kt", "0.7.3")
        self.assertTrue(self._cache_path().exists())

        both = {"sglang-kt": "0.7.3", "sglang": "0.5.0"}
        probe = _Probe(supported=False)
        result = self._call(probe, "/env-a/bin/python", both)
        self.assertFalse(result["from_cache"])
        self.assertFalse(result["supported"])
        self.assertEqual(probe.calls, 1)
        self.assertFalse(self._cache_path().exists())

        probe = _Probe(supported=True)
        result = self._call(probe, "/env-a/bin/python", both)
        self.assertFalse(result["from_cache"])
        self.assertTrue(result["supported"])
        self.assertEqual(probe.calls, 1)
        self.assertFalse(self._cache_path().exists())


if __name__ == "__main__":
    unittest.main()
