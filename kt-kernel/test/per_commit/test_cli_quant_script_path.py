# SPDX-License-Identifier: Apache-2.0
"""kt quant must find convert_cpu_weights.py in source and installed wheels."""

import ast
import os
import sys
import tomllib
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


KT_KERNEL_DIR = Path(__file__).resolve().parents[2]


def _fake_kt_kernel(package_init: Path) -> types.ModuleType:
    module = types.ModuleType("kt_kernel")
    module.__file__ = str(package_init)
    return module


def _write_quant_script(script: Path) -> None:
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text("# conversion script\n", encoding="utf-8")


class TestQuantScriptLocation(unittest.TestCase):
    def test_finds_script_in_installed_wheel_layout(self):
        with TemporaryDirectory() as tmp:
            package_dir = Path(tmp) / "site-packages" / "kt_kernel"
            package_dir.mkdir(parents=True)
            (package_dir / "__init__.py").write_text("", encoding="utf-8")
            script = package_dir / "scripts" / "convert_cpu_weights.py"
            _write_quant_script(script)

            with patch.dict(sys.modules, {"kt_kernel": _fake_kt_kernel(package_dir / "__init__.py")}):
                root = quant_cmd._find_kt_kernel_path()

            self.assertIsNotNone(root)
            self.assertEqual(
                (Path(root) / "scripts" / "convert_cpu_weights.py").resolve(),
                script.resolve(),
            )

    def test_finds_script_in_source_checkout_layout(self):
        with TemporaryDirectory() as tmp:
            repo_dir = Path(tmp) / "kt-kernel"
            python_dir = repo_dir / "python"
            python_dir.mkdir(parents=True)
            (python_dir / "__init__.py").write_text("", encoding="utf-8")
            script = repo_dir / "scripts" / "convert_cpu_weights.py"
            _write_quant_script(script)

            with patch.dict(sys.modules, {"kt_kernel": _fake_kt_kernel(python_dir / "__init__.py")}):
                root = quant_cmd._find_kt_kernel_path()

            self.assertIsNotNone(root)
            self.assertEqual(Path(root).resolve(), repo_dir.resolve())

    def test_pyproject_packages_quant_scripts(self):
        data = tomllib.loads((KT_KERNEL_DIR / "pyproject.toml").read_text(encoding="utf-8"))
        setuptools = data["tool"]["setuptools"]
        self.assertIn("kt_kernel.scripts", setuptools["packages"])
        self.assertEqual(setuptools["package-dir"].get("kt_kernel.scripts"), "scripts")

    def test_setup_py_packages_quant_scripts(self):
        tree = ast.parse((KT_KERNEL_DIR / "setup.py").read_text(encoding="utf-8"))
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "setup"
        ]
        self.assertEqual(len(calls), 1)
        kwargs = {keyword.arg: keyword.value for keyword in calls[0].keywords if keyword.arg}
        packages = ast.literal_eval(kwargs["packages"])
        package_dir = ast.literal_eval(kwargs["package_dir"])
        self.assertIn("kt_kernel.scripts", packages)
        self.assertEqual(package_dir.get("kt_kernel.scripts"), "scripts")


if __name__ == "__main__":
    unittest.main()
