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

from kt_kernel.cli.commands import doctor as doctor_cmd


class TestCliDoctorVariants(unittest.TestCase):
    def test_get_kt_kernel_info_parses_available_extension_variants(self):
        with TemporaryDirectory() as tmp:
            pkg_dir = Path(tmp) / "kt_kernel"
            pkg_dir.mkdir()
            (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
            (pkg_dir / "_kt_kernel_ext_amx.cpython-312-x86_64-linux-gnu.so").write_bytes(b"")
            (pkg_dir / "_kt_kernel_ext_avx512_bf16.cpython-312-x86_64-linux-gnu.so").write_bytes(b"")
            (pkg_dir / "_kt_kernel_ext_avx2.cpython-312-x86_64-linux-gnu.so").write_bytes(b"")
            (pkg_dir / "kt_kernel_ext.cpython-312-x86_64-linux-gnu.so").write_bytes(b"")

            fake_ext = types.SimpleNamespace(
                __file__=str(pkg_dir / "_kt_kernel_ext_amx.cpython-312-x86_64-linux-gnu.so")
            )
            fake_pkg = types.SimpleNamespace(
                __file__=str(pkg_dir / "__init__.py"),
                __version__="0.7.2",
                __cpu_variant__="amx",
                kt_kernel_ext=fake_ext,
            )

            with patch.dict(sys.modules, {"kt_kernel": fake_pkg}):
                info = doctor_cmd._get_kt_kernel_info()

            self.assertTrue(info["installed"])
            self.assertEqual(info["available_variants"], ["amx", "avx2", "avx512", "default"])


if __name__ == "__main__":
    unittest.main()
