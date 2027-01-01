import builtins
import importlib.util
import io
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")

CPU_DETECT_PATH = Path(__file__).resolve().parents[2] / "python" / "_cpu_detect.py"
SPEC = importlib.util.spec_from_file_location("kt_cpu_detect_env_under_test", CPU_DETECT_PATH)
assert SPEC is not None and SPEC.loader is not None
cpu_detect = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = cpu_detect
SPEC.loader.exec_module(cpu_detect)


class TestCpuDetectEnvOverride(unittest.TestCase):
    def _mock_amx_proc_cpuinfo(self):
        real_open = builtins.open
        fake_cpuinfo = (
            "flags : fpu avx2 avx512f avx512bw avx512_vnni avx512_vbmi avx512_bf16 amx_tile amx_int8 amx_bf16\n"
        )

        def _fake_open(path, *args, **kwargs):
            if path == "/proc/cpuinfo":
                return io.StringIO(fake_cpuinfo)
            return real_open(path, *args, **kwargs)

        return patch.object(builtins, "open", side_effect=_fake_open)

    def test_documented_avx512_alias_and_explicit_variants_do_not_fall_through(self):
        with self._mock_amx_proc_cpuinfo():
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("KT_KERNEL_CPU_VARIANT", None)
                self.assertEqual(cpu_detect.detect_cpu_features(), "amx")

            with patch.dict(os.environ, {"KT_KERNEL_CPU_VARIANT": "avx2"}, clear=False):
                self.assertEqual(cpu_detect.detect_cpu_features(), "avx2")

            for alias in ("avx512", "AVX512", " avx512 "):
                with self.subTest(alias=alias), patch.dict(os.environ, {"KT_KERNEL_CPU_VARIANT": alias}, clear=False):
                    self.assertEqual(cpu_detect.detect_cpu_features(), "avx512_base")

            for exact in ("amx", "avx512_bf16", "avx512_vbmi", "avx512_vnni", "avx512_base", "avx2"):
                with self.subTest(exact=exact), patch.dict(os.environ, {"KT_KERNEL_CPU_VARIANT": exact}, clear=False):
                    self.assertEqual(cpu_detect.detect_cpu_features(), exact)

    def test_initialize_validates_avx512_alias_end_to_end(self):
        extension = SimpleNamespace(__cpu_variant__="avx512_base")
        with (
            self._mock_amx_proc_cpuinfo(),
            patch.dict(os.environ, {"KT_KERNEL_CPU_VARIANT": "avx512"}, clear=False),
            patch.object(cpu_detect, "load_extension", return_value=extension) as mock_load,
        ):
            loaded, variant = cpu_detect.initialize()
            mock_load.assert_called_once_with("avx512_base")
            self.assertIs(loaded, extension)
            self.assertEqual(variant, "avx512_base")

    def test_invalid_env_variant_raises_instead_of_auto_detecting(self):
        with self._mock_amx_proc_cpuinfo():
            for bad in ("bogus", "sse4", "avx512_unknown"):
                with self.subTest(bad=bad), patch.dict(os.environ, {"KT_KERNEL_CPU_VARIANT": bad}, clear=False):
                    with self.assertRaisesRegex(ValueError, "Invalid KT_KERNEL_CPU_VARIANT"):
                        cpu_detect.detect_cpu_features()


if __name__ == "__main__":
    unittest.main()
