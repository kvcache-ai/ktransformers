import importlib.util
import os
import sys
from pathlib import Path
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")


ENVIRONMENT_PATH = Path(__file__).resolve().parents[2] / "python" / "cli" / "utils" / "environment.py"
SPEC = importlib.util.spec_from_file_location("environment", ENVIRONMENT_PATH)
assert SPEC is not None and SPEC.loader is not None
environment = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(environment)


class TestParseCpuFlags(unittest.TestCase):
    def test_linux_avx512_vnni_flag_is_reported(self):
        # Subset of a Linux /proc/cpuinfo "flags" line on an AVX512-VNNI CPU (e.g. Ice Lake / Sapphire Rapids).
        flags = (
            "fpu sse sse2 ssse3 fma sse4_1 sse4_2 avx avx2 avx512f avx512bw avx512vl avx512_bf16 avx512_vnni".split()
        )

        result = environment._parse_cpu_flags(flags)

        self.assertEqual(
            result,
            [
                "AVX512BF16",
                "AVX512VNNI",
                "AVX512F",
                "AVX512BW",
                "AVX512VL",
                "AVX2",
                "AVX",
                "FMA",
                "SSE4.2",
                "SSE",
                "SSE2",
                "SSE4.1",
                "SSSE3",
            ],
        )


if __name__ == "__main__":
    unittest.main()
