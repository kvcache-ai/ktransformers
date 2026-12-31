import importlib.util
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")


ENVIRONMENT_PATH = Path(__file__).resolve().parents[2] / "python" / "cli" / "utils" / "environment.py"
SPEC = importlib.util.spec_from_file_location("environment", ENVIRONMENT_PATH)
assert SPEC is not None and SPEC.loader is not None
environment = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(environment)


def memory_device(speed):
    return f"Memory Device\n\tSize: 32 GB\n\tType: DDR5\n\tSpeed: {speed}\n\tConfigured Memory Speed: 4400 MT/s\n"


class TestParseDmidecodeMemory(unittest.TestCase):
    def _speed(self, *speeds):
        speed, mem_type, _ = environment._parse_dmidecode_memory("\n".join(memory_device(s) for s in speeds))
        self.assertEqual(mem_type, "DDR5")
        return speed

    def test_current_dmidecode_unit(self):
        self.assertEqual(self._speed("4800 MT/s"), 4800)

    def test_older_dmidecode_unit(self):
        self.assertEqual(self._speed("4800 MHz"), 4800)

    def test_empty_slot_is_ignored(self):
        self.assertEqual(self._speed("Unknown", "4800 MT/s"), 4800)

    def test_unknown_speed_gives_none(self):
        self.assertIsNone(self._speed("Unknown"))


if __name__ == "__main__":
    unittest.main()
