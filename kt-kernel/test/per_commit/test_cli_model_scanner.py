import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")

from kt_kernel.cli.utils.environment import format_size_gb
from kt_kernel.cli.utils.model_scanner import format_size, scan_directory_for_models


class TestModelScanner(unittest.TestCase):
    def test_inclusive_minimum_file_size(self):
        for suffix in ("gguf", "safetensors"):
            for minimum in (2, 1.5):
                with self.subTest(suffix=suffix, minimum=minimum), TemporaryDirectory() as directory:
                    root = Path(directory)
                    (root / "config.json").write_text("{}")
                    limit = int(minimum * 1024**3)
                    for delta in (-1, 0, 1):
                        with (root / f"model-{delta}.{suffix}").open("wb") as model:
                            model.truncate(limit + delta)

                    models = scan_directory_for_models(directory, min_file_size_gb=minimum)

                    self.assertCountEqual(models[directory][3], [f"model-0.{suffix}", f"model-1.{suffix}"])

    def test_fractional_byte_minimum_rounds_up(self):
        cases = ((1.5 / 1024**3, 1, 2), (0.1, 107_374_182, 107_374_183))
        for suffix in ("gguf", "safetensors"):
            for minimum, below, at in cases:
                with self.subTest(suffix=suffix, minimum=minimum), TemporaryDirectory() as directory:
                    root = Path(directory)
                    (root / "config.json").write_text("{}")
                    for name, size in (("below", below), ("at", at)):
                        with (root / f"{name}.{suffix}").open("wb") as model:
                            model.truncate(size)

                    models = scan_directory_for_models(directory, min_file_size_gb=minimum)

                    self.assertEqual(models[directory][3], [f"at.{suffix}"])

    def test_zero_minimum_excludes_empty_files(self):
        for suffix in ("gguf", "safetensors"):
            with self.subTest(suffix=suffix), TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "config.json").write_text("{}")
                (root / f"empty.{suffix}").touch()
                (root / f"nonempty.{suffix}").write_bytes(b"x")

                models = scan_directory_for_models(directory, min_file_size_gb=0)

                self.assertEqual(models[directory][3], [f"nonempty.{suffix}"])

    def test_format_size_moves_to_the_next_unit_when_rounding_reaches_1024(self):
        cases = (
            (512, "512.0 B"),
            (1536, "1.5 KB"),
            (int(42.3 * 1024**3), "42.3 GB"),
            # 1024**4 - 1 is 1023.99999 GB, which used to print as 1024.0 GB
            (1024**4 - 1, "1.0 TB"),
            (1024**3 - 1, "1.0 GB"),
        )
        for size, label in cases:
            with self.subTest(size=size):
                self.assertEqual(format_size(size), label)

    def test_format_size_gb_moves_to_tb_when_rounding_reaches_1000(self):
        self.assertEqual(format_size_gb(512.04), "512.0GB")
        self.assertEqual(format_size_gb(999.96), "1.0TB")
        self.assertEqual(format_size_gb(1500), "1.5TB")


if __name__ == "__main__":
    unittest.main()
