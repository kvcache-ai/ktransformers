import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")

from kt_kernel.cli.utils.model_scanner import scan_directory_for_models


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

    def test_mixed_gguf_and_safetensors_preserves_gguf_format(self):
        with TemporaryDirectory() as gguf_only_dir:
            root = Path(gguf_only_dir)
            (root / "model.gguf").write_bytes(b"g" * 16)

            models = scan_directory_for_models(gguf_only_dir, min_file_size_gb=0)

            self.assertEqual(models[gguf_only_dir], ("gguf", 16, 1, ["model.gguf"]))

        with TemporaryDirectory() as mixed_dir:
            root = Path(mixed_dir)
            (root / "config.json").write_text("{}")
            (root / "model.gguf").write_bytes(b"g" * 16)
            (root / "model.safetensors").write_bytes(b"s" * 32)

            models = scan_directory_for_models(mixed_dir, min_file_size_gb=0)

            self.assertEqual(models[mixed_dir], ("gguf", 16, 1, ["model.gguf"]))

        with TemporaryDirectory() as safetensors_dir:
            root = Path(safetensors_dir)
            (root / "config.json").write_text("{}")
            (root / "model.safetensors").write_bytes(b"s" * 32)

            models = scan_directory_for_models(safetensors_dir, min_file_size_gb=0)

            self.assertEqual(models[safetensors_dir], ("safetensors", 32, 1, ["model.safetensors"]))


if __name__ == "__main__":
    unittest.main()
