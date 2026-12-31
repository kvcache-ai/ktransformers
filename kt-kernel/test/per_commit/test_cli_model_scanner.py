import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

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

    def test_find_scan_handles_newline_directory_names(self):
        for suffix in ("gguf", "safetensors"):
            with self.subTest(suffix=suffix), TemporaryDirectory() as directory:
                root = Path(directory) / "model\nname"
                root.mkdir()
                (root / "config.json").write_text("{}")
                (root / f"weights.{suffix}").write_bytes(b"x")

                models = scan_directory_for_models(directory, min_file_size_gb=0)

                self.assertIn(str(root), models)
                self.assertEqual(models[str(root)][0], suffix)
                self.assertEqual(models[str(root)][3], [f"weights.{suffix}"])

    def test_find_files_fast_handles_newline_directory_names(self):
        from kt_kernel.cli.utils.model_scanner import find_files_fast

        with TemporaryDirectory() as directory:
            root = Path(directory) / "dir\nname"
            root.mkdir()
            config = root / "config.json"
            config.write_text("{}")

            self.assertEqual(find_files_fast(directory, "config.json", max_depth=2), [str(config)])

    def test_find_scan_propagates_find_errors(self):
        errors = (subprocess.TimeoutExpired(cmd=["find"], timeout=120), OSError("find failed"))
        for error in errors:
            with self.subTest(error=type(error).__name__), patch(
                "kt_kernel.cli.utils.model_scanner.subprocess.run", side_effect=error
            ):
                with self.assertRaises(type(error)):
                    scan_directory_for_models(".", min_file_size_gb=0)

    def test_find_files_fast_preserves_error_fallback(self):
        from kt_kernel.cli.utils.model_scanner import find_files_fast

        errors = (subprocess.TimeoutExpired(cmd=["find"], timeout=30), OSError("find failed"))
        for error in errors:
            with self.subTest(error=type(error).__name__), patch(
                "kt_kernel.cli.utils.model_scanner.subprocess.run", side_effect=error
            ):
                self.assertEqual(find_files_fast(".", "config.json"), [])


if __name__ == "__main__":
    unittest.main()
