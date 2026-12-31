import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")

from kt_kernel.cli.utils.model_scanner import discover_models, scan_directory_for_models


class TestModelScanner(unittest.TestCase):
    def test_discovery_honors_size_and_depth_per_mount(self):
        with TemporaryDirectory() as tmp:
            mounts = []
            for suffix in ("gguf", "safetensors"):
                mount = Path(tmp) / suffix
                mounts.append(str(mount))
                for name, gib in (("small", 1), ("large", 3), ("nested/deep", 5)):
                    folder = mount / name
                    folder.mkdir(parents=True)
                    (folder / "config.json").write_text("{}")
                    with (folder / f"model.{suffix}").open("wb") as weights:
                        weights.truncate(gib * 1024**3)

            for minimum, expected in ((1, ["small", "large"]), (4, [])):
                with self.subTest(minimum=minimum):
                    models = discover_models(mounts, min_size_gb=minimum, max_depth=2)
                    paths = [str(Path(d) / name) for d in mounts for name in expected]
                    self.assertCountEqual([m.path for m in models], paths)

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


if __name__ == "__main__":
    unittest.main()
