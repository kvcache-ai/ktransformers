# SPDX-License-Identifier: Apache-2.0
"""CPU-only regressions for the MoE analysis cache under concurrent saves."""

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="default")


def _load_analyze_module():
    path = Path(__file__).resolve().parents[2] / "python/cli/utils/analyze_moe_model.py"
    spec = importlib.util.spec_from_file_location("analyze_moe_model_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class AnalyzeMoeCacheTests(unittest.TestCase):
    def setUp(self):
        self.module = _load_analyze_module()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.cache_file = self.root / "moe_analysis_v2.json"

    def _model_dir(self, index: int) -> Path:
        path = self.root / f"model-{index}"
        path.mkdir()
        (path / "config.json").write_text("{}", encoding="utf-8")
        return path

    def test_concurrent_saves_keep_every_model(self):
        model_dirs = [self._model_dir(index) for index in range(8)]
        original_save_all = self.module._save_all_cache

        def slow_save_all(cache_data):
            # Widen the read-modify-write window without holding a barrier, so
            # an unguarded implementation deterministically lets the last
            # writer replace all earlier entries.
            time.sleep(0.05)
            original_save_all(cache_data)

        barrier = threading.Barrier(len(model_dirs))

        def save(index: int) -> None:
            barrier.wait()
            self.module._save_cache(model_dirs[index], {"is_moe": True, "num_experts": index + 1})

        with (
            patch.object(self.module, "_get_cache_file", return_value=self.cache_file),
            patch.object(self.module, "_save_all_cache", side_effect=slow_save_all),
        ):
            with ThreadPoolExecutor(max_workers=len(model_dirs)) as executor:
                list(executor.map(save, range(len(model_dirs))))

        saved = json.loads(self.cache_file.read_text(encoding="utf-8"))
        self.assertEqual(len(saved), len(model_dirs))
        for index, model_dir in enumerate(model_dirs):
            entry = saved[str(model_dir.resolve())]
            self.assertEqual(entry["result"]["num_experts"], index + 1)

    def test_failed_write_keeps_previous_cache_intact(self):
        original = {"existing": {"cache_version": 2, "result": {"is_moe": True, "num_experts": 2}}}
        with patch.object(self.module, "_get_cache_file", return_value=self.cache_file):
            self.module._save_all_cache(original)
            before = self.cache_file.read_text(encoding="utf-8")
            with patch.object(self.module.json, "dump", side_effect=OSError("disk full")):
                with self.assertWarns(UserWarning):
                    self.module._save_all_cache({"replacement": {"cache_version": 2}})

        self.assertEqual(self.cache_file.read_text(encoding="utf-8"), before)
        self.assertEqual(list(self.root.iterdir()), [self.cache_file])


if __name__ == "__main__":
    unittest.main()
