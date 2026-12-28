import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")


DOWNLOAD_HELPER_PATH = Path(__file__).resolve().parents[2] / "python" / "cli" / "utils" / "download_helper.py"
SPEC = importlib.util.spec_from_file_location("download_helper", DOWNLOAD_HELPER_PATH)
assert SPEC is not None and SPEC.loader is not None
download_helper = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(download_helper)


class TestDownloadHelperMetadata(unittest.TestCase):
    def test_list_remote_files_hf_normalizes_none_size(self):
        fake_hub = ModuleType("huggingface_hub")

        class _FakeApi:
            def list_repo_tree(self, repo_id, recursive=True):
                return [
                    SimpleNamespace(type="directory", path="subdir", size=None),
                    SimpleNamespace(type="file", path="model.safetensors", size=None),
                    SimpleNamespace(type="file", path="config.json", size=128),
                    SimpleNamespace(type="file", path="empty.bin", size=0),
                ]

        fake_hub.HfApi = _FakeApi

        with patch.dict(sys.modules, {"huggingface_hub": fake_hub}):
            files = download_helper.list_remote_files_hf("org/model")

        self.assertEqual(
            files,
            [
                {"path": "model.safetensors", "size": 0},
                {"path": "config.json", "size": 128},
                {"path": "empty.bin", "size": 0},
            ],
        )
        self.assertEqual(download_helper.calculate_total_size(files), 128)

    def test_list_remote_files_ms_normalizes_none_name_and_size(self):
        fake_ms = ModuleType("modelscope")
        fake_hub = ModuleType("modelscope.hub")
        fake_api_mod = ModuleType("modelscope.hub.api")

        class _FakeHubApi:
            def get_model_files(self, model_id, recursive=True):
                return [
                    {"Name": None, "Path": "weights/model.safetensors", "Size": None},
                    {"Name": None, "Path": None, "Size": 64},
                    {"Name": "config.json", "Size": 0},
                ]

        fake_api_mod.HubApi = _FakeHubApi

        with patch.dict(
            sys.modules,
            {
                "modelscope": fake_ms,
                "modelscope.hub": fake_hub,
                "modelscope.hub.api": fake_api_mod,
            },
        ):
            files = download_helper.list_remote_files_ms("org/model")

        self.assertEqual(
            files,
            [
                {"path": "weights/model.safetensors", "size": 0},
                {"path": "", "size": 64},
                {"path": "config.json", "size": 0},
            ],
        )
        filtered = download_helper.filter_files_by_pattern(files, "*.safetensors")
        self.assertEqual(filtered, [{"path": "weights/model.safetensors", "size": 0}])
        self.assertEqual(download_helper.calculate_total_size(files), 64)

    def test_calculate_total_size_tolerates_none_and_missing_size(self):
        self.assertEqual(
            download_helper.calculate_total_size(
                [{"path": "a", "size": None}, {"path": "b"}, {"path": "c", "size": 256}]
            ),
            256,
        )


if __name__ == "__main__":
    unittest.main()
