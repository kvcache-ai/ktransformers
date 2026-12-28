import importlib.util
import tempfile
import unittest
from pathlib import Path

from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")


REPO_DETECTOR_PATH = Path(__file__).resolve().parents[2] / "python/cli/utils/repo_detector.py"
SPEC = importlib.util.spec_from_file_location("repo_detector", REPO_DETECTOR_PATH)
assert SPEC is not None and SPEC.loader is not None
repo_detector = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(repo_detector)


class TestRepoDetector(unittest.TestCase):
    def _detect(self, frontmatter: str):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "README.md").write_text(f"---\n{frontmatter}---\n", encoding="utf-8")
            return repo_detector.detect_repo_for_model(str(root))

    def test_base_model_only_is_not_local_repo(self):
        self.assertIsNone(self._detect("base_model:\n- Qwen/Qwen3-30B-A3B\n"))

    def test_license_link_to_base_model_is_ignored(self):
        frontmatter = (
            "license_link: https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/LICENSE\n"
            "base_model:\n- Qwen/Qwen3-30B-A3B\n"
        )
        self.assertIsNone(self._detect(frontmatter))

    def test_base_model_url_matches_license_link(self):
        frontmatter = (
            "license_link: https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/LICENSE\n"
            "base_model: https://huggingface.co/Qwen/Qwen3-30B-A3B\n"
        )
        self.assertIsNone(self._detect(frontmatter))

    def test_model_name_is_used_when_license_link_points_to_base_model(self):
        frontmatter = (
            "license_link: https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/LICENSE\n"
            "base_model: Qwen/Qwen3-30B-A3B\n"
            "model_name: Org/My-Finetune\n"
        )
        self.assertEqual(self._detect(frontmatter), ("Org/My-Finetune", "huggingface"))

    def test_model_index_is_used_when_license_link_points_to_base_model(self):
        frontmatter = (
            "license_link: https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/LICENSE\n"
            "base_model: [Qwen/Qwen3-30B-A3B]\n"
            "model-index:\n- name: Org/My-Finetune\n"
        )
        self.assertEqual(self._detect(frontmatter), ("Org/My-Finetune", "huggingface"))

    def test_self_license_link_is_still_detected(self):
        frontmatter = "license_link: https://huggingface.co/Org/My-Model/blob/main/LICENSE\n"
        self.assertEqual(self._detect(frontmatter), ("Org/My-Model", "huggingface"))

    def test_is_base_model_reference_matches_readme_metadata(self):
        frontmatter = (
            "license_link: https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/LICENSE\n"
            "base_model:\n- Qwen/Qwen3-30B-A3B\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "README.md").write_text(f"---\n{frontmatter}---\n", encoding="utf-8")
            self.assertTrue(repo_detector.is_base_model_reference(directory, "Qwen/Qwen3-30B-A3B"))
            self.assertFalse(repo_detector.is_base_model_reference(directory, "Org/My-Finetune"))


if __name__ == "__main__":
    unittest.main()
