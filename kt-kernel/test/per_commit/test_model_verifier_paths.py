"""Regression tests for verifying model files by repo-relative path."""

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")

MODEL_VERIFIER_PATH = Path(__file__).resolve().parents[2] / "python" / "cli" / "utils" / "model_verifier.py"
sys.path.insert(0, str(MODEL_VERIFIER_PATH.parent))

import model_verifier  # noqa: E402


def _write_tree(root: Path) -> dict[str, bytes]:
    files = {
        "model.safetensors": b"weights",
        "config.json": b'{"top": 1}',
        "inference/config.json": b'{"nested": 2}',
        "encoding/model.py": b"print('nested')\n",
    }
    for relative_path, data in files.items():
        target = root / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    (root / "README.md").write_text("not a model file", encoding="utf-8")
    return files


def _git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data).hexdigest()


def _remote_hashes(files: dict[str, bytes]) -> dict[str, str]:
    return {
        "model.safetensors": hashlib.sha256(files["model.safetensors"]).hexdigest(),
        "config.json": _git_blob_sha1(files["config.json"]),
        "inference/config.json": _git_blob_sha1(files["inference/config.json"]),
        "encoding/model.py": _git_blob_sha1(files["encoding/model.py"]),
    }


class TestModelVerificationPaths(unittest.TestCase):
    def test_list_local_model_files_is_recursive_for_all_suffixes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_tree(root)

            relative = [path.relative_to(root).as_posix() for path in model_verifier.list_local_model_files(root)]

            self.assertEqual(
                relative,
                ["config.json", "encoding/model.py", "inference/config.json", "model.safetensors"],
            )

    def test_calculate_local_sha256_keys_by_relative_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _write_tree(root)

            local_hashes = model_verifier.calculate_local_sha256(
                root, "*.safetensors", files_list=model_verifier.list_local_model_files(root)
            )

            self.assertEqual(local_hashes["config.json"], hashlib.sha256(files["config.json"]).hexdigest())
            self.assertEqual(
                local_hashes["inference/config.json"],
                hashlib.sha256(files["inference/config.json"]).hexdigest(),
            )

    def test_healthy_model_verifies_with_sha256_and_git_blob_digests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _write_tree(root)

            result = model_verifier.verify_local_hashes(root, _remote_hashes(files))

            self.assertEqual(result["status"], "passed")
            self.assertEqual(result["files_checked"], 4)
            self.assertEqual(result["files_passed"], 4)
            self.assertEqual(result["files_failed"], [])

    def test_same_basename_in_different_directories_does_not_collide(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _write_tree(root)
            remote = _remote_hashes(files)
            (root / "config.json").write_bytes(b'{"changed": 1}')

            result = model_verifier.verify_local_hashes(root, remote)

            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["files_missing"], [])
            self.assertEqual(result["files_failed"], ["config.json (hash mismatch)"])
            self.assertEqual(result["files_passed"], 3)

    def test_missing_and_corrupt_nested_files_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _write_tree(root)
            remote = _remote_hashes(files)
            (root / "encoding/model.py").unlink()
            (root / "inference/config.json").write_bytes(b'{"tampered": 1}')

            result = model_verifier.verify_local_hashes(root, remote)

            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["files_missing"], ["encoding/model.py"])
            self.assertIn("inference/config.json (hash mismatch)", result["files_failed"])
            self.assertIn("encoding/model.py (missing)", result["files_failed"])
            self.assertEqual(result["files_passed"], 2)

    def test_reverify_selects_exact_relative_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _write_tree(root)
            remote = _remote_hashes(files)

            result = model_verifier.verify_local_hashes(
                root,
                remote,
                files_to_verify=["inference/config.json (hash mismatch)"],
            )

            self.assertEqual(result["status"], "passed")
            self.assertEqual(result["files_checked"], 1)
            self.assertEqual(result["files_passed"], 1)

    def test_unrecognized_remote_digests_are_not_reported_as_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _write_tree(root)
            remote = {"model.safetensors": hashlib.sha256(files["model.safetensors"]).hexdigest(), "config.json": None}

            result = model_verifier.verify_local_hashes(root, remote)

            self.assertEqual(result["status"], "passed")
            self.assertEqual(result["files_checked"], 1)

    def test_verify_model_integrity_with_progress_uses_relative_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _write_tree(root)
            remote = _remote_hashes(files)

            with patch.object(model_verifier, "fetch_model_sha256", return_value=remote):
                result = model_verifier.verify_model_integrity_with_progress(
                    "huggingface", "example/model", root, files_to_verify=None
                )

            self.assertEqual(result["status"], "passed")
            self.assertEqual(result["files_checked"], 4)
            self.assertEqual(result["files_passed"], 4)


if __name__ == "__main__":
    unittest.main()
