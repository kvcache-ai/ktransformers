import json
import os
import struct
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from typer.testing import CliRunner

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")

from kt_kernel.cli.commands import model as model_cmd
from kt_kernel.cli.utils import model_verifier, user_model_registry
from kt_kernel.cli.utils.user_model_registry import UserModel


def _write_amx_safetensors(directory: Path) -> None:
    header = json.dumps(
        {"blk.0.ffn.exps.0.numa.0.weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
    ).encode("utf-8")
    (directory / "model-00001-of-00001.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + b"\0\0\0\0")


class _Registry:
    def __init__(self, models):
        self._models = models

    def get_model(self, name: str):
        return next((model for model in self._models if model.name == name), None)

    def list_models(self):
        return list(self._models)


def _amx_model(path: Path) -> UserModel:
    return UserModel(
        name="source-AMXINT4-NUMA1",
        path=str(path),
        format="safetensors",
        repo_id="Qwen/Qwen3-30B-A3B",
        repo_type="huggingface",
        amx_source_model="source",
        amx_quant_method="int4",
        amx_numa_nodes=1,
    )


class TestModelVerifyAmxGuard(unittest.TestCase):
    def test_verify_refuses_amx_weights_without_contacting_remote(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _write_amx_safetensors(root)
            local_file = root / "model-00001-of-00001.safetensors"
            original = local_file.read_bytes()
            model = _amx_model(root)

            with (
                patch.dict(os.environ, {"KT_LANG": "en"}),
                patch.object(user_model_registry, "UserModelRegistry", lambda: _Registry([model])),
                patch.object(
                    model_verifier,
                    "check_huggingface_connectivity",
                    side_effect=AssertionError("connectivity must not be checked for AMX weights"),
                ),
                patch.object(
                    model_verifier,
                    "fetch_model_sha256",
                    side_effect=AssertionError("remote hashes must not be fetched for AMX weights"),
                ),
            ):
                result = CliRunner().invoke(model_cmd.app, ["verify", model.name])

            self.assertEqual(result.exit_code, 0, result.output)
            self.assertIn("AMX-quantized weights", result.output)
            self.assertNotIn("Verification failed", result.output)
            self.assertEqual(local_file.read_bytes(), original)

    def test_interactive_verify_skips_amx_models(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _write_amx_safetensors(root)
            model = _amx_model(root)

            with (
                patch.dict(os.environ, {"KT_LANG": "en"}),
                patch.object(user_model_registry, "UserModelRegistry", lambda: _Registry([model])),
            ):
                result = CliRunner().invoke(model_cmd.app, ["verify"])

            self.assertEqual(result.exit_code, 0, result.output)
            self.assertIn("Skipping AMX-quantized models", result.output)

    def test_pre_operation_verification_skips_amx_weights(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _write_amx_safetensors(root)
            model = _amx_model(root)

            with (
                patch("rich.prompt.Confirm.ask", return_value=True),
                patch.object(
                    model_verifier,
                    "check_huggingface_connectivity",
                    side_effect=AssertionError("connectivity must not be checked for AMX weights"),
                ),
                patch.object(
                    model_verifier,
                    "fetch_model_sha256",
                    side_effect=AssertionError("remote hashes must not be fetched for AMX weights"),
                ),
            ):
                model_verifier.pre_operation_verification(model, _Registry([model]), "running")


if __name__ == "__main__":
    unittest.main()
