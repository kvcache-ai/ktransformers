# SPDX-License-Identifier: Apache-2.0

import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")


def _load_shm_hub_module():
    restore_torch = False
    saved_torch = sys.modules.get("torch")
    pkg_name = "_kt_shm_hub_env_test_pkg"
    try:
        import torch  # noqa: F401
    except ModuleNotFoundError:
        restore_torch = True
        fake_torch = types.ModuleType("torch")
        fake_torch.bfloat16 = "bfloat16"
        fake_torch.float32 = "float32"
        fake_torch.int64 = "int64"
        fake_torch.int32 = "int32"
        fake_torch.uint8 = "uint8"
        fake_torch.Tensor = type("Tensor", (), {})
        sys.modules["torch"] = fake_torch

    fake_pkg = types.ModuleType(pkg_name)
    fake_pkg.__path__ = []
    fake_runtime = types.ModuleType(f"{pkg_name}.expert_runtime")
    fake_runtime.register_host_memory = lambda *_args, **_kwargs: (lambda: None)
    sys.modules[pkg_name] = fake_pkg
    sys.modules[f"{pkg_name}.expert_runtime"] = fake_runtime

    try:
        module_path = Path(__file__).resolve().parents[2] / "python" / "sft" / "shm_hub.py"
        spec = importlib.util.spec_from_file_location(f"{pkg_name}.shm_hub", module_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        if restore_torch:
            if saved_torch is None:
                sys.modules.pop("torch", None)
            else:
                sys.modules["torch"] = saved_torch


SHM_HUB = _load_shm_hub_module()


class TestShmHubEnvFlags(unittest.TestCase):
    def setUp(self):
        self._saved_shm = os.environ.get("KT_SHM_HUB")
        self._saved_gpu = os.environ.get("KT_GPU_EXPERTS")
        self._saved_auto = SHM_HUB._auto_gpu_experts
        SHM_HUB._auto_gpu_experts = False
        os.environ.pop("KT_SHM_HUB", None)
        os.environ.pop("KT_GPU_EXPERTS", None)

    def tearDown(self):
        SHM_HUB._auto_gpu_experts = self._saved_auto
        if self._saved_shm is None:
            os.environ.pop("KT_SHM_HUB", None)
        else:
            os.environ["KT_SHM_HUB"] = self._saved_shm
        if self._saved_gpu is None:
            os.environ.pop("KT_GPU_EXPERTS", None)
        else:
            os.environ["KT_GPU_EXPERTS"] = self._saved_gpu

    def test_shm_hub_and_gpu_experts_accept_truthy_env_spellings(self):
        for truthy in ("1", "true", "TRUE", "True", "on", "ON", "yes", "YES", " true ", " on "):
            with self.subTest(flag="KT_SHM_HUB", value=truthy):
                os.environ["KT_SHM_HUB"] = truthy
                os.environ.pop("KT_GPU_EXPERTS", None)
                self.assertTrue(SHM_HUB.shm_hub_enabled())
                self.assertFalse(SHM_HUB.gpu_experts_enabled())

            with self.subTest(flag="KT_GPU_EXPERTS", value=truthy):
                os.environ.pop("KT_SHM_HUB", None)
                os.environ["KT_GPU_EXPERTS"] = truthy
                self.assertFalse(SHM_HUB.shm_hub_enabled())
                self.assertTrue(SHM_HUB.gpu_experts_enabled())

    def test_shm_hub_and_gpu_experts_reject_falsy_env_spellings(self):
        for falsy in ("", "0", "false", "FALSE", "off", "OFF", "no", "2"):
            with self.subTest(value=falsy):
                os.environ["KT_SHM_HUB"] = falsy
                os.environ["KT_GPU_EXPERTS"] = falsy
                self.assertFalse(SHM_HUB.shm_hub_enabled())
                self.assertFalse(SHM_HUB.gpu_experts_enabled())


if __name__ == "__main__":
    unittest.main()
