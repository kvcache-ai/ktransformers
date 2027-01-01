import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")

PYTHON_ROOT = Path(__file__).resolve().parents[2] / "python"
SFT_ROOT = PYTHON_ROOT / "sft"


def _load_sft_config():
    pkg_name = "kt_sft_env_bool_test_pkg"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(PYTHON_ROOT)]
    sft_pkg = types.ModuleType(f"{pkg_name}.sft")
    sft_pkg.__path__ = [str(SFT_ROOT)]
    sys.modules[pkg_name] = pkg
    sys.modules[sft_pkg.__name__] = sft_pkg

    for sub in ("backend", "config"):
        spec = importlib.util.spec_from_file_location(f"{pkg_name}.sft.{sub}", SFT_ROOT / f"{sub}.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[f"{pkg_name}.sft.config"]


sft_config = _load_sft_config()
KTConfig = sft_config.KTConfig
_env_bool = sft_config._env_bool


class TestSftEnvBoolOnSpelling(unittest.TestCase):
    def test_env_bool_accepts_on_and_rejects_falsy_spellings(self):
        for truthy in ("1", "true", "TRUE", "yes", "YES", "on", "ON", " on "):
            with self.subTest(value=truthy), patch.dict(os.environ, {"ACCELERATE_KT_TP_ENABLED": truthy}, clear=False):
                self.assertTrue(_env_bool("ACCELERATE_KT_TP_ENABLED", False))

        for falsy in ("0", "false", "no", "off", "OFF"):
            with self.subTest(value=falsy), patch.dict(os.environ, {"ACCELERATE_KT_TP_ENABLED": falsy}, clear=False):
                self.assertFalse(_env_bool("ACCELERATE_KT_TP_ENABLED", True))

    def test_kt_config_honors_accelerate_kt_tp_enabled_on(self):
        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("ACCELERATE_KT_")}
        with patch.dict(
            os.environ,
            {**clean_env, "ACCELERATE_KT_TP_ENABLED": "true", "ACCELERATE_KT_THREADPOOL_COUNT": "2"},
            clear=True,
        ):
            control_cfg = KTConfig(kt_num_threads=4)
            self.assertTrue(control_cfg.kt_tp_enabled)
            self.assertEqual(control_cfg.kt_threadpool_count if control_cfg.kt_tp_enabled else 1, 2)

        with patch.dict(
            os.environ,
            {**clean_env, "ACCELERATE_KT_TP_ENABLED": "on", "ACCELERATE_KT_THREADPOOL_COUNT": "2"},
            clear=True,
        ):
            trigger_cfg = KTConfig(kt_num_threads=4)
            self.assertTrue(trigger_cfg.kt_tp_enabled)
            self.assertEqual(trigger_cfg.kt_threadpool_count if trigger_cfg.kt_tp_enabled else 1, 2)


if __name__ == "__main__":
    unittest.main()
