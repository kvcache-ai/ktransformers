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
    pkg_name = "kt_sft_skiplora_format_test_pkg"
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


class TestSftSkipLoraBackendFormat(unittest.TestCase):
    def _clean_env(self) -> dict[str, str]:
        return {k: v for k, v in os.environ.items() if not k.startswith("ACCELERATE_KT_") and not k.startswith("KT_")}

    def test_amxbf16_and_skiplora_accept_matching_bf16_format(self):
        with patch.dict(os.environ, self._clean_env(), clear=True):
            control = KTConfig(kt_backend="AMXBF16", kt_expert_weight_format="bf16")
            self.assertEqual(control.kt_backend, "AMXBF16")
            self.assertEqual(control.kt_expert_weight_format, "bf16")

            for alias in ("AMXBF16_SkipLoRA", "amxbf16_skiplora"):
                with self.subTest(alias=alias):
                    cfg = KTConfig(kt_backend=alias, kt_expert_weight_format="bf16")
                    self.assertEqual(cfg.kt_backend, alias)
                    self.assertEqual(cfg.kt_expert_weight_format, "bf16")

            inferred = KTConfig(kt_backend="AMXBF16_SkipLoRA")
            self.assertEqual(inferred.kt_expert_weight_format, "bf16")

        with patch.dict(
            os.environ,
            {
                **self._clean_env(),
                "ACCELERATE_KT_BACKEND": "AMXBF16_SkipLoRA",
                "ACCELERATE_KT_EXPERT_WEIGHT_FORMAT": "bf16",
            },
            clear=True,
        ):
            env_cfg = KTConfig()
            self.assertEqual(env_cfg.kt_backend, "AMXBF16_SkipLoRA")
            self.assertEqual(env_cfg.kt_expert_weight_format, "bf16")

    def test_mismatched_formats_and_packed_full_weight_still_rejected(self):
        with patch.dict(os.environ, self._clean_env(), clear=True):
            for bad_fmt in ("int8", "fp8", "rawint4", "mxfp4"):
                with self.subTest(format=bad_fmt):
                    with self.assertRaisesRegex(ValueError, "conflicts with kt_backend"):
                        KTConfig(kt_backend="AMXBF16_SkipLoRA", kt_expert_weight_format=bad_fmt)

            for bad_backend in ("AMXINT8_SkipLoRA", "AMXINT4_SkipLoRA"):
                with self.subTest(backend=bad_backend):
                    with self.assertRaisesRegex(ValueError, "conflicts with kt_backend"):
                        KTConfig(kt_backend=bad_backend, kt_expert_weight_format="bf16")

            with self.assertRaisesRegex(ValueError, "AMXBF16"):
                KTConfig(
                    kt_backend="AMXBF16_SkipLoRA",
                    kt_train_mode="full",
                    kt_full_weight_storage="packed",
                )


if __name__ == "__main__":
    unittest.main()
