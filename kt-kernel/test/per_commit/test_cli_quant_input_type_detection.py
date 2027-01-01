import json
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[3]
KT_KERNEL_PYTHON = REPO_ROOT / "kt-kernel" / "python"


def _write_safetensors_header(path: Path, tensors: dict) -> None:
    header_bytes = json.dumps(tensors).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)


def _load_quant_module():
    """Import kt_kernel.cli.commands.quant without requiring native kt_kernel._cpuinfer."""
    saved = {}
    stub_names = [
        "kt_kernel",
        "kt_kernel.cli",
        "kt_kernel.cli.commands",
        "kt_kernel.cli.commands.model",
        "kt_kernel.cli.config",
        "kt_kernel.cli.config.settings",
        "kt_kernel.cli.i18n",
        "kt_kernel.cli.utils",
        "kt_kernel.cli.utils.analyze_moe_model",
        "kt_kernel.cli.utils.console",
        "kt_kernel.cli.utils.environment",
        "kt_kernel.cli.utils.model_verifier",
        "kt_kernel.cli.utils.user_model_registry",
    ]
    for name in stub_names + ["kt_kernel.cli.commands.quant"]:
        if name in sys.modules:
            saved[name] = sys.modules.pop(name)

    try:
        kt_pkg = types.ModuleType("kt_kernel")
        kt_pkg.__path__ = [str(KT_KERNEL_PYTHON)]
        kt_pkg.__file__ = str(KT_KERNEL_PYTHON / "__init__.py")
        sys.modules["kt_kernel"] = kt_pkg

        cli_pkg = types.ModuleType("kt_kernel.cli")
        cli_pkg.__path__ = [str(KT_KERNEL_PYTHON / "cli")]
        sys.modules["kt_kernel.cli"] = cli_pkg

        cmd_pkg = types.ModuleType("kt_kernel.cli.commands")
        cmd_pkg.__path__ = [str(KT_KERNEL_PYTHON / "cli" / "commands")]
        sys.modules["kt_kernel.cli.commands"] = cmd_pkg

        cfg_pkg = types.ModuleType("kt_kernel.cli.config")
        sys.modules["kt_kernel.cli.config"] = cfg_pkg
        settings_mod = types.ModuleType("kt_kernel.cli.config.settings")
        settings_mod.get_settings = lambda: SimpleNamespace(
            weights_dir=None,
            get_model_paths=lambda: [],
        )
        sys.modules["kt_kernel.cli.config.settings"] = settings_mod

        i18n_mod = types.ModuleType("kt_kernel.cli.i18n")
        i18n_mod.t = lambda key, **kwargs: key
        sys.modules["kt_kernel.cli.i18n"] = i18n_mod

        utils_pkg = types.ModuleType("kt_kernel.cli.utils")
        utils_pkg.__path__ = [str(KT_KERNEL_PYTHON / "cli" / "utils")]
        sys.modules["kt_kernel.cli.utils"] = utils_pkg

        console_mod = types.ModuleType("kt_kernel.cli.utils.console")
        console_mod.confirm = lambda *a, **kw: True
        console_mod.console = SimpleNamespace(print=lambda *a, **kw: None)
        console_mod.create_progress = lambda *a, **kw: None
        console_mod.print_error = lambda *a, **kw: None
        console_mod.print_info = lambda *a, **kw: None
        console_mod.print_step = lambda *a, **kw: None
        console_mod.print_success = lambda *a, **kw: None
        console_mod.print_warning = lambda *a, **kw: None
        sys.modules["kt_kernel.cli.utils.console"] = console_mod

        env_mod = types.ModuleType("kt_kernel.cli.utils.environment")
        env_mod.detect_cpu_info = lambda: SimpleNamespace(cores=16, threads=32, numa_nodes=2)
        sys.modules["kt_kernel.cli.utils.environment"] = env_mod

        model_mod = types.ModuleType("kt_kernel.cli.commands.model")
        model_mod.is_amx_weights = lambda path: (False, None)
        sys.modules["kt_kernel.cli.commands.model"] = model_mod

        analyze_mod = types.ModuleType("kt_kernel.cli.utils.analyze_moe_model")
        analyze_mod.analyze_moe_model = lambda path, use_cache=True: {
            "is_moe": True,
            "num_experts": 8,
            "num_experts_per_tok": 2,
        }
        sys.modules["kt_kernel.cli.utils.analyze_moe_model"] = analyze_mod

        verifier_mod = types.ModuleType("kt_kernel.cli.utils.model_verifier")
        verifier_mod.pre_operation_verification = lambda *a, **kw: None
        sys.modules["kt_kernel.cli.utils.model_verifier"] = verifier_mod

        reg_mod = types.ModuleType("kt_kernel.cli.utils.user_model_registry")

        class _DummyRegistry:
            def find_by_path(self, path):
                return None

            def suggest_name(self, base):
                return base

            def add_model(self, model):
                return None

        reg_mod.UserModelRegistry = _DummyRegistry
        reg_mod.UserModel = SimpleNamespace
        sys.modules["kt_kernel.cli.utils.user_model_registry"] = reg_mod

        import importlib

        quant_mod = importlib.import_module("kt_kernel.cli.commands.quant")
        return quant_mod, saved
    except Exception:
        for name in stub_names + ["kt_kernel.cli.commands.quant"]:
            sys.modules.pop(name, None)
        sys.modules.update(saved)
        raise


class TestCliQuantInputTypeDetection(unittest.TestCase):
    def setUp(self):
        self.quant_mod, self._saved_modules = _load_quant_module()

    def tearDown(self):
        for key in list(sys.modules.keys()):
            if key == "kt_kernel" or key.startswith("kt_kernel."):
                sys.modules.pop(key, None)
        sys.modules.update(self._saved_modules)

    def _run_noninteractive_quant(self, model_dir: Path, input_type=None) -> list:
        captured_cmds = []

        def fake_run(cmd, **kwargs):
            captured_cmds.append(list(cmd))
            return SimpleNamespace(returncode=0)

        fake_kt_root = REPO_ROOT / "kt-kernel"
        with (
            mock.patch.object(self.quant_mod.sys, "stdin", SimpleNamespace(isatty=lambda: False)),
            mock.patch.object(self.quant_mod, "_find_kt_kernel_path", return_value=fake_kt_root),
            mock.patch.object(self.quant_mod.subprocess, "run", side_effect=fake_run),
            mock.patch("shutil.disk_usage", return_value=SimpleNamespace(free=10 * 1024**4)),
        ):
            self.quant_mod.quant(
                model=str(model_dir),
                method=self.quant_mod.QuantMethod.INT4,
                output=model_dir / "out",
                input_type=input_type,
                cpu_threads=8,
                numa_nodes=1,
                no_merge=False,
                gpu=False,
                yes=True,
            )

        self.assertEqual(len(captured_cmds), 1)
        return captured_cmds[0]

    def test_noninteractive_quant_control_and_trigger_bf16_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "bf16_moe"
            ckpt.mkdir()
            (ckpt / "config.json").write_text(
                json.dumps({"torch_dtype": "bfloat16", "num_experts": 8}),
                encoding="utf-8",
            )

            # Control: explicit --input-type bf16 passes bf16 to converter
            cmd_control = self._run_noninteractive_quant(ckpt, input_type="bf16")
            idx_control = cmd_control.index("--input-type")
            self.assertEqual(cmd_control[idx_control + 1], "bf16")

            # Trigger: omitted --input-type auto-detects bf16 instead of hardcoded fp8
            cmd_trigger = self._run_noninteractive_quant(ckpt, input_type=None)
            idx_trigger = cmd_trigger.index("--input-type")
            self.assertEqual(cmd_trigger[idx_trigger + 1], "bf16")

    def test_detect_input_type_fp8_fp16_awq_and_safetensors_headers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. FP8 checkpoint with quantization_config + torch_dtype="bfloat16" -> fp8
            fp8_dir = root / "fp8_moe"
            fp8_dir.mkdir()
            (fp8_dir / "config.json").write_text(
                json.dumps(
                    {
                        "torch_dtype": "bfloat16",
                        "quantization_config": {
                            "quant_method": "fp8",
                            "fmt": "e4m3",
                            "weight_block_size": [128, 128],
                        },
                    }
                ),
                encoding="utf-8",
            )
            cmd_fp8 = self._run_noninteractive_quant(fp8_dir, input_type=None)
            self.assertEqual(cmd_fp8[cmd_fp8.index("--input-type") + 1], "fp8")

            # 2. FP16 checkpoint via nested text_config -> fp16
            fp16_dir = root / "fp16_moe"
            fp16_dir.mkdir()
            (fp16_dir / "config.json").write_text(
                json.dumps({"text_config": {"torch_dtype": "float16", "num_experts": 8}}),
                encoding="utf-8",
            )
            cmd_fp16 = self._run_noninteractive_quant(fp16_dir, input_type=None)
            self.assertEqual(cmd_fp16[cmd_fp16.index("--input-type") + 1], "fp16")

            # 3. AWQ checkpoint -> awq
            awq_dir = root / "awq_moe"
            awq_dir.mkdir()
            (awq_dir / "config.json").write_text(
                json.dumps({"quantization_config": {"quant_method": "awq"}}),
                encoding="utf-8",
            )
            self.assertEqual(self.quant_mod._detect_input_type(awq_dir), "awq")

            # 4. Safetensors header fallback when config.json omits torch_dtype
            st_fp16_dir = root / "st_fp16_moe"
            st_fp16_dir.mkdir()
            (st_fp16_dir / "config.json").write_text(json.dumps({"num_experts": 8}), encoding="utf-8")
            _write_safetensors_header(
                st_fp16_dir / "model.safetensors",
                {
                    "model.layers.0.mlp.experts.0.up_proj.weight": {
                        "dtype": "F16",
                        "shape": [16, 16],
                        "data_offsets": [0, 512],
                    }
                },
            )
            self.assertEqual(self.quant_mod._detect_input_type(st_fp16_dir), "fp16")

            # 5. Minimal config.json with no dtype/quantization metadata defaults to bf16 (not fp8)
            minimal_dir = root / "minimal_moe"
            minimal_dir.mkdir()
            (minimal_dir / "config.json").write_text(json.dumps({"num_experts": 8}), encoding="utf-8")
            self.assertEqual(self.quant_mod._detect_input_type(minimal_dir), "bf16")


if __name__ == "__main__":
    unittest.main()
