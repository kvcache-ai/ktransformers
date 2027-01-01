# SPDX-License-Identifier: Apache-2.0
"""CPU-only regression tests for honoring explicit --model-path in `kt run`."""

import importlib
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import typer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="default")


def _load_run_command_modules():
    try:
        import kt_kernel  # noqa: F401
        import kt_kernel.cli.commands.run as run_mod
        import kt_kernel.cli.utils.run_interactive as run_interactive_mod
        import kt_kernel.cli.utils.sglang_checker as sglang_checker_mod

        return run_mod, run_interactive_mod, sglang_checker_mod
    except Exception:
        pass

    python_root = Path(__file__).resolve().parents[2] / "python"
    pkg = ModuleType("kt_kernel")
    pkg.__path__ = [str(python_root)]
    sys.modules["kt_kernel"] = pkg

    sglang_checker_mod = importlib.import_module("kt_kernel.cli.utils.sglang_checker")
    run_interactive_mod = importlib.import_module("kt_kernel.cli.utils.run_interactive")
    run_mod = importlib.import_module("kt_kernel.cli.commands.run")
    return run_mod, run_interactive_mod, sglang_checker_mod


run_mod, run_interactive_mod, sglang_checker_mod = _load_run_command_modules()


class _FakeRegistry:
    def __init__(self, models):
        self._models = models

    def get_model(self, name):
        return self._models.get(name)

    def find_by_path(self, path):
        target = Path(path).resolve()
        for model in self._models.values():
            if Path(model.path).resolve() == target:
                return model
        return None

    def list_models(self):
        return list(self._models.values())


class _FakeSettings:
    def get(self, key, default=None):
        defaults = {
            "inference.gpu_experts": 0,
            "inference.cpu_threads": 4,
            "inference.numa_nodes": 1,
            "inference.tensor_parallel_size": 1,
            "inference.kt_method": "AMXINT4",
            "inference.attention_backend": "fa3",
            "inference.max_total_tokens": 8192,
            "inference.max_running_requests": 16,
            "inference.chunked_prefill_size": 4096,
            "inference.mem_fraction_static": 0.8,
            "inference.watchdog_timeout": 300,
            "inference.kt_gpu_prefill_threshold": 0,
            "inference.disable_shared_experts_fusion": False,
            "server.host": "127.0.0.1",
            "server.port": 30000,
        }
        return defaults.get(key, default)

    def get_env_vars(self):
        return {}


def _setup_run_mocks(monkeypatch, registry, *, verified_paths):
    monkeypatch.setattr(run_mod, "get_settings", lambda: _FakeSettings())
    monkeypatch.setattr(run_mod, "UserModelRegistry", lambda: registry)
    monkeypatch.setattr(sglang_checker_mod, "check_sglang_installation", lambda: {"installed": True})
    monkeypatch.setattr(sglang_checker_mod, "check_sglang_kt_kernel_support", lambda: {"supported": True})
    monkeypatch.setattr(run_mod, "detect_gpus", lambda: [SimpleNamespace(name="FakeGPU", vram_gb=24)])
    monkeypatch.setattr(
        run_mod, "detect_cpu_info", lambda: SimpleNamespace(name="FakeCPU", cores=16, threads=32, numa_nodes=1)
    )
    monkeypatch.setattr(run_mod, "detect_ram_gb", lambda: 64.0)
    monkeypatch.setattr(run_mod, "_check_conflicting_env_vars", lambda *a, **k: None)

    verifier_mod = ModuleType("kt_kernel.cli.utils.model_verifier")
    verifier_mod.pre_operation_verification = lambda user_model, *a, **k: verified_paths.append(user_model.path)
    monkeypatch.setitem(sys.modules, "kt_kernel.cli.utils.model_verifier", verifier_mod)


def _base_noninteractive_kwargs(model, model_path):
    return dict(
        model=model,
        host="127.0.0.1",
        port=30000,
        gpu_experts=0,
        cpu_threads=4,
        numa_nodes=(1,),
        tensor_parallel_size=1,
        model_path=model_path,
        weights_path=None,
        kt_method="AMXINT4",
        kt_gpu_prefill_threshold=0,
        attention_backend="fa3",
        max_total_tokens=8192,
        max_running_requests=16,
        chunked_prefill_size=4096,
        mem_fraction_static=0.8,
        watchdog_timeout=300,
        served_model_name=None,
        disable_shared_experts_fusion=False,
        quantize=False,
        advanced=False,
        dry_run=True,
        extra_cli_args=[],
    )


def _extract_flag(cmd, flag):
    idx = cmd.index(flag)
    return cmd[idx + 1]


def test_registered_model_name_honors_explicit_model_path(tmp_path, monkeypatch):
    reg_dir = tmp_path / "registry_model"
    custom_dir = tmp_path / "custom_model"
    reg_dir.mkdir()
    custom_dir.mkdir()

    reg_entry = SimpleNamespace(
        id="reg-1",
        name="my-registered-model",
        path=str(reg_dir),
        format="safetensors",
    )
    verified_paths = []
    built_cmds = []
    real_build = run_mod._build_sglang_command

    def _record_cmd(**kwargs):
        cmd = real_build(**kwargs)
        built_cmds.append(cmd)
        return cmd

    _setup_run_mocks(monkeypatch, _FakeRegistry({"my-registered-model": reg_entry}), verified_paths=verified_paths)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))
    monkeypatch.setattr(run_mod, "_build_sglang_command", _record_cmd)

    run_mod._run_impl(**_base_noninteractive_kwargs("my-registered-model", custom_dir))

    assert len(built_cmds) == 1
    assert _extract_flag(built_cmds[0], "--model") == str(custom_dir)
    assert _extract_flag(built_cmds[0], "--kt-weight-path") == str(custom_dir)
    assert verified_paths == []


def test_explicit_model_path_is_passed_to_sglang_command(tmp_path, monkeypatch):
    reg_dir = tmp_path / "registry_model"
    custom_dir = tmp_path / "custom_model"
    reg_dir.mkdir()
    custom_dir.mkdir()

    reg_entry = SimpleNamespace(
        id="reg-1",
        name="my-registered-model",
        path=str(reg_dir),
        format="safetensors",
    )
    captured = {}

    def _capture_cmd(**kwargs):
        captured["model_path"] = kwargs["model_path"]
        captured["weights_path"] = kwargs["weights_path"]
        return ["python", "-m", "sglang.launch_server", "--model", str(kwargs["model_path"])]

    _setup_run_mocks(monkeypatch, _FakeRegistry({"my-registered-model": reg_entry}), verified_paths=[])
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))
    monkeypatch.setattr(run_mod, "_build_sglang_command", _capture_cmd)

    run_mod._run_impl(**_base_noninteractive_kwargs("my-registered-model", custom_dir))

    assert captured["model_path"] == custom_dir


def test_explicit_model_path_overrides_positional_model_path(tmp_path, monkeypatch):
    pos_dir = tmp_path / "positional_model"
    override_dir = tmp_path / "override_model"
    pos_dir.mkdir()
    override_dir.mkdir()

    captured = {}

    def _capture_cmd(**kwargs):
        captured["model_path"] = kwargs["model_path"]
        return ["python", "-m", "sglang.launch_server", "--model", str(kwargs["model_path"])]

    _setup_run_mocks(monkeypatch, _FakeRegistry({}), verified_paths=[])
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))
    monkeypatch.setattr(run_mod, "_build_sglang_command", _capture_cmd)

    run_mod._run_impl(**_base_noninteractive_kwargs(str(pos_dir), override_dir))

    assert captured["model_path"] == override_dir


def test_nonexistent_explicit_model_path_fails_fast(tmp_path, monkeypatch):
    reg_dir = tmp_path / "registry_model"
    reg_dir.mkdir()
    missing_dir = tmp_path / "does_not_exist"

    reg_entry = SimpleNamespace(
        id="reg-1",
        name="my-registered-model",
        path=str(reg_dir),
        format="safetensors",
    )
    _setup_run_mocks(monkeypatch, _FakeRegistry({"my-registered-model": reg_entry}), verified_paths=[])
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))

    with pytest.raises(typer.Exit) as exc_info:
        run_mod._run_impl(**_base_noninteractive_kwargs("my-registered-model", missing_dir))

    assert exc_info.value.exit_code == 1


def test_registered_model_without_explicit_model_path_keeps_registry_path(tmp_path, monkeypatch):
    reg_dir = tmp_path / "registry_model"
    reg_dir.mkdir()

    reg_entry = SimpleNamespace(
        id="reg-1",
        name="my-registered-model",
        path=str(reg_dir),
        format="safetensors",
    )
    captured = {}
    verified_paths = []

    def _capture_cmd(**kwargs):
        captured["model_path"] = kwargs["model_path"]
        return ["python", "-m", "sglang.launch_server", "--model", str(kwargs["model_path"])]

    _setup_run_mocks(monkeypatch, _FakeRegistry({"my-registered-model": reg_entry}), verified_paths=verified_paths)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))
    monkeypatch.setattr(run_mod, "_build_sglang_command", _capture_cmd)

    run_mod._run_impl(**_base_noninteractive_kwargs("my-registered-model", None))

    assert captured["model_path"] == reg_dir
    assert verified_paths == [str(reg_dir)]


def test_interactive_mode_honors_explicit_model_path(tmp_path, monkeypatch):
    reg_dir = tmp_path / "registry_model"
    custom_dir = tmp_path / "custom_model"
    reg_dir.mkdir()
    custom_dir.mkdir()

    reg_entry = SimpleNamespace(id="reg-1", name="my-registered-model", path=str(reg_dir))
    wizard_config = {
        "model": reg_entry,
        "model_path": str(reg_dir),
        "weights_path": str(custom_dir),
        "gpu_experts": 0,
        "cpu_threads": 4,
        "numa_nodes": 1,
        "tp_size": 1,
        "kt_method": "AMXINT4",
        "kv_cache": 8192,
        "chunk_prefill": 4096,
        "gpu_prefill_threshold": 0,
        "mem_fraction_static": 0.8,
        "selected_gpus": [0],
    }
    captured = {}

    def _capture_cmd(**kwargs):
        captured["model_path"] = kwargs["model_path"]
        return ["python", "-m", "sglang.launch_server", "--model", str(kwargs["model_path"])]

    _setup_run_mocks(monkeypatch, _FakeRegistry({"my-registered-model": reg_entry}), verified_paths=[])
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(run_interactive_mod, "interactive_run_config", lambda *a, **k: wizard_config)
    monkeypatch.setattr(run_mod, "_build_sglang_command", _capture_cmd)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    kwargs = _base_noninteractive_kwargs("my-registered-model", custom_dir)
    kwargs["cpu_threads"] = None  # trigger interactive mode
    run_mod._run_impl(**kwargs)

    assert captured["model_path"] == custom_dir


def test_interactive_mode_rejects_nonexistent_explicit_model_path(tmp_path, monkeypatch):
    reg_dir = tmp_path / "registry_model"
    reg_dir.mkdir()
    missing_dir = tmp_path / "missing_model"

    reg_entry = SimpleNamespace(id="reg-1", name="my-registered-model", path=str(reg_dir))
    wizard_config = {
        "model": reg_entry,
        "model_path": str(reg_dir),
        "weights_path": str(reg_dir),
        "gpu_experts": 0,
        "cpu_threads": 4,
        "numa_nodes": 1,
        "tp_size": 1,
        "kt_method": "AMXINT4",
        "kv_cache": 8192,
        "chunk_prefill": 4096,
        "gpu_prefill_threshold": 0,
        "mem_fraction_static": 0.8,
        "selected_gpus": [0],
    }

    _setup_run_mocks(monkeypatch, _FakeRegistry({"my-registered-model": reg_entry}), verified_paths=[])
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(run_interactive_mod, "interactive_run_config", lambda *a, **k: wizard_config)

    kwargs = _base_noninteractive_kwargs("my-registered-model", missing_dir)
    kwargs["cpu_threads"] = None
    with pytest.raises(typer.Exit) as exc_info:
        run_mod._run_impl(**kwargs)

    assert exc_info.value.exit_code == 1
