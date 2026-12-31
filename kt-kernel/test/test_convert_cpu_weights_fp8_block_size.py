import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


def _load_script(monkeypatch, filename: str):
    if "kt_kernel" not in sys.modules:
        stub = types.ModuleType("kt_kernel")
        stub.KTMoEWrapper = object
        monkeypatch.setitem(sys.modules, "kt_kernel", stub)
    module_name = f"_test_{Path(filename).stem}"
    spec = importlib.util.spec_from_file_location(module_name, SCRIPTS_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _reference_dequant(weight: torch.Tensor, scale: torch.Tensor, block_m: int, block_n: int) -> torch.Tensor:
    M, N = weight.shape
    rows = torch.arange(M, device=weight.device) // block_m
    cols = torch.arange(N, device=weight.device) // block_n
    return weight.to(torch.float32) * scale[rows[:, None], cols[None, :]]


@pytest.mark.parametrize("script_name", ["convert_cpu_weights.py", "convert_cpu_weights_ds4.py"])
@pytest.mark.parametrize("block_size", [[64, 64], [64, 128], [128, 64], [128, 128]])
def test_load_model_config_accepts_valid_fp8_block_size(monkeypatch, tmp_path, script_name, block_size):
    mod = _load_script(monkeypatch, script_name)
    cfg = {
        "n_routed_experts": 2,
        "num_experts_per_tok": 1,
        "hidden_size": 256,
        "moe_intermediate_size": 256,
        "num_hidden_layers": 1,
        "quantization_config": {"quant_method": "fp8", "weight_block_size": block_size},
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    loaded = mod.load_model_config(str(tmp_path), input_type="fp8")
    assert loaded["fp8_weight_block_size"] == block_size


@pytest.mark.parametrize("script_name", ["convert_cpu_weights.py", "convert_cpu_weights_ds4.py"])
@pytest.mark.parametrize(
    "bad_block",
    [
        [0, 64],
        [64, 0],
        [-64, 64],
        [True, 64],
        [64, False],
        [96, 96],
        [64, 96],
        [64, 64.0],
        ["64", "64"],
        [64],
        64,
    ],
)
def test_load_model_config_rejects_invalid_fp8_block_size(monkeypatch, tmp_path, script_name, bad_block):
    mod = _load_script(monkeypatch, script_name)
    cfg = {
        "n_routed_experts": 2,
        "num_experts_per_tok": 1,
        "hidden_size": 256,
        "moe_intermediate_size": 256,
        "num_hidden_layers": 1,
        "quantization_config": {"quant_method": "fp8", "weight_block_size": bad_block},
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="weight_block_size"):
        mod.load_model_config(str(tmp_path), input_type="fp8")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton FP8 dequant requires CUDA")
@pytest.mark.parametrize("script_name", ["convert_cpu_weights.py", "convert_cpu_weights_ds4.py"])
@pytest.mark.parametrize(
    ("shape", "block_size"),
    [
        ((128, 128), 128),
        ((256, 256), [64, 64]),
        ((128, 256), [64, 128]),
        ((128, 256), (64, 128)),
        ((256, 128), [128, 64]),
        ((130, 194), [64, 64]),
        ((130, 194), [64, 128]),
        ((130, 194), [128, 64]),
    ],
)
def test_weight_dequant_honors_fp8_block_size(monkeypatch, script_name, shape, block_size):
    mod = _load_script(monkeypatch, script_name)
    torch.manual_seed(0)
    M, N = shape
    block_m, block_n = (block_size, block_size) if isinstance(block_size, int) else block_size
    sm = (M + block_m - 1) // block_m
    sn = (N + block_n - 1) // block_n
    weight = (torch.randn(M, N, device="cuda") * 2.0).to(torch.float8_e4m3fn)
    scale = torch.linspace(0.25, 2.0, sm * sn, device="cuda", dtype=torch.float32).reshape(sm, sn)

    actual = mod.weight_dequant(weight, scale, block_size=block_size).to(torch.float32)
    expected = _reference_dequant(weight, scale, block_m, block_n)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    bad_scale = torch.ones((sm + 1, sn), device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="scale shape mismatch"):
        mod.weight_dequant(weight, bad_scale, block_size=block_size)


@pytest.mark.parametrize("script_name", ["convert_cpu_weights.py", "convert_cpu_weights_ds4.py"])
@pytest.mark.parametrize("bad_block", [True, 0, 96, [64, 96]])
def test_weight_dequant_rejects_invalid_block_size(monkeypatch, script_name, bad_block):
    mod = _load_script(monkeypatch, script_name)
    weight = torch.zeros((64, 64), dtype=torch.float8_e4m3fn)
    scale = torch.ones((1, 1), dtype=torch.float32)
    with pytest.raises(ValueError, match="weight_block_size"):
        mod.weight_dequant(weight, scale, block_size=bad_block)


@pytest.mark.parametrize("script_name", ["convert_cpu_weights.py", "convert_cpu_weights_ds4.py"])
def test_weight_dequant_handles_empty_tensor(monkeypatch, script_name):
    mod = _load_script(monkeypatch, script_name)
    weight = torch.empty((0, 128), dtype=torch.float8_e4m3fn)
    scale = torch.empty((0, 2), dtype=torch.float32)
    out = mod.weight_dequant(weight, scale, block_size=[64, 64])
    assert out.shape == (0, 128)
    assert out.dtype == torch.get_default_dtype()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton FP8 dequant requires CUDA")
@pytest.mark.parametrize("script_name", ["convert_cpu_weights.py", "convert_cpu_weights_ds4.py"])
@pytest.mark.parametrize(
    ("hidden_size", "moe_intermediate_size", "block_size"),
    [
        (128, 128, [64, 64]),
        (128, 96, [64, 64]),
        (128, 96, [128, 64]),
        (128, 128, [64, 128]),
    ],
)
def test_online_quant_converter_fp8_batch_dequant(
    monkeypatch, tmp_path, script_name, hidden_size, moe_intermediate_size, block_size
):
    mod = _load_script(monkeypatch, script_name)
    torch.manual_seed(0)
    block_m, block_n = block_size
    num_experts = 2

    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    output_dir.mkdir()

    cfg = {
        "n_routed_experts": num_experts,
        "num_experts_per_tok": 1,
        "hidden_size": hidden_size,
        "moe_intermediate_size": moe_intermediate_size,
        "num_hidden_layers": 1,
        "quantization_config": {"quant_method": "fp8", "weight_block_size": block_size},
    }
    (input_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    proj_shapes = {
        "gate_proj": (moe_intermediate_size, hidden_size),
        "up_proj": (moe_intermediate_size, hidden_size),
        "down_proj": (hidden_size, moe_intermediate_size),
    }
    tensors = {}
    expected = {}
    for proj, (M, N) in proj_shapes.items():
        sm = (M + block_m - 1) // block_m
        sn = (N + block_n - 1) // block_n
        proj_refs = []
        for eid in range(num_experts):
            w = (torch.randn(M, N) * 2.0).to(torch.float8_e4m3fn)
            s = torch.linspace(0.25 + 0.1 * eid, 2.0 + 0.1 * eid, sm * sn, dtype=torch.float32).reshape(sm, sn)
            prefix = f"model.layers.0.mlp.experts.{eid}.{proj}"
            tensors[f"{prefix}.weight"] = w
            tensors[f"{prefix}.weight_scale_inv"] = s
            proj_refs.append(_reference_dequant(w, s, block_m, block_n).to(torch.bfloat16))
        expected[proj] = torch.stack(proj_refs, dim=0)
    save_file(tensors, str(input_dir / "model.safetensors"))

    captured = {}

    class _CaptureWrapper:
        def __init__(self, **kwargs):
            pass

        def load_weights_from_tensors(self, gate_proj, up_proj, down_proj, physical_to_logical_map):
            captured["gate_proj"] = gate_proj.clone()
            captured["up_proj"] = up_proj.clone()
            captured["down_proj"] = down_proj.clone()

    monkeypatch.setattr(mod, "KTMoEWrapper", _CaptureWrapper)

    model_config = mod.load_model_config(str(input_dir), input_type="fp8")
    converter = mod.OnlineQuantConverter(
        str(input_dir),
        str(output_dir),
        model_config,
        cpuinfer_threads=1,
        threadpool_count=1,
        input_type="fp8",
        merge_to_safetensor=False,
    )
    try:
        converter._convert_layer_experts(0, [0, 1])
    finally:
        converter.close()

    for proj, ref in expected.items():
        actual = captured[proj]
        assert actual.dtype == torch.bfloat16
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton FP8 dequant requires CUDA")
def test_online_quant_converter_ds4_v4_fp8_batch_dequant(monkeypatch, tmp_path):
    mod = _load_script(monkeypatch, "convert_cpu_weights_ds4.py")
    torch.manual_seed(0)
    hidden_size, moe_intermediate_size = 128, 96
    block_m, block_n = 128, 64
    num_experts = 2

    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    output_dir.mkdir()

    cfg = {
        "n_routed_experts": num_experts,
        "num_experts_per_tok": 1,
        "hidden_size": hidden_size,
        "moe_intermediate_size": moe_intermediate_size,
        "num_hidden_layers": 1,
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [block_m, block_n]},
    }
    (input_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    proj_map = {
        "gate_proj": ("w1", (moe_intermediate_size, hidden_size)),
        "up_proj": ("w3", (moe_intermediate_size, hidden_size)),
        "down_proj": ("w2", (hidden_size, moe_intermediate_size)),
    }
    tensors = {}
    expected = {}
    for proj, (v4_proj, (M, N)) in proj_map.items():
        sm = (M + block_m - 1) // block_m
        sn = (N + block_n - 1) // block_n
        proj_refs = []
        for eid in range(num_experts):
            w = (torch.randn(M, N) * 2.0).to(torch.float8_e4m3fn)
            s = torch.linspace(0.25 + 0.1 * eid, 2.0 + 0.1 * eid, sm * sn, dtype=torch.float32).reshape(sm, sn)
            prefix = f"layers.0.ffn.experts.{eid}.{v4_proj}"
            tensors[f"{prefix}.weight"] = w
            tensors[f"{prefix}.scale"] = s
            proj_refs.append(_reference_dequant(w, s, block_m, block_n).to(torch.bfloat16))
        expected[proj] = torch.stack(proj_refs, dim=0)
    save_file(tensors, str(input_dir / "model.safetensors"))

    captured = {}

    class _CaptureWrapper:
        def __init__(self, **kwargs):
            pass

        def load_weights_from_tensors(self, gate_proj, up_proj, down_proj, physical_to_logical_map):
            captured["gate_proj"] = gate_proj.clone()
            captured["up_proj"] = up_proj.clone()
            captured["down_proj"] = down_proj.clone()

    monkeypatch.setattr(mod, "KTMoEWrapper", _CaptureWrapper)

    model_config = mod.load_model_config(str(input_dir), input_type="fp8")
    converter = mod.OnlineQuantConverter(
        str(input_dir),
        str(output_dir),
        model_config,
        cpuinfer_threads=1,
        threadpool_count=1,
        input_type="fp8",
        merge_to_safetensor=False,
    )
    try:
        converter._convert_layer_experts(0, [0, 1])
    finally:
        converter.close()

    for proj, ref in expected.items():
        actual = captured[proj]
        assert actual.dtype == torch.bfloat16
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)
