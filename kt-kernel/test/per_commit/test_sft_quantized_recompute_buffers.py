#!/usr/bin/env python
"""Exercise native INT8 and MXFP4 LoRA recompute with mixed-format arena growth."""

import os
import subprocess
import sys

import pytest
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
for _path in (_HERE, os.path.dirname(_HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import test_sft_bf16_recompute_buffers as bf16
from mxfp4_sft_reference import pack_e2m1_codes, ue8m0_to_bf16
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=90, suite="default")

ext = bf16.ext
INTERMEDIATE = 384
CLASSES = {
    "bf16": "AMXBF16_SFT_MOE",
    "int8": "AMXInt8_SFT_MOE",
    "mxfp4": "MXFP4_SFT_MOE",
    "skip_lora": "AMXInt8_SFT_MOE_SkipLoRA",
}


def _layer(cpu, backend, *, shared, rank, top_k, dropout, layer, max_len):
    generator = torch.Generator().manual_seed(1729 + layer)
    e, h, i = bf16.E, bf16.H, INTERMEDIATE
    mapping = torch.arange(e, dtype=torch.int64)
    config = ext.moe.MOESFTConfig(e, top_k, h, i)
    config.max_len = max_len
    config.max_cache_depth = 1
    config.layer_idx = layer
    config.lora_rank = rank
    config.lora_alpha = 2.0 * rank
    config.lora_dropout = dropout
    config.authoritative_optimizer_grads = shared
    config.share_backward_bb = True
    config.share_cache_pool = shared
    config.physical_to_logical_map = mapping.data_ptr()
    config.pool = cpu.backend_

    frozen = {}
    if backend == "mxfp4":
        config.quant_config.bits = 4
        config.quant_config.group_size = 32
        config.swiglu_limit = 7.0
    for name, n, k in (("gate", i, h), ("up", i, h), ("down", h, i)):
        if backend == "mxfp4":
            codes = torch.randint(16, (e, n, k), generator=generator)
            frozen[name + "_proj"] = pack_e2m1_codes(codes).contiguous()
            scales = torch.randint(119, 123, (e, n, k // 32), dtype=torch.uint8, generator=generator)
            frozen[name + "_scale"] = ue8m0_to_bf16(scales).contiguous()
        else:
            frozen[name + "_proj"] = bf16._random((e, n, k), generator)
    shapes = ((e, rank, h), (e, i, rank), (e, rank, h), (e, i, rank), (e, rank, i), (e, h, rank))
    weights = {**frozen, **{name: bf16._random(shape, generator) for name, shape in zip(bf16.NAMES, shapes)}}
    for name, tensor in weights.items():
        setattr(config, name, tensor.data_ptr())
    moe = getattr(ext.moe, CLASSES[backend])(config)
    moe.load_weights()
    sentinel = 7.0 if shared and backend != "skip_lora" else 0.0
    grads = {name: torch.full_like(weights[name], sentinel) for name in bf16.NAMES}
    return moe, weights, grads, mapping


def _run(backends, case, *, warmup=False, no_save_after=None):
    tp, threads, top_k, rank, ga, dropout = case
    torch.set_num_threads(1)
    worker = ext.WorkerPoolConfig()
    worker.subpool_count = tp
    worker.subpool_numa_map = [0] * tp
    worker.subpool_thread_count = [threads] * tp
    cpu = ext.CPUInfer(worker)

    shapes = ((1, 32), (193, 224), (33, 64))[: len(backends)]
    records = [{}, {}]
    rounding_tolerance = {}
    for shared, record in zip((False, True), records):
        layers = [
            _layer(cpu, backend, shared=shared, rank=rank, top_k=top_k, dropout=dropout, layer=i, max_len=max_len)
            for i, (backend, (_, max_len)) in enumerate(zip(backends, shapes))
        ]
        frozen = [
            {name: value.view(torch.uint8).clone() for name, value in layer[1].items() if name not in bf16.NAMES}
            for layer in layers
        ]
        if warmup:
            for layer in layers:
                layer[0].warm_up()
        for micro in range(ga):
            batches = [
                bf16._batch(n, top_k, 1000 + micro * 7 + i, skewed=micro % 2 == 0) for i, (n, _) in enumerate(shapes)
            ]
            for i, layer in enumerate(layers):
                record[f"m{micro}.l{i}.initial"] = bf16._forward(layer, batches[i], top_k, False)
            for i in reversed(range(len(layers))):
                record[f"m{micro}.l{i}.forward"] = bf16._forward(layers[i], batches[i], top_k, True)
                if no_save_after is not None and i in no_save_after:
                    j = no_save_after[i]
                    batch = bf16._batch(shapes[j][0], top_k, 2000 + micro * 7 + i, skewed=False)
                    record[f"m{micro}.l{i}.interleaved"] = bf16._forward(layers[j], batch, top_k, False)
                if not shared:
                    for grad in layers[i][2].values():
                        grad.zero_()
                grads = bf16._backward(layers[i], batches[i], micro > 0, ga)
                for name, value in grads.items():
                    key = f"m{micro}.l{i}.{name}"
                    if not shared and micro > 0 and name in bf16.NAMES:
                        # Legacy backward emits a rounded microbatch gradient. Bound the
                        # rounding error before addition so cancellation stays covered.
                        prior = f"m{micro - 1}.l{i}.{name}"
                        previous = record[prior].float()
                        update = value.float()
                        eps = torch.finfo(torch.bfloat16).eps
                        rounding_tolerance[key] = rounding_tolerance.get(prior, 1e-5) + 2 * eps * (
                            previous.abs() + update.abs()
                        )
                        value = (previous + update).bfloat16()
                    record[key] = value
        for backend, layer, before in zip(backends, layers, frozen):
            for name, snapshot in before.items():
                assert torch.equal(layer[1][name].view(torch.uint8), snapshot), name
            for name, grad in layer[2].items():
                assert bool(torch.count_nonzero(grad)) == (backend != "skip_lora"), name

    for key, value in records[1].items():
        reference = records[0][key]
        if key in rounding_tolerance:
            error = (value.float() - reference.float()).abs()
            assert torch.all(error <= rounding_tolerance[key]), f"{key}: max error {error.max().item()}"
        else:
            bf16._check({key: value}, {key: reference}, exact=tp == threads == 1)
    return records[1]


def _require_native():
    if ext is None or not all(hasattr(ext.moe, name) for name in CLASSES.values()):
        pytest.skip("Native INT8 and MXFP4 SFT kernels unavailable")


@pytest.mark.cpu
@pytest.mark.parametrize("backend", ("int8", "mxfp4"))
@pytest.mark.parametrize("case", ((1, 1, 2, 8, 1, 0.0), (2, 4, 5, 16, 3, 0.1)))
def test_quantized_recompute_parity(backend, case):
    _require_native()
    _run((backend,) * 3, case, warmup=True)


@pytest.mark.cpu
@pytest.mark.parametrize("backend", ("int8", "mxfp4"))
def test_quantized_recompute_cache_survives_no_save(backend):
    _require_native()
    # Interleave a different input on the same layer and a larger, shared-pool BF16 layer.
    _run((backend, "bf16", backend), (1, 1, 2, 8, 1, 0.1), no_save_after={0: 1, 2: 2})


def _run_with_pool_log(backends, tmp_path):
    log = tmp_path / "pools.log"
    env = {**os.environ, "SFT_POOL_LOG": "1", "SFT_POOL_LOG_FILE": str(log)}
    subprocess.run([sys.executable, __file__, *backends], env=env, check=True, timeout=120)
    return [line.split("|") for line in log.read_text().splitlines()]


@pytest.mark.cpu
def test_int8_skip_lora(tmp_path):
    _require_native()
    entries = _run_with_pool_log(("skip_lora",), tmp_path)
    assert any(entry[0].strip() == "fwd_enter" for entry in entries)
    assert all(entry[0].strip() != "recompute_work" for entry in entries)


@pytest.mark.cpu
@pytest.mark.parametrize("backend", ("int8", "mxfp4"))
@pytest.mark.parametrize("bf16_first", (False, True))
def test_quantized_recompute_growth(backend, bf16_first, tmp_path):
    _require_native()
    backends = ("bf16", backend, "bf16") if bf16_first else (backend, "bf16", backend)
    entries = [entry for entry in _run_with_pool_log(backends, tmp_path) if entry[0].strip() == "recompute_work"]
    assert {entry[1].strip() for entry in entries} == {"L00", "L01", "L02"}
    # The last visit to the small layer borrows the arenas grown by the large layer.
    first, largest, revisited = [
        dict(field.split("=") for field in entry[-1].split()) for entry in (entries[0], entries[1], entries[-1])
    ]
    assert revisited == largest
    assert int(largest["a_bytes"]) > int(first["a_bytes"])
    assert int(largest["c_bytes"]) > int(first["c_bytes"])
    assert entries[-1][1].strip() == "L00"


if __name__ == "__main__":
    if sys.argv[1:] == ["skip_lora"]:
        _run(("skip_lora",), (1, 1, 2, 8, 1, 0.1), warmup=True)
    elif len(sys.argv) > 1:
        _run(tuple(sys.argv[1:]), (1, 1, 3, 8, 2, 0.0))
    else:
        sys.exit(pytest.main([__file__]))
