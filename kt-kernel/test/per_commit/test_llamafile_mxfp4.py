"""Check GGUF MXFP4 nibble order and block scaling through the CPU MoE entry point."""

import sys
from pathlib import Path

import pytest
import torch
from kt_kernel import kt_kernel_ext

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="default")


@pytest.mark.parametrize("down_exponent_offset", [0, 125])
def test_llamafile_mxfp4_single_token(down_exponent_offset):
    if not hasattr(kt_kernel_ext.moe, "MOE"):
        pytest.skip("requires the Llamafile backend")

    dim = 256
    generator = torch.Generator().manual_seed(118)
    values = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
    packed = []
    reference = []
    for projection in range(3):
        codes = torch.randint(16, (dim, dim // 32, 32), generator=generator, dtype=torch.uint8)
        exponents = torch.randint(121, 124, (dim, dim // 32, 1), generator=generator, dtype=torch.uint8)
        if projection == 2:
            # A large weight scale times the unscaled integer dot can overflow.
            exponents += down_exponent_offset
        # The high nibble is 16 input channels after the low nibble in a GGUF block.
        packed.append(torch.cat([exponents, codes[..., :16] | (codes[..., 16:] << 4)], dim=-1))
        reference.append(torch.ldexp(values[codes.long()], exponents.int() - 127).reshape(dim, dim))

    workers = kt_kernel_ext.WorkerPoolConfig()
    workers.subpool_count = 1
    workers.subpool_numa_map = [0]
    workers.subpool_thread_count = [2]
    cpu = kt_kernel_ext.CPUInfer(workers)
    gpu_mask = torch.zeros(1, dtype=torch.bool)
    config = kt_kernel_ext.moe.MOEConfig(1, 1, dim, dim, gpu_mask.data_ptr())
    config.pool = cpu.backend_
    config.m_block = 32
    config.group_min_len = 10
    config.max_len = config.group_max_len = 1
    config.hidden_type = kt_kernel_ext.kvcache.ggml_type.BF16
    config.gate_type = config.up_type = config.down_type = 39  # GGML_TYPE_MXFP4
    config.gate_proj, config.up_proj, config.down_proj = [w.data_ptr() for w in packed]
    moe = kt_kernel_ext.moe.MOE(config)
    expert = torch.zeros(1, dtype=torch.int64)
    cpu.submit(moe.load_weights_task(expert.data_ptr()))
    cpu.sync()
    x = (torch.randn(dim, generator=generator) * 0.25).bfloat16()
    out = torch.empty_like(x)
    prob = torch.ones(1)
    batch_size = torch.ones(1, dtype=torch.int32)
    cpu.submit(
        moe.forward_task(
            batch_size.data_ptr(), 1, expert.data_ptr(), prob.data_ptr(), x.data_ptr(), out.data_ptr(), False
        )
    )
    cpu.sync()

    gate, up, down = reference
    expected = down @ (torch.nn.functional.silu(gate @ x.float()) * (up @ x.float()))
    # Activations are quantized to Q8_0 before each projection.
    relative_error = (out.double() - expected.double()).norm() / expected.double().norm()
    assert relative_error < 0.03


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
