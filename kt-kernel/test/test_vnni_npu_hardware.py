"""Opt-in: KT_TEST_VNNI_NPU=1 or KT_TEST_XMX_NPU=1, Intel NPU idle and busy-time counter readable."""

import os
from pathlib import Path

import pytest


@pytest.mark.skipif(os.getenv("KT_TEST_VNNI_NPU") != "1", reason="requires VNNI and an Intel NPU")
def test_hot_experts_change_across_chunks_and_fallback():
    _check_hot_experts(xmx=False)


@pytest.mark.skipif(os.getenv("KT_TEST_XMX_NPU") != "1", reason="requires XMX and an Intel NPU")
@pytest.mark.parametrize("cpu_experts", [False, True])
def test_xmx_hot_experts_change_across_chunks_and_fallback(monkeypatch, cpu_experts):
    monkeypatch.setenv("KT_SYCL_XMX_PROFILE", "panther-lake")
    monkeypatch.setenv("KT_SYCL_XMX_GRAPH", "0")
    monkeypatch.setenv("KT_SYCL_NPU_PREFILL", "hot")
    monkeypatch.setenv("KT_SYCL_XMX_VNNI_PREFILL", "1" if cpu_experts else "0")
    _check_hot_experts(xmx=True)


def _check_hot_experts(xmx):
    import torch
    from kt_kernel import kt_kernel_ext as ext

    counter = Path("/sys/class/accel/accel0/device/npu_busy_time_us")
    pool = ext.CPUInfer(8)
    mask = torch.arange(256) < 8
    config = ext.moe.MOEConfig(256, 8, 2048, 512, mask.data_ptr())
    config.pool = pool.backend_
    config.layer_idx = 16
    config.max_len = 2048
    config.quant_config.bits = 4
    config.quant_config.group_size = 128
    config.quant_config.zero_point = False
    rng = torch.Generator().manual_seed(123)
    # Share source tensors across cold experts. Each selected expert must
    # still see distinct weights even when request slots are reused.
    sources = []
    for name, k, n in (("gate", 2048, 512), ("up", 2048, 512), ("down", 512, 2048)):
        q = torch.randint(-(2**31), 2**31, (31, k // 8, n), generator=rng, dtype=torch.int32)
        s = torch.rand(31, k // 128, n, generator=rng) * 0.003 + 0.002
        sources.extend((q, s))
        setattr(config, name + "_projs", [[q[i % 31].data_ptr() for i in range(256)]])
        setattr(config, name + "_scales", [[s[i % 31].data_ptr() for i in range(256)]])

    cls = ext.moe.SYCLXMXGPTQInt4_MOE if xmx else ext.moe.AVXVNNI256GPTQInt4Packed_MOE
    base, hot = cls(config), cls(config)
    hot.enable_hot_npu_prefill()
    for moe in (base, hot):
        pool.submit(moe.load_weights_task())
        pool.sync()
    with pytest.raises(ValueError, match="before loading weights"):
        hot.enable_hot_npu_prefill()
    del sources, q, s
    x = torch.randn(2048, 2048, generator=rng, dtype=torch.bfloat16)
    w = torch.full((2048, 8), 0.125)
    routes = torch.arange(2048 * 8).reshape(2048, 8)

    def check(ids, expect_npu, exact=False, small=False):
        qlen = torch.tensor([len(ids)], dtype=torch.int32)
        original_ids = ids.clone()
        outputs = []
        for moe in (base, hot):
            out = torch.empty_like(x[: len(ids)])
            before = int(counter.read_text())
            pool.submit(
                moe.forward_task(qlen.data_ptr(), 8, ids.data_ptr(), w.data_ptr(), x.data_ptr(), out.data_ptr(), False)
            )
            pool.sync()
            assert (int(counter.read_text()) > before) == (moe is hot and expect_npu)
            assert torch.equal(ids, original_ids)
            assert out.isfinite().all()
            outputs.append(out)
        a, b = outputs
        if exact:
            assert torch.equal(a, b)
        else:
            rel = (a.float() - b.float()).norm() / a.float().norm()
            if small:
                assert rel < 0.005
            else:
                assert 0 < rel < 0.05

    # More eligible experts than slots, with two different capacity buckets.
    ids = torch.where(routes < 8192, routes % 10, 10 + routes % 28) + 8
    check(ids, True)
    check(ids + 73, True)
    # A retry after an in-place merge would read partially overwritten
    # input. Native callers using a single buffer must stay local.
    qlen = torch.tensor([2048], dtype=torch.int32)
    original = x.clone()
    reference = torch.empty_like(x)
    before = int(counter.read_text())
    for moe, dst in ((base, reference), (hot, original)):
        pool.submit(
            moe.forward_task(
                qlen.data_ptr(), 8, ids.data_ptr(), w.data_ptr(), original.data_ptr(), dst.data_ptr(), False
            )
        )
        pool.sync()
    assert torch.equal(original, reference)
    # Different base pointers can still share almost all of their storage.
    # In both directions a partial merge would corrupt a full local retry.
    storage = torch.empty((2049, 2048), dtype=x.dtype)
    for src, dst in ((storage[:-1], storage[1:]), (storage[1:], storage[:-1])):
        src.copy_(x)
        pool.submit(
            hot.forward_task(qlen.data_ptr(), 8, ids.data_ptr(), w.data_ptr(), src.data_ptr(), dst.data_ptr(), False)
        )
        pool.sync()
        assert torch.equal(dst, reference)
    assert int(counter.read_text()) == before
    if xmx:
        # With 159 rows per expert the XMX offload threshold is not met.
        check(torch.where(routes < 160 * 64, routes % 64 + 8, -1), True)
        check(torch.where(routes < 159 * 64, routes % 64 + 8, -1), False, exact=True)
    else:
        # All 128 experts have exactly 128 rows. Force one capacity bucket
        # to fill; never alias output slots when more experts are eligible.
        check(routes % 128 + 8, True)
        # 96 rows per expert is the lower threshold in balanced mode.
        check(torch.where(routes < 96 * 64, routes % 64 + 8, -1), True)
        check(torch.where(routes < 95 * 64, routes % 64 + 8, -1), False, exact=True)
    if xmx:
        # Fill all 48 slots on the three-way path: six 512-row and
        # four 256-row NPU requests, plus 38 distinct 40-row CPU jobs.
        full = routes % 100 + 80
        full[:, 0] = torch.arange(2048) // 512 + 8
        full[:1024, 1] = torch.arange(1024) // 512 + 12
        full[1024:, 1] = torch.arange(1024) // 256 + 14
        full[: 38 * 40, 2] = torch.arange(38 * 40) // 40 + 18
        check(full, True)
        # Reserve the hot routes for NPU with zero contribution. The
        # remaining experts cover partial 4-row tiles and the CPU cutoff.
        sparse = torch.full_like(routes, -1)
        sparse[:, :2] = torch.tensor([8, 9])
        w[:, :2] = 0
        for length, cutoff in ((2048, 64), (1024, 48)):
            for count in (cutoff, cutoff - 1, 17, cutoff + 1):
                sparse[:, 2:] = -1
                # Exercise both full and partial tiles. A second
                # route column keeps the test within the chunk length.
                for i in range(32):
                    first = (i % 16) * count
                    sparse[first : first + count, 2 + i // 16] = 10 + i
                check(sparse[:length], True, exact=(count > cutoff), small=True)
        w[:, :2] = 0.125
    # Exercise shorter chunks and stale route/slot reuse after a long one.
    for n in (512, 1024, 512):
        offload = not xmx or n == 1024
        check(ids[:n], offload, exact=not offload)
        check(routes[:n] % 248 + 8, False, exact=True)
    if xmx:
        check(torch.where(routes[:1024] < 96 * 64, routes[:1024] % 64 + 8, -1), True)
        check(torch.where(routes[:1024] < 95 * 64, routes[:1024] % 64 + 8, -1), False, exact=True)
        check(ids[:1023], False, exact=True)
        check(ids[:1025], False, exact=True)
    check(ids[:511], False, exact=True)
    check(ids[:1], False, exact=True)
    check(ids[:2047], False, exact=True)
    check(routes % 248 + 8, False, exact=True)
    if xmx and os.getenv("KT_TEST_XMX_CUDA_GRAPH") == "1":
        _check_cuda_replay(pool, hot, x, ids, w, lambda: check(ids, True), counter)
    # Overflow FP16 staging; reject the non-finite NPU output and retry
    # the original routes locally. The shared pool then stays disabled.
    x[0].fill_(1e6)
    check(ids, True, exact=True)
    check(ids, False, exact=True)


def _check_cuda_replay(pool, hot, x, ids, w, prefill, counter):
    """Capture the single-row DMA and KT host callbacks, not the NPU prefill."""
    import torch

    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    qlen = torch.tensor([1], dtype=torch.int32)
    src = [t[:1].cuda() for t in (x, ids, w)]
    host = [torch.empty_like(t, device="cpu", pin_memory=True) for t in src]
    out = torch.empty_like(host[0], pin_memory=True)
    result = torch.empty_like(src[0])

    def task(inputs, output):
        hidden, routes, weights = inputs
        return hot.forward_task(
            qlen.data_ptr(), 8, routes.data_ptr(), weights.data_ptr(), hidden.data_ptr(), output.data_ptr(), False
        )

    def launch():
        for dst, buf in zip(host, src):
            dst.copy_(buf, non_blocking=True)
        pool.submit_with_cuda_stream(stream.cuda_stream, task(host, out))
        pool.sync_with_cuda_stream(stream.cuda_stream)
        result.copy_(out, non_blocking=True)

    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        launch()
    stream.synchronize()
    with torch.cuda.graph(graph, stream=stream):
        launch()

    for i in range(64):
        if i == 32:
            prefill()
        inputs = (x[i : i + 1], ids[:1] + i, w[:1] * (1 + i / 64))
        expected = torch.empty_like(inputs[0])
        pool.submit(task(inputs, expected))
        pool.sync()
        before = int(counter.read_text())
        for buf, value in zip(src, inputs):
            buf.copy_(value)
        graph.replay()
        assert torch.equal(result.cpu(), expected)
        assert int(counter.read_text()) == before
