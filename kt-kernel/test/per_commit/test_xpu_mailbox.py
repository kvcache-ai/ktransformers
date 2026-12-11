#!/usr/bin/env python
# coding=utf-8
"""GPU-initiated CPU expert hand-off for Intel XPU (kt_kernel.kt_xpu_mailbox).

A dispatch kernel writes a layer's tokens and routing into a mailbox, a CPU proxy thread runs the layer's CPU
experts through MOE.forward_entry(), and a combine kernel waits for the answer and adds it to the GPU output. The
test checks, for both placements of the completion word (KT_XPU_MAILBOX_DONE=device|host):

* every round trip returns exactly the output of a direct kt-kernel forward on the same inputs;
* the exchange records into an XPU graph and stays correct over many replays with changing inputs;
* no wait timed out and no CPU step failed.

Requires an XPU build of the extension with the mailbox module (icpx), an Intel GPU and an AMX CPU.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_xpu_ci

register_xpu_ci(est_time=120, suite="default")

_SKIP = None
try:
    import torch
    import kt_kernel

    kt_kernel_ext = kt_kernel.kt_kernel_ext
    from kt_kernel import kt_xpu_mailbox  # noqa: E402

    if not (getattr(torch, "xpu", None) and torch.xpu.is_available()):
        _SKIP = "no Intel GPU visible to torch"
    elif not hasattr(kt_kernel_ext.moe, "AMXBF16_MOE"):
        _SKIP = "kt_kernel built without AMX BF16"
except Exception as e:  # noqa: BLE001
    _SKIP = f"kt_xpu_mailbox unavailable: {type(e).__name__}: {e}"

pytestmark = pytest.mark.skipif(_SKIP is not None, reason=_SKIP or "")

E, K, H, I = 16, 4, 1024, 768


class _Layer:
    """A small BF16 MoE layer on the CPU with seeded random weights."""

    def __init__(self, seed):
        g = torch.Generator().manual_seed(seed)
        self.gate = (torch.randn((E, I, H), generator=g) / 10).to(torch.bfloat16).contiguous()
        self.up = (torch.randn((E, I, H), generator=g) / 10).to(torch.bfloat16).contiguous()
        self.down = (torch.randn((E, H, I), generator=g) / 10).to(torch.bfloat16).contiguous()
        self.cpu = kt_kernel_ext.CPUInfer(32)
        cfg = kt_kernel_ext.moe.MOEConfig(E, K, H, I, 0)
        cfg.max_len = 16
        cfg.gate_proj, cfg.up_proj, cfg.down_proj = self.gate.data_ptr(), self.up.data_ptr(), self.down.data_ptr()
        cfg.gate_scale = cfg.up_scale = cfg.down_scale = 0
        cfg.pool = self.cpu.backend_
        self.moe = kt_kernel_ext.moe.AMXBF16_MOE(cfg)
        p2l = torch.arange(E, dtype=torch.int64)
        self.cpu.submit(self.moe.load_weights_task(p2l.data_ptr()))
        self.cpu.sync()

    def direct(self, x, ids, w):
        """Reference: kt-kernel's own forward on host copies of the inputs."""
        q = x.shape[0]
        xc, ic, wc = x.cpu().contiguous(), ids.cpu().to(torch.int64).contiguous(), w.cpu().contiguous()
        y = torch.empty((q, H), dtype=torch.bfloat16)
        bsz = torch.tensor([q], dtype=torch.int32)
        self.cpu.submit(
            self.moe.forward_task(bsz.data_ptr(), K, ic.data_ptr(), wc.data_ptr(), xc.data_ptr(), y.data_ptr(), False)
        )
        self.cpu.sync()
        return y


def _inputs(g, q, dev):
    x = (torch.randn((q, H), generator=g) / 100).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(q)])
    w = torch.softmax(torch.rand((q, K), generator=g), dim=-1)
    return x.to(dev), ids.to(dev), w.to(dev)


@pytest.fixture(params=["device", "host"])
def mailbox(request, monkeypatch):
    # The placement is read when a mailbox is created; a new shape forces a new mailbox per placement.
    monkeypatch.setenv("KT_XPU_MAILBOX_DONE", request.param)
    dev = torch.device("xpu", 0)
    max_tokens = 8 if request.param == "device" else 9
    box = kt_xpu_mailbox.create(torch.xpu.current_stream(dev).sycl_queue, max_tokens, H, K)
    layer = _Layer(seed=1 if request.param == "device" else 2)
    kt_xpu_mailbox.register_layer(box, 0, *layer.moe.forward_entry())
    yield box, layer, dev, request.param


def _round_trip(box, layer_id, x, ids, w, y, queue, max_polls=4_000_000):
    kt_xpu_mailbox.dispatch(
        queue, box, layer_id, x.data_ptr(), ids.data_ptr(), 8 * ids.element_size(), w.data_ptr(), x.shape[0]
    )
    kt_xpu_mailbox.combine(queue, box, y.data_ptr(), x.shape[0], max_polls)


@pytest.mark.xpu
def test_round_trips_match_direct_forward(mailbox):
    box, layer, dev, where = mailbox
    stats = kt_xpu_mailbox.stats(box)
    assert stats["done_on_device"] == (1 if where == "device" else 0)
    g = torch.Generator().manual_seed(7)
    q_ = torch.xpu.current_stream(dev).sycl_queue
    for it in range(40):
        q = 1 + it % 4
        x, ids, w = _inputs(g, q, dev)
        y = torch.zeros((q, H), dtype=torch.bfloat16, device=dev)
        _round_trip(box, 0, x, ids, w, y, q_)
        torch.xpu.synchronize()
        want = layer.direct(x, ids, w)
        assert torch.equal(y.cpu().view(torch.int16), want.view(torch.int16)), f"round trip {it} (q={q}) differs"
    st = kt_xpu_mailbox.stats(box)
    assert st["timeouts"] == 0 and st["errors"] == 0, st


@pytest.mark.xpu
def test_round_trips_record_into_a_graph(mailbox):
    box, layer, dev, _ = mailbox
    g = torch.Generator().manual_seed(11)
    q = 2
    x, ids, w = _inputs(g, q, dev)
    y = torch.zeros((q, H), dtype=torch.bfloat16, device=dev)
    filler = torch.randn((H, H), device=dev, dtype=torch.bfloat16) / 100
    side = torch.empty((q, H), device=dev, dtype=torch.bfloat16)
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        gq = torch.xpu.current_stream(dev).sycl_queue
        y.zero_()
        _round_trip(box, 0, x, ids, w, y, gq)
        side.copy_(x @ filler)  # GPU work recorded between round trips
    torch.xpu.synchronize()
    served0 = kt_xpu_mailbox.stats(box)["served"]
    replays = 30
    for r in range(replays):
        nx, nids, nw = _inputs(g, q, dev)
        x.copy_(nx)
        ids.copy_(nids)
        w.copy_(nw)
        graph.replay()
        torch.xpu.synchronize()
        want = layer.direct(x, ids, w)
        assert torch.equal(y.cpu().view(torch.int16), want.view(torch.int16)), f"replay {r} differs"
    st = kt_xpu_mailbox.stats(box)
    assert st["served"] - served0 == replays, st
    assert st["timeouts"] == 0 and st["errors"] == 0, st


if __name__ == "__main__":
    if _SKIP:
        print(f"SKIP: {_SKIP}")
        sys.exit(0)
    sys.exit(pytest.main([__file__, "-q"]))
