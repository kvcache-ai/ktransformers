# SPDX-License-Identifier: Apache-2.0
"""CPU-only regression tests for native Ascend graph callback launch and ownership."""

import gc
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import weakref

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="default")


class _FakeNpuHiddenStates:
    """Minimal hidden_states stub with device.type == 'npu' for CPU-only tests."""

    def __init__(self, batch_size: int, hidden_size: int, dtype: torch.dtype = torch.bfloat16):
        self._tensor = torch.empty((batch_size, hidden_size), dtype=dtype)
        self.device = SimpleNamespace(type="npu")
        self.shape = self._tensor.shape

    def numel(self) -> int:
        return self._tensor.numel()

    def view(self, *shape):
        return self._tensor.view(*shape)


@pytest.fixture
def experts_module(monkeypatch):
    path = Path(__file__).parents[2] / "python/experts_base.py"
    spec = importlib.util.spec_from_file_location("kt_kernel._test_ascend_cb_experts_base", path)
    module = importlib.util.module_from_spec(spec)
    fake_package = ModuleType("kt_kernel")
    # experts_base imports kt_kernel.accel, which is pure Python: let the stub load it from the source tree.
    fake_package.__path__ = [str(path.parent)]
    fake_package.kt_kernel_ext = SimpleNamespace()
    with monkeypatch.context() as imports:
        imports.setitem(sys.modules, "kt_kernel", fake_package)
        # Load kt_kernel.accel against the stub, and afterwards put back what was there before (or nothing).
        imports.setitem(sys.modules, "kt_kernel.accel", None)
        del sys.modules["kt_kernel.accel"]
        spec.loader.exec_module(module)

    for name in ("zeros", "full"):
        original = getattr(torch, name)

        def cpu_factory(*args, _original=original, **kwargs):
            kwargs.pop("pin_memory", None)
            return _original(*args, **kwargs)

        monkeypatch.setattr(torch, name, cpu_factory)

    cls = module.KExpertsCPUBuffer
    monkeypatch.setattr(cls, "capture_bs", [])
    monkeypatch.setattr(cls, "capture_buffers", {})
    monkeypatch.setattr(cls, "temp_bs", 0)
    monkeypatch.setattr(cls, "temp_buffer", ())
    monkeypatch.setattr(cls, "_qlen_cache", {}, raising=False)
    monkeypatch.setattr(module.BaseMoEWrapper, "_layer_has_pending_deferred", {})
    return module


def _make_wrapper(module, *, layer_idx=3, topk=6, chunked_prefill_size=16, max_deferred=0, launch_fn=None):
    class _DummyWrapper(module.BaseMoEWrapper):
        def load_weights(self, physical_to_logical_map_cpu):
            pass

        def load_weights_from_tensors(self, *args, **kwargs):
            pass

    wrapper = object.__new__(_DummyWrapper)
    wrapper.layer_idx = layer_idx
    wrapper.num_experts_per_tok = topk
    wrapper.chunked_prefill_size = chunked_prefill_size
    wrapper.max_deferred_experts_per_token = max_deferred
    wrapper.moe = SimpleNamespace() if launch_fn is None else SimpleNamespace(launch_ascend_graph_forward=launch_fn)
    return wrapper


def test_direct_ascend_callback_falls_back_when_unsupported(experts_module):
    calls = []

    def record_launch(*args):
        calls.append(args)

    owners = []
    # 1. Non-NPU hidden states
    wrapper = _make_wrapper(experts_module, launch_fn=record_launch)
    assert not wrapper.launch_pinned_forward_direct_ascend(torch.empty((1, 16), dtype=torch.bfloat16), 11, owners)
    assert calls == [] and owners == []

    # 2. Missing native binding on older KT builds
    wrapper_no_native = _make_wrapper(experts_module, launch_fn=None)
    assert not wrapper_no_native.launch_pinned_forward_direct_ascend(_FakeNpuHiddenStates(1, 16), 11, owners)
    assert owners == []

    # 3. Deferred experts configured on current layer
    wrapper_deferred = _make_wrapper(experts_module, max_deferred=2, launch_fn=record_launch)
    assert not wrapper_deferred.launch_pinned_forward_direct_ascend(_FakeNpuHiddenStates(1, 16), 11, owners)
    assert calls == [] and owners == []

    # 4. Pending deferred experts from previous layer
    experts_module.BaseMoEWrapper._layer_has_pending_deferred[2] = True
    assert not wrapper.launch_pinned_forward_direct_ascend(_FakeNpuHiddenStates(1, 16), 11, owners)
    assert calls == [] and owners == []


def test_direct_ascend_callback_rejects_qlen_over_chunked_prefill_size(experts_module):
    wrapper = _make_wrapper(experts_module, chunked_prefill_size=4, launch_fn=lambda *args: None)
    with pytest.raises(ValueError, match="exceeds chunked_prefill_size"):
        wrapper.launch_pinned_forward_direct_ascend(_FakeNpuHiddenStates(8, 16), 11, [])


def test_direct_ascend_callback_passes_slot_pointers_and_retains_owners(experts_module):
    recorded = []

    def fake_launch(
        stream_handle,
        qlen_ptr,
        k,
        ids_ptr,
        weights_ptr,
        input_ptr,
        output_ptr,
        callback_owners,
        buffer_owners,
    ):
        recorded.append((stream_handle, qlen_ptr, k, ids_ptr, weights_ptr, input_ptr, output_ptr))
        callback_owners.append((object(), buffer_owners))

    wrapper = _make_wrapper(experts_module, layer_idx=5, topk=6, chunked_prefill_size=16, launch_fn=fake_launch)
    experts_module.BaseMoEWrapper._layer_has_pending_deferred[5] = True
    owners = []
    hidden = _FakeNpuHiddenStates(2, 32)

    assert wrapper.launch_pinned_forward_direct_ascend(hidden, 0x1234, owners) is True
    assert experts_module.BaseMoEWrapper._layer_has_pending_deferred[5] is False

    buffers = experts_module.KExpertsCPUBuffer.get_buffer(hidden.view(-1, 32), 6)
    slot = 5 % experts_module.KExpertsCPUBuffer.buffer_depth
    input_slot = buffers[0][slot]
    ids_slot = buffers[1][slot]
    weights_slot = buffers[3][slot]
    output_slot = buffers[4][slot]
    bsz_slot = buffers[5][slot]

    assert recorded == [
        (
            0x1234,
            bsz_slot.data_ptr(),
            6,
            ids_slot.data_ptr(),
            weights_slot.data_ptr(),
            input_slot.data_ptr(),
            output_slot.data_ptr(),
        )
    ]
    assert len(owners) == 1
    _capsule, retained_buffers = owners[0]
    assert retained_buffers == (bsz_slot, ids_slot, weights_slot, input_slot, output_slot, wrapper)

    # Replacing the temporary CPU buffer shape must not free pinned slots owned by the graph.
    output_ref = weakref.ref(output_slot)
    del buffers, input_slot, ids_slot, weights_slot, output_slot, bsz_slot, retained_buffers
    experts_module.KExpertsCPUBuffer.get_buffer(torch.empty((4, 32), dtype=torch.bfloat16), 6)
    gc.collect()
    assert output_ref() is not None

    # Retiring the graph owner list releases the superseded slot tensor.
    owners.clear()
    gc.collect()
    assert output_ref() is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
