#!/usr/bin/env python
# coding=utf-8
"""Intel XPU stream-bridge tests for KT-Kernel.

Exercises ``CPUInfer.submit_with_cuda_stream`` / ``sync_with_cuda_stream`` on a torch XPU stream, which
``cpu_backend/xpu_stream_bridge.cpp`` implements on top of SYCL / Level Zero:

* ``KT_XPU_BRIDGE`` / ``KT_XPU_BRIDGE_EVENTS`` parsing, caching, and re-reading after shutdown;
* the two ordering edges of {D2H copy -> CPU MoE -> H2D copy} against a torch reference, each
  isolated so that neither passes by timing coincidence (see ``_MoeUnderTest.stage_and_run``);
* Level Zero event-ring wrap-around, with the smallest legal ring and no host synchronisation;
* the ``allow_n_pending`` drain the deferred-expert path in ``experts_base.submit_forward`` uses;
* asynchrony -- a bridge that ran the CPU task inline would satisfy every correctness check here;
* exactly one worker thread per ``sycl::queue`` in ``l0`` mode, none in ``host_task`` mode and none
  under XPUGraph capture, and none left behind by ``shutdown_xpu_stream_bridge()``;
* XPU graph capture / replay in either mode, then eager rounds between replays after a restart in l0 mode, and
  the l0 path kept after a refused capture;
* ``kt_kernel.current_stream_handle("xpu")`` against real ``torch.xpu`` streams;
* a failed CPU task raised by ``kt_kernel.synchronize_device("xpu")``, and ``shutdown()`` waiting for the
  host functions already submitted, in both modes;
* host functions that call back into the bridge, in a child process;
* a CPUInfer, an MoE or an SFT MoE that Python drops while its callbacks are still queued, and the tasks they
  submit, in a child process; and an expert mask the MoE must not read after it was built;
* the GIL released while a stream call or a bridge getter blocks.

Requires an XPU build of the extension (``CPUINFER_USE_XPU=1``) and an Intel GPU; skipped otherwise.
"""

import json
import os
import subprocess
import sys
import threading
import time

import pytest

# Add parent directory to path for CI registration
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_xpu_ci

if os.environ.get("KT_KERNEL_EXT_DIR"):
    sys.path.insert(0, os.environ["KT_KERNEL_EXT_DIR"])

# Register this test for XPU CI with estimated runtime of 120 seconds
register_xpu_ci(est_time=120, suite="default")

# Check if dependencies are available. ``except Exception`` and not ``except ImportError``: importing
# the package runs the CPU-variant probe, which raises RuntimeError when the installed extension needs
# a newer ISA than this host -- that has to degrade to a skip, not to a collection error.
try:
    import torch

    kt_kernel = None
    try:
        import kt_kernel  # import the package first, it registers kt_kernel_ext

        kt_kernel_ext = kt_kernel.kt_kernel_ext  # access the extension module
    except Exception:
        kt_kernel = None
        import kt_kernel_ext  # bare extension module, e.g. from KT_KERNEL_EXT_DIR

    HAS_DEPS = True
except Exception as e:
    HAS_DEPS = False
    import_error = f"{type(e).__name__}: {e}"

# Reason this module cannot run here, or None. Evaluated once; pytest skips the module, script mode
# prints it (CI runs each file as ``python3 <file>`` and treats a skip as success, like the AMX tests).
_SKIP_REASON = None
if not HAS_DEPS:
    _SKIP_REASON = f"Dependencies not available: {import_error}"
elif getattr(torch, "xpu", None) is None or not torch.xpu.is_available():
    _SKIP_REASON = "torch.xpu is not available on this host"
elif getattr(kt_kernel_ext, "gpu_backend", None) != "xpu":
    _SKIP_REASON = (
        f"kt_kernel_ext.gpu_backend is {getattr(kt_kernel_ext, 'gpu_backend', None)!r}, not 'xpu' "
        "(rebuild with CPUINFER_USE_XPU=1)"
    )
if _SKIP_REASON is not None and __name__ != "__main__":
    pytest.skip(_SKIP_REASON, allow_module_level=True)

# Test parameters: a small AMX INT8 MoE (see test_moe_amx_accuracy_int8.py) so the whole test fits in
# the CI budget while still moving real data through the stream bridge.
expert_num = 8
hidden_size = 7168
intermediate_size = 2048
num_experts_per_tok = 4
max_len = 256
qlen = 8
CPUINFER_PARAM = 32
BUSY_MATMUL_DIM = 8192  # keeps the GPU busy so early-firing callbacks would read stale buffers

# Name ``Worker::run`` gives its thread with pthread_setname_np(); one such thread per sycl::queue
# exists in l0 mode and none at all in host_task mode.
BRIDGE_THREAD_NAME = "kt-xpu-bridge"
# Default of KT_XPU_BRIDGE_EVENTS and the clamp floor, both from xpu_stream_bridge.cpp.
DEFAULT_BRIDGE_EVENTS = 1024
MIN_BRIDGE_EVENTS = 2
# Ring wrap-around check: the smallest legal ring, recycled RING_ROUNDS / MIN_BRIDGE_EVENTS times.
RING_ROUNDS = 12
# Poison values for the pinned staging buffers; the real input is randn/100, so a CPU MoE that ran on
# either of these produces an output nowhere near the reference.
POISON_INPUT = 1.0
POISON_WEIGHT = 0.0

# Where ``stage_and_run`` puts the long GPU matmul relative to the bridge calls.
FILLER_NONE = "none"
FILLER_BEFORE_COPIES = "before_copies"
FILLER_BETWEEN_SUBMIT_AND_SYNC = "between_submit_and_sync"
_FILLER_POSITIONS = (FILLER_NONE, FILLER_BEFORE_COPIES, FILLER_BETWEEN_SUBMIT_AND_SYNC)


def act_fn(x):
    """Activation function for MoE."""
    return x / (1.0 + torch.exp(-x))


def mlp_torch(input, gate_proj, up_proj, down_proj):
    """PyTorch reference implementation of MLP."""
    gate_buf = torch.mm(input, gate_proj.t())
    up_buf = torch.mm(input, up_proj.t())
    intermediate = act_fn(gate_buf) * up_buf
    ret = torch.mm(intermediate, down_proj.t())
    return ret


def moe_torch(input, expert_ids, weights, gate_proj, up_proj, down_proj):
    """PyTorch reference implementation of MoE."""
    cnts = expert_ids.new_zeros((expert_ids.shape[0], expert_num))
    cnts.scatter_(1, expert_ids, 1)
    tokens_per_expert = cnts.sum(dim=0)
    idxs = expert_ids.view(-1).argsort()
    sorted_tokens = input[idxs // expert_ids.shape[1]]

    outputs = []
    start_idx = 0

    for i, num_tokens in enumerate(tokens_per_expert):
        end_idx = start_idx + num_tokens
        if num_tokens == 0:
            continue
        tokens_for_this_expert = sorted_tokens[start_idx:end_idx]
        expert_out = mlp_torch(tokens_for_this_expert, gate_proj[i], up_proj[i], down_proj[i])
        outputs.append(expert_out)
        start_idx = end_idx

    outs = torch.cat(outputs, dim=0) if len(outputs) else sorted_tokens.new_empty(0)

    new_x = torch.empty_like(outs)
    new_x[idxs] = outs
    t_output = (
        new_x.view(*expert_ids.shape, -1)
        .type(weights.dtype)
        .mul_(weights.unsqueeze(dim=-1))
        .sum(dim=1)
        .type(new_x.dtype)
    )

    return t_output


def _bridge_mode():
    return kt_kernel_ext.xpu_stream_bridge_mode()


def _bridge_events():
    return kt_kernel_ext.xpu_stream_bridge_events()


def _shutdown_bridge():
    kt_kernel_ext.shutdown_xpu_stream_bridge()


def _select_bridge(monkeypatch, mode, events=None):
    """Point KT_XPU_BRIDGE(_EVENTS) at `mode` and make the bridge re-read them."""
    monkeypatch.setenv("KT_XPU_BRIDGE", mode)
    if events is not None:
        monkeypatch.setenv("KT_XPU_BRIDGE_EVENTS", str(events))
    _shutdown_bridge()
    assert _bridge_mode() == mode
    if events is not None:
        assert _bridge_events() == events, f"KT_XPU_BRIDGE_EVENTS={events} was not honoured"


def _bridge_thread_count():
    """Exact number of live bridge worker threads, by thread name (no slack, no other thread counted)."""
    count = 0
    for tid in os.listdir("/proc/self/task"):
        try:
            with open(f"/proc/self/task/{tid}/comm") as f:
                name = f.read().strip()
        except OSError:
            continue  # the thread exited between listdir() and open()
        if name == BRIDGE_THREAD_NAME:
            count += 1
    return count


def _settled_bridge_thread_count(expected, timeout=5.0):
    """``_bridge_thread_count()`` once it reaches `expected`; a joined thread lingers in /proc a moment."""
    deadline = time.monotonic() + timeout
    count = _bridge_thread_count()
    while count != expected and time.monotonic() < deadline:
        time.sleep(0.02)
        count = _bridge_thread_count()
    return count


def _current_handle():
    """The ``sycl::queue*`` of the current stream, as CPUInfer takes it.

    Computed straight from torch on purpose: ``test_current_stream_handle_matches_torch`` is what
    asserts that ``kt_kernel.current_stream_handle("xpu")`` agrees with this expression.
    """
    return int(torch.xpu.current_stream().sycl_queue)


def _time_ms(fn):
    start = time.perf_counter()
    fn()
    return (time.perf_counter() - start) * 1e3


def _fresh_inputs():
    """Random MoE inputs living on the XPU; the CPU only ever sees them through the D2H copies."""
    input_dev = torch.randn((qlen, hidden_size), dtype=torch.bfloat16, device="xpu") / 100
    expert_ids_dev = torch.rand((qlen, expert_num), device="xpu").argsort(dim=-1)[:, :num_experts_per_tok].contiguous()
    weights_dev = torch.rand((qlen, num_experts_per_tok), dtype=torch.float32, device="xpu")
    return input_dev, expert_ids_dev, weights_dev


def _check_output(actual, reference, label):
    output = actual.cpu()
    diff = torch.mean(torch.abs(output - reference)) / torch.mean(torch.abs(reference))
    print(f"{label}: diff = {diff:.6f}")
    # INT8 should have diff < 0.05; NaN (poisoned output never overwritten) also fails this.
    assert diff < 0.05, f"{label}: diff={diff} >= 0.05 (stale or missing output -> ordering broken)"


class _Staging:
    """Pinned host buffers for one bridged round, plus the device tensor its H2D copy writes.

    One set per round that must not wait for its predecessor: the native MoE task captures the raw
    buffer pointers, so rounds sharing a ``_Staging`` would overwrite each other's data.
    """

    def __init__(self):
        self.bsz_tensor = torch.tensor([qlen], device="cpu")
        self.input_pinned = torch.zeros((qlen, hidden_size), dtype=torch.bfloat16, pin_memory=True)
        self.expert_ids_pinned = torch.zeros((qlen, num_experts_per_tok), dtype=torch.int64, pin_memory=True)
        self.weights_pinned = torch.zeros((qlen, num_experts_per_tok), dtype=torch.float32, pin_memory=True)
        self.output_pinned = torch.zeros((qlen, hidden_size), dtype=torch.bfloat16, pin_memory=True)
        self.out_dev = torch.empty((qlen, hidden_size), dtype=torch.bfloat16, device="xpu")

    def poison(self):
        """Make every shortcut through {D2H -> CPU MoE -> H2D} observable in the final output.

        The inputs catch the submit edge (a CPU MoE that starts before the D2H copies have landed
        reads these instead of the real input), the outputs catch the sync edge and a missing H2D.
        The expert ids are left valid on purpose -- an out-of-range id would fault the kernel rather
        than produce a wrong result.
        """
        self.input_pinned.fill_(POISON_INPUT)
        self.weights_pinned.fill_(POISON_WEIGHT)
        self.output_pinned.fill_(float("nan"))
        self.out_dev.fill_(float("nan"))

    def copy_inputs_from(self, input_dev, expert_ids_dev, weights_dev):
        """D2H half of the protocol: async copies, ordered by the current stream only."""
        self.input_pinned.copy_(input_dev, non_blocking=True)
        self.expert_ids_pinned.copy_(expert_ids_dev, non_blocking=True)
        self.weights_pinned.copy_(weights_dev, non_blocking=True)


class _MoeUnderTest:
    """A small AMX INT8 MoE driven through the stream-callback protocol."""

    def __init__(self):
        self.cpu_infer = kt_kernel_ext.CPUInfer(CPUINFER_PARAM)
        self.physical_to_logical_map = torch.tensor(
            data=range(expert_num), device="cpu", dtype=torch.int64
        ).contiguous()

        with torch.inference_mode(mode=True):
            self.gate_proj = torch.randn(
                (expert_num, intermediate_size, hidden_size), dtype=torch.bfloat16, device="cpu"
            ).contiguous()
            self.up_proj = torch.randn(
                (expert_num, intermediate_size, hidden_size), dtype=torch.bfloat16, device="cpu"
            ).contiguous()
            self.down_proj = torch.randn(
                (expert_num, hidden_size, intermediate_size), dtype=torch.bfloat16, device="cpu"
            ).contiguous()

            config = kt_kernel_ext.moe.MOEConfig(expert_num, num_experts_per_tok, hidden_size, intermediate_size, 0)
            config.max_len = max_len
            config.gate_proj = self.gate_proj.data_ptr()
            config.up_proj = self.up_proj.data_ptr()
            config.down_proj = self.down_proj.data_ptr()
            config.gate_scale = 0
            config.pool = self.cpu_infer.backend_

            self.moe = kt_kernel_ext.moe.AMXInt8_MOE(config)
            self.cpu_infer.submit(self.moe.load_weights_task(self.physical_to_logical_map.data_ptr()))
            self.cpu_infer.sync()

    def forward_task(self, staging):
        return self.moe.forward_task(
            staging.bsz_tensor.data_ptr(),
            num_experts_per_tok,
            staging.expert_ids_pinned.data_ptr(),
            staging.weights_pinned.data_ptr(),
            staging.input_pinned.data_ptr(),
            staging.output_pinned.data_ptr(),
            False,
        )

    def reference(self, input_dev, expert_ids_dev, weights_dev):
        return moe_torch(
            input_dev.cpu(),
            expert_ids_dev.cpu(),
            weights_dev.cpu(),
            self.gate_proj,
            self.up_proj,
            self.down_proj,
        )

    def run_cpu_moe(self, staging):
        """Run the CPU MoE synchronously on this thread (no stream involved)."""
        self.cpu_infer.submit(self.forward_task(staging))
        self.cpu_infer.sync()

    def stage_and_run(self, staging, input_dev, expert_ids_dev, weights_dev, use_bridge=True, gpu_filler=FILLER_NONE):
        """Enqueue {D2H copies, CPU MoE, H2D copy} for `staging` on the current XPU stream.

        ``gpu_filler`` decides where a ~11 ms GPU matmul goes, which is what separates the two
        ordering edges:

        * ``none`` -- nothing stands between the submit and the H2D copy, so the H2D is enqueued
          while the CPU MoE still has milliseconds of work left (it takes ~3 ms versus ~0.03 ms for
          the copy). A sync edge that fails to hold the queue back therefore copies the
          NaN-poisoned output buffer, and the caller's comparison fails.
        * ``before_copies`` -- the D2H copies are still queued behind the matmul when the submit
          edge runs, so a submit that does not wait for the queue makes the CPU MoE read the
          poisoned input buffer. ``_run_ordering_check`` arranges the same thing from outside.
        * ``between_submit_and_sync`` -- the realistic shape: GPU experts overlapping the CPU MoE.
          Both edges are still required, but the CPU MoE now finishes while the matmul runs, so
          this case alone would not prove the sync edge does anything.

        With ``use_bridge`` the CPU work is scheduled through submit/sync_with_cuda_stream; without
        it the stream is synchronised on the host and the plain submit/sync path is used (warm-up
        only). Returns the host-side cost in milliseconds of the submit alone (``submit_ms``) and of
        submit + sync + H2D together (``enqueue_ms``), which
        ``test_stream_bridge_submit_is_asynchronous`` compares against the cost of the CPU MoE.
        """
        assert gpu_filler in _FILLER_POSITIONS, f"unknown gpu_filler {gpu_filler!r}"
        handle = _current_handle()
        if gpu_filler == FILLER_BEFORE_COPIES:
            _busy_gpu()
        staging.copy_inputs_from(input_dev, expert_ids_dev, weights_dev)
        submit_start = time.perf_counter()
        if use_bridge:
            self.cpu_infer.submit_with_cuda_stream(handle, self.forward_task(staging))
        else:
            torch.xpu.synchronize()
            self.cpu_infer.submit(self.forward_task(staging))
        submit_end = time.perf_counter()
        if gpu_filler == FILLER_BETWEEN_SUBMIT_AND_SYNC:
            _busy_gpu()
        if use_bridge:
            self.cpu_infer.sync_with_cuda_stream(handle)
        else:
            self.cpu_infer.sync()
        staging.out_dev.copy_(staging.output_pinned, non_blocking=True)
        return {
            "submit_ms": (submit_end - submit_start) * 1e3,
            "enqueue_ms": (time.perf_counter() - submit_start) * 1e3,
        }


_busy_operands = {}


def _busy_gpu():
    """A large bf16 matmul on the current stream; whatever is enqueued next must wait for it.

    ~11 ms on an Arc Pro B60. The operands (~268 MB) are shared by every stream on purpose: two
    streams writing the same destination concurrently is harmless here, nothing ever reads it.
    """
    if not _busy_operands:
        a = torch.randn((BUSY_MATMUL_DIM, BUSY_MATMUL_DIM), dtype=torch.bfloat16, device="xpu")
        _busy_operands["a"] = a
        _busy_operands["out"] = torch.empty_like(a)
    torch.matmul(_busy_operands["a"], _busy_operands["a"], out=_busy_operands["out"])


def _run_ordering_check(moe, iterations, label, gpu_filler=FILLER_NONE):
    """`iterations` rounds of fresh device inputs -> bridge -> compare against the torch reference."""
    staging = _Staging()
    with torch.inference_mode(mode=True):
        for i in range(iterations):
            input_dev, expert_ids_dev, weights_dev = _fresh_inputs()
            staging.poison()
            # Submit edge: the D2H copies inside stage_and_run queue up behind this matmul, so they
            # are still pending when submit_with_cuda_stream runs.
            _busy_gpu()
            moe.stage_and_run(staging, input_dev, expert_ids_dev, weights_dev, gpu_filler=gpu_filler)
            torch.xpu.synchronize()
            reference = moe.reference(input_dev, expert_ids_dev, weights_dev)
            _check_output(staging.out_dev, reference, f"[{label}] iteration {i}")


@pytest.fixture(scope="module", autouse=True)
def gpu_scratch():
    """Hand the ~268 MB of ``_busy_gpu()`` operands back when this module is done."""
    yield
    torch.xpu.synchronize()
    _busy_operands.clear()
    torch.xpu.empty_cache()


@pytest.fixture(scope="module")
def moe_under_test():
    if not hasattr(kt_kernel_ext.moe, "AMXInt8_MOE"):
        pytest.skip("kt_kernel_ext.moe.AMXInt8_MOE is not available in this build")
    torch.manual_seed(0)
    moe = _MoeUnderTest()
    # Exercise every GPU op once outside the bridge so lazily created runtime state (kernels, host
    # threads of the SYCL runtime / allocator) does not perturb the bridge checks below.
    staging = _Staging()
    with torch.inference_mode(mode=True):
        input_dev, expert_ids_dev, weights_dev = _fresh_inputs()
        staging.poison()
        moe.stage_and_run(
            staging, input_dev, expert_ids_dev, weights_dev, use_bridge=False, gpu_filler=FILLER_BEFORE_COPIES
        )
        torch.xpu.synchronize()
        _check_output(staging.out_dev, moe.reference(input_dev, expert_ids_dev, weights_dev), "warm-up (no bridge)")
    return moe


@pytest.fixture
def bridge_env(monkeypatch):
    """Clean KT_XPU_BRIDGE* env for a test and shut the bridge down before and after it."""
    monkeypatch.delenv("KT_XPU_BRIDGE", raising=False)
    monkeypatch.delenv("KT_XPU_BRIDGE_EVENTS", raising=False)
    _shutdown_bridge()  # forget any config cached by an earlier test
    yield monkeypatch
    _shutdown_bridge()  # forget this test's config; monkeypatch restores the env afterwards


@pytest.mark.xpu
def test_bridge_mode_selection(bridge_env):
    monkeypatch = bridge_env
    assert _bridge_mode() == "l0"

    # The config is read once and cached until shutdown() forgets it.
    monkeypatch.setenv("KT_XPU_BRIDGE", "host_task")
    assert _bridge_mode() == "l0"
    _shutdown_bridge()
    assert _bridge_mode() == "host_task"

    monkeypatch.setenv("KT_XPU_BRIDGE", "bogus")
    _shutdown_bridge()
    with pytest.raises(RuntimeError, match="KT_XPU_BRIDGE"):
        _bridge_mode()

    monkeypatch.setenv("KT_XPU_BRIDGE", "l0")
    _shutdown_bridge()
    assert _bridge_mode() == "l0"


@pytest.mark.xpu
def test_bridge_events_selection(bridge_env):
    monkeypatch = bridge_env
    assert _bridge_events() == DEFAULT_BRIDGE_EVENTS

    # Like the mode, the ring size is read once and cached until shutdown() forgets it.
    monkeypatch.setenv("KT_XPU_BRIDGE_EVENTS", "16")
    assert _bridge_events() == DEFAULT_BRIDGE_EVENTS
    _shutdown_bridge()
    assert _bridge_events() == 16

    # An unparseable ring size is a hard error on first use, not a silent fallback to the default.
    for bad in ("abc", "4.5", "-1", "0x10", "16 "):
        monkeypatch.setenv("KT_XPU_BRIDGE_EVENTS", bad)
        _shutdown_bridge()
        with pytest.raises(RuntimeError, match="KT_XPU_BRIDGE_EVENTS"):
            _bridge_events()

    # Below the minimum the value is clamped to kMinEvents (with a warning on stderr), not
    # rejected: a one-slot ring would serialise every sync behind the previous one's barrier.
    for low in ("0", "1"):
        monkeypatch.setenv("KT_XPU_BRIDGE_EVENTS", low)
        _shutdown_bridge()
        assert _bridge_events() == MIN_BRIDGE_EVENTS

    # Empty means "not set", as for every other env var here.
    monkeypatch.setenv("KT_XPU_BRIDGE_EVENTS", "")
    _shutdown_bridge()
    assert _bridge_events() == DEFAULT_BRIDGE_EVENTS


@pytest.mark.xpu
@pytest.mark.parametrize(
    "mode,gpu_filler",
    [
        # Default: no GPU work hides the CPU MoE from the H2D copy, so the sync edge is load-bearing.
        ("l0", FILLER_NONE),
        ("host_task", FILLER_NONE),
        # One case in the shape a real model produces, GPU experts overlapping the CPU MoE.
        ("l0", FILLER_BETWEEN_SUBMIT_AND_SYNC),
    ],
)
def test_stream_bridge_end_to_end_ordering(bridge_env, moe_under_test, mode, gpu_filler):
    _select_bridge(bridge_env, mode)
    _run_ordering_check(moe_under_test, iterations=4, label=f"{mode}, {gpu_filler}", gpu_filler=gpu_filler)


@pytest.mark.xpu
def test_stream_bridge_l0_event_ring_wraps_without_host_sync(bridge_env, moe_under_test):
    """Recycle the smallest legal Level Zero event ring while its barriers are still in flight.

    This is how SGLang drives the bridge: many MoE layers per forward, back to back, with no host
    synchronisation in between. With MIN_BRIDGE_EVENTS slots and RING_ROUNDS rounds, ``launch_sync``
    has to wait for the barrier still consuming a slot before resetting and re-arming its event --
    measured on an Arc Pro B60, the enqueue loop below takes ~320 ms with a 2-slot ring against
    ~3 ms with the default 1024-slot one, i.e. the ring really does throttle the host here.
    """
    moe = moe_under_test
    _select_bridge(bridge_env, "l0", events=MIN_BRIDGE_EVENTS)
    assert _bridge_events() == MIN_BRIDGE_EVENTS

    # Every round needs its own buffers: the native task holds the raw pointers and no round waits
    # for its predecessor, so a shared staging set would be overwritten mid-flight.
    rounds = [(_Staging(), _fresh_inputs()) for _ in range(RING_ROUNDS)]
    with torch.inference_mode(mode=True):
        for staging, _ in rounds:
            staging.poison()
        torch.xpu.synchronize()  # settle the setup above; the measured section must not synchronise

        for staging, inputs in rounds:
            moe.stage_and_run(staging, *inputs, gpu_filler=FILLER_BEFORE_COPIES)

        torch.xpu.synchronize()
        for i, (staging, inputs) in enumerate(rounds):
            _check_output(staging.out_dev, moe.reference(*inputs), f"[ring of {MIN_BRIDGE_EVENTS}] round {i}")


def _spin_rate_per_ms(progress, ms=50):
    """Steps per millisecond the spinning thread makes while this thread sleeps (and holds no GIL)."""
    before = progress[0]
    start = time.perf_counter()
    time.sleep(ms / 1000)
    return (progress[0] - before) / ((time.perf_counter() - start) * 1000)


@pytest.mark.xpu
def test_blocking_sync_with_cuda_stream_releases_the_gil(bridge_env, moe_under_test):
    """``sync_with_cuda_stream`` can block: here a 2-slot event ring wraps while the GPU is busy, so the call
    waits for the GPU. It must not hold the GIL meanwhile, or no other Python thread runs, and the GPU work
    it waits for may need one. A spinning thread has to keep making progress during the call."""
    _select_bridge(bridge_env, "l0", events=MIN_BRIDGE_EVENTS)
    cpu_infer = moe_under_test.cpu_infer
    stream = torch.xpu.Stream()
    progress = [0]
    stop = threading.Event()

    def spin():
        while not stop.is_set():
            progress[0] += 1

    with torch.inference_mode(mode=True), torch.xpu.stream(stream):
        _busy_gpu()
        torch.xpu.synchronize()
        handle = _current_handle()
        for _ in range(20):  # ~220 ms of GPU work ahead of the syncs
            _busy_gpu()
        for _ in range(MIN_BRIDGE_EVENTS):  # fresh slots: these return at once
            cpu_infer.sync_with_cuda_stream(handle, 0)
        thread = threading.Thread(target=spin, daemon=True)
        thread.start()
        try:
            before = progress[0]
            start = time.perf_counter()
            cpu_infer.sync_with_cuda_stream(handle, 0)  # reuses the first slot: waits for the busy GPU
            blocked_ms = (time.perf_counter() - start) * 1000
            during = progress[0] - before
            rate = _spin_rate_per_ms(progress)
        finally:
            stop.set()
            thread.join()
        torch.xpu.synchronize()

    assert blocked_ms >= 50, f"the call returned after {blocked_ms:.1f} ms without blocking; nothing was shown"
    # Holding the GIL, the call lets the spinner run for at most one switch interval (5 ms).
    assert during >= 0.3 * rate * blocked_ms, (
        f"another Python thread made {during} steps during a {blocked_ms:.0f} ms call, against "
        f"{rate * blocked_ms:.0f} when free: sync_with_cuda_stream held the GIL while it waited"
    )


@pytest.mark.xpu
@pytest.mark.parametrize("getter", ["xpu_stream_bridge_mode", "xpu_stream_bridge_events"])
def test_bridge_getters_release_the_gil_while_shutdown_holds_the_registry(bridge_env, getter):
    """shutdown() holds the bridge registry while it waits for the host functions already submitted, and the
    getters wait for that lock. They must not hold the GIL meanwhile, or no other Python thread runs, and the
    work shutdown() waits for may need one. A spinning thread has to keep making progress during the call."""
    stream = torch.xpu.Stream()
    progress = [0]
    stop = threading.Event()

    def spin():
        while not stop.is_set():
            progress[0] += 1

    # Launches a host function that sleeps 600 ms, then calls shutdown(), which waits for it holding the lock.
    prober = threading.Thread(
        target=kt_kernel_ext._xpu_stream_bridge_shutdown_drain_probe, args=(int(stream.sycl_queue), 600), daemon=True
    )
    prober.start()
    time.sleep(0.15)  # the launch and shutdown()'s lock, well inside the 600 ms
    spinner = threading.Thread(target=spin, daemon=True)
    spinner.start()
    try:
        before = progress[0]
        start = time.perf_counter()
        getattr(kt_kernel_ext, getter)()
        blocked_ms = (time.perf_counter() - start) * 1000
        during = progress[0] - before
        rate = _spin_rate_per_ms(progress)
    finally:
        stop.set()
        spinner.join()
        prober.join(timeout=30)
    assert not prober.is_alive(), "the shutdown probe did not return"

    assert blocked_ms >= 50, f"{getter}() returned after {blocked_ms:.1f} ms without waiting for shutdown()"
    assert during >= 0.3 * rate * blocked_ms, (
        f"another Python thread made {during} steps during a {blocked_ms:.0f} ms call, against "
        f"{rate * blocked_ms:.0f} when free: {getter}() held the GIL while it waited for the registry"
    )


@pytest.mark.xpu
def test_stream_bridge_worker_thread_lifecycle(bridge_env, moe_under_test):
    moe = moe_under_test

    # host_task mode runs the callbacks on the SYCL runtime's own threads: no kt-kernel thread at all.
    _select_bridge(bridge_env, "host_task")
    assert _settled_bridge_thread_count(0) == 0, "a bridge worker exists before the bridge was ever used"
    _run_ordering_check(moe, iterations=1, label="threads: host_task")
    assert _bridge_thread_count() == 0, "host_task mode must not start a bridge worker thread"

    # l0 mode: exactly one worker for the one queue in use, and none left after shutdown.
    _select_bridge(bridge_env, "l0")
    assert _settled_bridge_thread_count(0) == 0
    _run_ordering_check(moe, iterations=2, label="threads: l0")
    assert _settled_bridge_thread_count(1) == 1, "l0 mode must run exactly one worker thread per sycl::queue"
    _shutdown_bridge()
    assert _settled_bridge_thread_count(0) == 0, "shutdown_xpu_stream_bridge() did not join the worker thread"


@pytest.mark.xpu
def test_stream_bridge_l0_two_streams(bridge_env, moe_under_test):
    """Two torch.xpu.Streams in flight at once: one worker each, both results correct."""
    moe = moe_under_test
    _select_bridge(bridge_env, "l0")
    assert _settled_bridge_thread_count(0) == 0

    streams = [torch.xpu.Stream(), torch.xpu.Stream()]
    rounds = [(_Staging(), _fresh_inputs()) for _ in streams]
    with torch.inference_mode(mode=True):
        for staging, _ in rounds:
            staging.poison()
        # The inputs and the poison were produced on the default stream. Publish them with one host
        # synchronisation rather than relying on cross-stream ordering, which is not what is tested.
        torch.xpu.synchronize()

        for stream, (staging, inputs) in zip(streams, rounds):
            with torch.xpu.stream(stream):
                assert _current_handle() == int(stream.sycl_queue)
                _busy_gpu()
                moe.stage_and_run(staging, *inputs)
        # A worker names itself when its thread starts, which can trail the launch that created it.
        assert _settled_bridge_thread_count(2) == 2, "each sycl::queue in use must get its own l0 worker thread"

        torch.xpu.synchronize()
        for i, (staging, inputs) in enumerate(rounds):
            _check_output(staging.out_dev, moe.reference(*inputs), f"[two streams] stream {i}")

    _shutdown_bridge()
    assert _settled_bridge_thread_count(0) == 0, "shutdown_xpu_stream_bridge() left a worker thread behind"


@pytest.mark.xpu
def test_stream_bridge_sync_allows_one_pending_task(bridge_env, moe_under_test):
    """The deferred-expert shape of ``experts_base.submit_forward``: two submits, then sync(.., 1).

    ``sync_with_cuda_stream(handle, 1)`` drains with ``task_queue_->sync(1)``, which returns while
    one enqueued task is still pending. The immediate task must nevertheless be complete before the
    queue is released, because the H2D copy behind the sync reads its output buffer.
    """
    moe = moe_under_test
    _select_bridge(bridge_env, "l0")
    handle = _current_handle()
    immediate, deferred = _Staging(), _Staging()
    immediate_inputs, deferred_inputs = _fresh_inputs(), _fresh_inputs()

    with torch.inference_mode(mode=True):
        immediate.poison()
        deferred.poison()
        _busy_gpu()  # both D2H copies are still queued behind this when the submits run
        immediate.copy_inputs_from(*immediate_inputs)
        deferred.copy_inputs_from(*deferred_inputs)
        moe.cpu_infer.submit_with_cuda_stream(handle, moe.forward_task(immediate))
        moe.cpu_infer.submit_with_cuda_stream(handle, moe.forward_task(deferred))
        moe.cpu_infer.sync_with_cuda_stream(handle, 1)
        immediate.out_dev.copy_(immediate.output_pinned, non_blocking=True)
        torch.xpu.synchronize()
        _check_output(immediate.out_dev, moe.reference(*immediate_inputs), "[allow_n_pending=1] immediate")

        # The deferred task was allowed to still be pending; a full drain finishes it. Its output is
        # checked in the pinned buffer, which is where the next layer's H2D copy would read it.
        moe.cpu_infer.sync()
        _check_output(deferred.output_pinned, moe.reference(*deferred_inputs), "[allow_n_pending=1] deferred")


@pytest.mark.xpu
def test_stream_bridge_submit_is_asynchronous(bridge_env, moe_under_test):
    """The bridge must enqueue the CPU MoE, not run it on the calling thread.

    An implementation that waited for the queue and called the task inline would satisfy every
    correctness check in this file while removing the whole point of the feature, so compare the
    cost of the bridge calls against the cost of the CPU MoE measured on this very host.
    """
    moe = moe_under_test
    _select_bridge(bridge_env, "l0")
    staging = _Staging()
    input_dev, expert_ids_dev, weights_dev = _fresh_inputs()

    with torch.inference_mode(mode=True):
        # Warm-up round: the first launch on a queue creates the worker thread and its Level Zero
        # event pool (~1.7 ms), and it leaves real data in the pinned input buffer for the
        # measurement below.
        staging.poison()
        _busy_gpu()
        moe.stage_and_run(staging, input_dev, expert_ids_dev, weights_dev)
        torch.xpu.synchronize()
        _check_output(staging.out_dev, moe.reference(input_dev, expert_ids_dev, weights_dev), "[async] warm-up")

        # What the CPU MoE costs right now, on this host, with no stream involved.
        cpu_ms = min(_time_ms(lambda: moe.run_cpu_moe(staging)) for _ in range(3))

        # Same task through the bridge, with ~11 ms of GPU work queued in front of it so it cannot
        # even have started by the time the bridge calls return.
        timings = []
        for i in range(5):
            staging.poison()
            _busy_gpu()
            timings.append(moe.stage_and_run(staging, input_dev, expert_ids_dev, weights_dev))
            torch.xpu.synchronize()
            _check_output(staging.out_dev, moe.reference(input_dev, expert_ids_dev, weights_dev), f"[async] round {i}")

    submit_ms = min(t["submit_ms"] for t in timings)
    enqueue_ms = min(t["enqueue_ms"] for t in timings)
    print(f"[async] cpu_moe={cpu_ms:.3f} ms submit={submit_ms:.4f} ms submit+sync+h2d={enqueue_ms:.4f} ms")

    # Measured on an Arc Pro B60: ~3 ms for the CPU MoE against ~0.006 ms for the submit and
    # ~0.012 ms for submit+sync+H2D, i.e. a factor of a few hundred. The box is shared and noisy, so
    # only one order of magnitude is required, and the minimum of several rounds is used so a single
    # descheduled sample cannot fail the test.
    assert submit_ms < cpu_ms / 10, f"submit_with_cuda_stream took {submit_ms:.3f} ms, CPU MoE {cpu_ms:.3f} ms"
    assert enqueue_ms < cpu_ms / 10, f"submit+sync+H2D took {enqueue_ms:.3f} ms, CPU MoE {cpu_ms:.3f} ms"


@pytest.mark.xpu
def test_current_stream_handle_matches_torch(bridge_env, moe_under_test):
    """``kt_kernel.current_stream_handle("xpu")`` against real torch streams, not a fake module."""
    if kt_kernel is None:
        pytest.skip("the kt_kernel package is not importable here (bare extension module)")

    assert kt_kernel.current_stream_handle("xpu") == torch.xpu.current_stream().sycl_queue
    assert kt_kernel.current_stream_handle(torch.device("xpu")) == torch.xpu.current_stream().sycl_queue

    other = torch.xpu.Stream()
    assert other.sycl_queue != torch.xpu.current_stream().sycl_queue
    with torch.xpu.stream(other):
        assert kt_kernel.current_stream_handle("xpu") == other.sycl_queue
        assert kt_kernel.current_stream_handle(torch.device("xpu")) == other.sycl_queue

        # And it is the handle the bridge accepts, on whichever stream is current.
        _select_bridge(bridge_env, "l0")
        staging = _Staging()
        inputs = _fresh_inputs()
        with torch.inference_mode(mode=True):
            staging.poison()
            torch.xpu.synchronize()
            _busy_gpu()
            assert _current_handle() == kt_kernel.current_stream_handle("xpu")
            moe_under_test.stage_and_run(staging, *inputs)
            torch.xpu.synchronize()
            _check_output(staging.out_dev, moe_under_test.reference(*inputs), "[handle] other stream")

    assert kt_kernel.current_stream_handle("xpu") == torch.xpu.current_stream().sycl_queue


_REENTRY_CHILD = """
import json, os, sys
import torch

# The parent's import, repeated: the package if it imported it, else the bare extension module.
sys.path[:0] = json.loads(os.environ["KT_TEST_CHILD_PATH"])
if os.environ["KT_TEST_CHILD_BARE_EXT"] == "1":
    import kt_kernel_ext as ext
else:
    import kt_kernel

    ext = kt_kernel.kt_kernel_ext
stream = torch.xpu.Stream()
launch_error, shutdown_error = ext._xpu_stream_bridge_reentry_probe(int(stream.sycl_queue), 10000)
# Both of these take the registry lock, so they only return if nothing is left holding it.
mode = ext.xpu_stream_bridge_mode()
ext.shutdown_xpu_stream_bridge()
print(json.dumps({"launch": launch_error, "shutdown": shutdown_error, "mode": mode}))
sys.stdout.flush()
os._exit(0)
"""


def _child_import_env():
    """Env for a child that imports the extension the way this module did (``sys.path`` edits included,
    such as ``KT_KERNEL_EXT_DIR``, which a child would not inherit)."""
    module_dir = os.path.dirname(os.path.abspath(kt_kernel_ext.__file__))
    path = (
        [module_dir] if kt_kernel is None else [os.path.dirname(os.path.dirname(os.path.abspath(kt_kernel.__file__)))]
    )
    return {
        "KT_TEST_CHILD_PATH": json.dumps(path + [p for p in sys.path if p]),
        "KT_TEST_CHILD_BARE_EXT": "1" if kt_kernel is None else "0",
    }


@pytest.mark.xpu
@pytest.mark.parametrize("mode", ["l0", "host_task"])
def test_failed_cpu_task_is_raised_after_synchronize(bridge_env, mode):
    """A failed CPU task cannot fail the stream (the GPU is released anyway), so the device
    synchronisation returns. The error must come out of the check that follows it, once."""
    bridge_env.setenv("KT_XPU_BRIDGE", mode)
    _shutdown_bridge()
    stream = torch.xpu.Stream()
    with torch.xpu.stream(stream):
        kt_kernel_ext._xpu_stream_bridge_fail_sync(int(stream.sycl_queue), "the last CPU task failed")
        torch.xpu.synchronize()
        assert kt_kernel_ext.xpu_stream_bridge_mode() == mode
        if kt_kernel is not None:
            with pytest.raises(RuntimeError, match="the last CPU task failed"):
                kt_kernel.synchronize_device("xpu")
            kt_kernel.synchronize_device("xpu")  # reported once
        else:
            with pytest.raises(RuntimeError, match="the last CPU task failed"):
                kt_kernel_ext.check_xpu_stream_bridge()
        kt_kernel_ext.check_xpu_stream_bridge()

        # The same error, if nobody checks, fails the next launch instead (on any stream).
        kt_kernel_ext._xpu_stream_bridge_fail_sync(int(stream.sycl_queue), "unchecked failure")
        torch.xpu.synchronize()
        with pytest.raises(RuntimeError, match="unchecked failure"):
            kt_kernel_ext._xpu_stream_bridge_fail_sync(int(torch.xpu.Stream().sycl_queue), "never submitted")
        kt_kernel_ext.check_xpu_stream_bridge()


@pytest.mark.xpu
@pytest.mark.parametrize("mode", ["l0", "host_task"])
def test_shutdown_waits_for_submitted_host_functions(bridge_env, mode):
    """shutdown() returns only once the host functions already submitted have run: they may still use the
    caller's state. And their errors, parked before shutdown() dropped them, do not surface after it."""
    bridge_env.setenv("KT_XPU_BRIDGE", mode)
    _shutdown_bridge()
    stream = torch.xpu.Stream()
    state, error_at_return, error_later = kt_kernel_ext._xpu_stream_bridge_shutdown_drain_probe(
        int(stream.sycl_queue), 300
    )
    assert state == "finished", f"[{mode}] shutdown() returned while a submitted host function was still running"
    assert error_at_return == "", error_at_return
    assert error_later == "", f"[{mode}] an error from before shutdown() surfaced after it: {error_later}"


_LIFETIME_CHILD = """
import ctypes, gc, json, os, sys
import torch

# Unbuffered C stdio: the extension prints "CPUInfer[...]: Goodbye" from its destructor, and that line has to
# reach the pipe in order with the markers written below.
libc = ctypes.CDLL(None)
libc.setvbuf(ctypes.c_void_p.in_dll(libc, "stdout"), None, 2, 0)  # _IONBF

sys.path[:0] = json.loads(os.environ["KT_TEST_CHILD_PATH"])
if os.environ["KT_TEST_CHILD_BARE_EXT"] == "1":
    import kt_kernel_ext as ext
else:
    import kt_kernel

    ext = kt_kernel.kt_kernel_ext


def mark(text):
    os.write(1, (text + "\\n").encode())


# The smallest AMX MoE the kernels accept: its forward task's host function dereferences the CPUInfer.
experts, hidden, inter = 2, 256, 256
cpu_infer = ext.CPUInfer(4)
weights = [torch.randn(shape, dtype=torch.bfloat16) / 10 for shape in
           ((experts, inter, hidden), (experts, inter, hidden), (experts, hidden, inter))]
case = os.environ["KT_TEST_LIFETIME_CASE"]
# As BaseMoEWrapper passes it: a tensor of the wrapper's, here with every expert on the CPU.
gpu_experts_mask = torch.zeros(experts, dtype=torch.bool)
config = ext.moe.MOEConfig(experts, 1, hidden, inter, gpu_experts_mask.data_ptr() if case == "drop_mask" else 0)
config.max_len = 32
config.gate_proj, config.up_proj, config.down_proj = (w.data_ptr() for w in weights)
config.gate_scale = 0
config.pool = cpu_infer.backend_
moe = ext.moe.AMXInt8_MOE(config)
expert_map = torch.arange(experts, dtype=torch.int64)
cpu_infer.submit(moe.load_weights_task(expert_map.data_ptr()))
cpu_infer.sync()
qlen = config.max_len  # a full batch: the first forward has to still be running when the second is queued
bsz = torch.tensor([qlen])
ids = torch.zeros((qlen, 1), dtype=torch.int64)
gate = torch.ones((qlen, 1), dtype=torch.float32)
x = torch.randn((qlen, hidden), dtype=torch.bfloat16) / 10
outs = [torch.full((qlen, hidden), float("nan"), dtype=torch.bfloat16) for _ in range(2)]


def forward(out):
    return moe.forward_task(bsz.data_ptr(), 1, ids.data_ptr(), gate.data_ptr(), x.data_ptr(), out.data_ptr(), False)


# The same forward run synchronously first: the bridged ones have to match it exactly.
reference = torch.full((qlen, hidden), float("nan"), dtype=torch.bfloat16)
cpu_infer.submit(forward(reference))
cpu_infer.sync()

busy = torch.randn((8192, 8192), dtype=torch.bfloat16, device="xpu")
stream = torch.xpu.Stream()
torch.xpu.synchronize()
with torch.xpu.stream(stream):
    for _ in range(20):  # ~0.2 s of GPU work ahead of both callbacks
        torch.matmul(busy, busy)
    queue = int(stream.sycl_queue)
    if case in ("submit_and_sync", "drop_moe", "drop_mask"):
        cpu_infer.submit_with_cuda_stream(queue, forward(outs[0]))
        cpu_infer.sync_with_cuda_stream(queue, 0)
        outs = outs[:1]
    else:  # two submits and no sync: the second callback releases the CPUInfer while the first task runs
        cpu_infer.submit_with_cuda_stream(queue, forward(outs[0]))
        cpu_infer.submit_with_cuda_stream(queue, forward(outs[1]))
if case in ("drop_moe", "drop_mask"):
    del moe  # the forward task only keeps a raw pointer to it
if case == "drop_mask":
    # What the dropped wrapper's mask memory may hold next: every expert on the GPU. A forward that still read it
    # would skip them all.
    gpu_experts_mask.fill_(True)
del cpu_infer  # the last Python reference; the callbacks are still queued
gc.collect()
if case in ("drop_moe", "drop_mask"):
    # Reuse whatever a destroyed MoE freed, so that a forward reading it no longer matches the reference.
    junk = [torch.full((n,), float("nan"), dtype=torch.float32) for n in (1 << 10, 1 << 14, 1 << 16) * 64]
mark("released")
torch.xpu.synchronize()
ext.check_xpu_stream_bridge()
mark("synchronized")
ext.shutdown_xpu_stream_bridge()
mark("shut down")
mark(json.dumps({
    "mode": ext.xpu_stream_bridge_mode(),
    "outputs_finite": [bool(torch.isfinite(o.float()).all()) for o in outs],
    "outputs_match": [bool(torch.equal(o, reference)) for o in outs],
}))
os._exit(0)
"""


def _run_lifetime_child(mode, case):
    """Run _LIFETIME_CHILD; returns its stdout lines and its result."""
    if not hasattr(kt_kernel_ext.moe, "AMXInt8_MOE"):
        pytest.skip("kt_kernel_ext.moe.AMXInt8_MOE is not available in this build")
    env = {k: v for k, v in os.environ.items() if not k.startswith("KT_XPU_BRIDGE")}
    env.update(KT_XPU_BRIDGE=mode, KT_TEST_LIFETIME_CASE=case)
    env.update(_child_import_env())
    try:
        child = subprocess.run(
            [sys.executable, "-c", _LIFETIME_CHILD], env=env, capture_output=True, text=True, timeout=90
        )
    except subprocess.TimeoutExpired as e:
        pytest.fail(f"[{mode}, {case}] the child hung after dropping its CPUInfer: {e.stdout!r}")
    lines = child.stdout.splitlines()
    assert child.returncode == 0, child.stdout + child.stderr
    result = json.loads(lines[-1])
    assert result["mode"] == mode
    goodbye = [i for i, line in enumerate(lines) if "Goodbye" in line]
    assert len(goodbye) == 1, child.stdout
    assert goodbye[0] > lines.index(
        "released"
    ), f"[{mode}, {case}] CPUInfer was destroyed with callbacks queued:\n{child.stdout}"
    if mode == "l0":
        # The worker drops its item, and the CPUInfer with it, before shutdown() can join it.
        assert goodbye[0] < lines.index("shut down"), child.stdout
    return lines, result


@pytest.mark.xpu
@pytest.mark.parametrize("mode", ["l0", "host_task"])
def test_cpuinfer_outlives_its_queued_stream_callbacks(bridge_env, mode):
    """Python may drop its CPUInfer while a submit and a sync on it still wait behind GPU work. Both callbacks
    dereference it, so it must be destroyed only after they ran: "Goodbye" after "released", and the forward's
    output written. Run in a child process: with a destroyed CPUInfer the callbacks use freed memory."""
    _, result = _run_lifetime_child(mode, "submit_and_sync")
    assert result["outputs_match"] == [True], f"[{mode}] the forward never wrote its output: {result}"


@pytest.mark.xpu
@pytest.mark.parametrize("mode", ["l0", "host_task"])
def test_moe_outlives_its_queued_forward(bridge_env, mode):
    """forward_task() keeps only a raw pointer to the MoE. Python may drop the MoE (and the CPUInfer) while a
    submit and a sync on it still wait behind GPU work, so the bridge and then the CPU task have to hold it until
    the forward ran. The child reuses the memory a destroyed MoE would have freed, and the output has to match the
    same forward run before."""
    _, result = _run_lifetime_child(mode, "drop_moe")
    assert result["outputs_match"] == [True], f"[{mode}] the forward did not run on a live MoE: {result}"


@pytest.mark.xpu
@pytest.mark.parametrize("mode", ["l0", "host_task"])
def test_queued_forward_does_not_read_its_dropped_wrappers_expert_mask(bridge_env, mode):
    """The MoE's config points to the expert mask BaseMoEWrapper passes, a tensor of the wrapper's. A forward that
    outlives the MoE's last Python reference outlives that tensor too, so the MoE must not read it after it was
    built. The child overwrites the mask once it dropped the MoE, and the forward has to match the one before."""
    _, result = _run_lifetime_child(mode, "drop_mask")
    assert result["outputs_match"] == [True], f"[{mode}] the forward read the wrapper's expert mask: {result}"


@pytest.mark.xpu
@pytest.mark.parametrize("mode", ["l0", "host_task"])
def test_cpuinfer_runs_its_queued_tasks_before_it_is_destroyed(bridge_env, mode):
    """The last owner of a CPUInfer can be a bridge callback, here the second of two submits that nothing
    synchronises (a drain with allow_n_pending > 0 is another). The first task is still running then, and
    the task queue's destructor would drop the second one. Every task already submitted has to run."""
    _, result = _run_lifetime_child(mode, "two_submits")
    assert result["outputs_match"] == [True, True], f"[{mode}] a submitted forward never ran: {result}"


_TASK_ROUTING_CHILD = """
import ctypes, gc, json, os, sys, time, weakref
import torch

sys.path[:0] = json.loads(os.environ["KT_TEST_CHILD_PATH"])
if os.environ["KT_TEST_CHILD_BARE_EXT"] == "1":
    import kt_kernel_ext as ext
else:
    import kt_kernel

    ext = kt_kernel.kt_kernel_ext

experts, hidden, inter = 2, 256, 256
cpu_infer = ext.CPUInfer(4)
weights = [torch.randn(shape, dtype=torch.bfloat16) / 10 for shape in
           ((experts, inter, hidden), (experts, inter, hidden), (experts, hidden, inter))]
case = os.environ["KT_TEST_ROUTING_CASE"]
gpu_experts_mask = torch.tensor([False, True])  # expert 1 on the GPU; the forwards below use expert 0
config = ext.moe.MOEConfig(experts, 1, hidden, inter, gpu_experts_mask.data_ptr() if case == "mask_freed" else 0)
config.max_len = 32
config.gate_proj, config.up_proj, config.down_proj = (w.data_ptr() for w in weights)
config.gate_scale = 0
config.pool = cpu_infer.backend_


class Owner:  # stands for the tensors an MoE reads in place (AVX2 RAWINT4's weights)
    pass


owner = Owner()
owner_ref = weakref.ref(owner)
moe = ext.moe.AMXInt8_MOE(config, owner) if case == "borrowed_held" else ext.moe.AMXInt8_MOE(config)
if case != "failed_forward":  # an MoE whose weights were never loaded fails its forward ("Not Loaded")
    expert_map = torch.arange(experts, dtype=torch.int64)
    cpu_infer.submit(moe.load_weights_task(expert_map.data_ptr()))
    cpu_infer.sync()
qlen = config.max_len
bsz = torch.tensor([qlen])
ids = torch.zeros((qlen, 1), dtype=torch.int64)
gate = torch.ones((qlen, 1), dtype=torch.float32)
x = torch.randn((qlen, hidden), dtype=torch.bfloat16) / 10
out = torch.full((qlen, hidden), float("nan"), dtype=torch.bfloat16)
task = moe.forward_task(bsz.data_ptr(), 1, ids.data_ptr(), gate.data_ptr(), x.data_ptr(), out.data_ptr(), False)


def strong_count():
    # XPU builds' forward Args: the CPUInfer*, then a std::weak_ptr to the MoE (pointer, control block). The Args
    # are never freed, so the control block outlives the MoE; libstdc++ keeps the use count after its vtable.
    control = ctypes.c_uint64.from_address(task[1] + 16).value
    return ctypes.c_int32.from_address(control + 8).value


stream = torch.xpu.Stream()
queue = int(stream.sycl_queue)
result = {"mode": ext.xpu_stream_bridge_mode()}
if case == "failed_forward":
    result["count_before"] = strong_count()
    with torch.xpu.stream(stream):
        cpu_infer.submit_with_cuda_stream(queue, task)
        cpu_infer.sync_with_cuda_stream(queue, 0)
    torch.xpu.synchronize()
    try:
        ext.check_xpu_stream_bridge()
        result["error"] = None
    except RuntimeError as e:
        result["error"] = str(e)
    del moe
    gc.collect()
    result["count_after"] = strong_count()
elif case == "mask_freed":
    # The forward Args keep the MoE's control block (they are never freed, and hold a weak_ptr), and libstdc++ keeps
    # the shared_ptr's deleter right after the counts. Its only capture is the MoE's copy of the mask, a
    # shared_ptr<std::vector<uint8_t>>: the vector, then its control block.
    control = ctypes.c_uint64.from_address(task[1] + 16).value

    def held_mask():
        vector = ctypes.c_uint64.from_address(control + 16).value
        if vector == 0:
            return None
        begin, end = (ctypes.c_uint64.from_address(vector + offset).value for offset in (0, 8))
        return list(ctypes.string_at(begin, end - begin)) if end - begin == experts else "not a mask"

    result["mask_while_alive"] = held_mask()
    cpu_infer.submit(task)
    cpu_infer.sync()
    del moe
    gc.collect()
    result["count_after"] = strong_count()
    if result["mask_while_alive"] == [0, 1]:  # the layout above holds; otherwise do not read through it again
        result["mask_after_drop"] = held_mask()
elif case == "borrowed_held":
    # The MoE holds what it borrows until it is freed, which a forward queued behind GPU work delays. It is freed on
    # the thread that ran the forward, without the GIL, so the reference is dropped by the next Python code here.
    busy = torch.randn((8192, 8192), dtype=torch.bfloat16, device="xpu")
    torch.matmul(busy, busy)
    torch.xpu.synchronize()
    start = time.perf_counter()
    torch.matmul(busy, busy)
    torch.xpu.synchronize()
    matmuls = max(10, round(0.5 / (time.perf_counter() - start)))  # ~0.5 s of GPU work ahead of the forward
    with torch.xpu.stream(stream):
        for _ in range(matmuls):
            torch.matmul(busy, busy)
        cpu_infer.submit_with_cuda_stream(queue, task)
    del owner, moe
    gc.collect()
    result["queued_when_dropped"] = not stream.query()
    result["held_while_queued"] = owner_ref() is not None
    with torch.xpu.stream(stream):
        cpu_infer.sync_with_cuda_stream(queue, 0)
    torch.xpu.synchronize()
    ext.check_xpu_stream_bridge()
    deadline = time.monotonic() + 5
    while owner_ref() is not None and time.monotonic() < deadline:
        time.sleep(0.01)
    result["released_after_the_forward"] = owner_ref() is None
    result["count_after"] = strong_count()
    # Dropped with nothing queued, an MoE releases what it holds at once, on this thread.
    second = Owner()
    second_ref = weakref.ref(second)
    other = ext.moe.AMXInt8_MOE(config, second)
    del second
    result["second_held"] = second_ref() is not None
    del other
    result["second_released_at_once"] = second_ref() is None
elif case == "args_untouched":
    # Each task adapter the MoE has, through both submit paths. An adapter that still read the instance from its
    # arguments would dereference null here.
    reference = torch.full_like(out, float("nan"))
    cpu_infer.submit(moe.forward_task(bsz.data_ptr(), 1, ids.data_ptr(), gate.data_ptr(), x.data_ptr(),
                                      reference.data_ptr(), False))
    cpu_infer.sync()
    tasks = {"warm_up": moe.warm_up_task(), "load_weights": moe.load_weights_task(expert_map.data_ptr()),
             "forward": task}
    words = {}
    for name, t in tasks.items():
        cpu_infer.submit(t)
        cpu_infer.sync()
        words[name + ", submit"] = ctypes.c_uint64.from_address(t[1]).value  # the Args' first word
        with torch.xpu.stream(stream):
            cpu_infer.submit_with_cuda_stream(queue, t)
            cpu_infer.sync_with_cuda_stream(queue, 0)
        torch.xpu.synchronize()
        ext.check_xpu_stream_bridge()
        words[name + ", submit_with_cuda_stream"] = ctypes.c_uint64.from_address(t[1]).value
    result["args_first_word"] = words
    result["output_matches"] = bool(torch.equal(out, reference))
else:  # two_instances
    reference = torch.full_like(out, float("nan"))
    cpu_infer.submit(moe.forward_task(bsz.data_ptr(), 1, ids.data_ptr(), gate.data_ptr(), x.data_ptr(),
                                      reference.data_ptr(), False))
    cpu_infer.sync()
    other = ext.CPUInfer(4)
    busy = torch.randn((8192, 8192), dtype=torch.bfloat16, device="xpu")

    def busy_seconds(n):
        torch.xpu.synchronize()
        start = time.perf_counter()
        for _ in range(n):
            torch.matmul(busy, busy)
        torch.xpu.synchronize()
        return time.perf_counter() - start

    busy_seconds(2)
    matmuls = max(20, round(1.0 / (busy_seconds(4) / 4)))  # ~1 s of GPU work ahead of the first submit's callback
    with torch.xpu.stream(stream):
        for _ in range(matmuls):
            torch.matmul(busy, busy)
        cpu_infer.submit_with_cuda_stream(queue, task)
    # The same task submitted to another instance on the host: no GPU work, and no host task on the bridge (another
    # queue's host tasks would wait for these matmuls, which share the GPU's compute engine).
    other.submit(task)
    other.sync()
    result["other_ran"] = bool(torch.equal(out, reference))
    result["first_still_pending"] = not stream.query()
    out.fill_(float("nan"))  # the first submit's forward has to write it again
    del other  # nothing else holds it now
    gc.collect()
    junk = [torch.full((n,), float("nan"), dtype=torch.float32) for n in (1 << 6, 1 << 8, 1 << 10) * 256]
    with torch.xpu.stream(stream):
        cpu_infer.sync_with_cuda_stream(queue, 0)
    torch.xpu.synchronize()
    ext.check_xpu_stream_bridge()
    result["output_matches"] = bool(torch.equal(out, reference))
ext.shutdown_xpu_stream_bridge()
print(json.dumps(result), flush=True)
os._exit(0)
"""


def _run_task_routing_child(mode, case):
    if not hasattr(kt_kernel_ext.moe, "AMXInt8_MOE"):
        pytest.skip("kt_kernel_ext.moe.AMXInt8_MOE is not available in this build")
    env = {k: v for k, v in os.environ.items() if not k.startswith("KT_XPU_BRIDGE")}
    env.update(KT_XPU_BRIDGE=mode, KT_TEST_ROUTING_CASE=case)
    env.update(_child_import_env())
    try:
        child = subprocess.run(
            [sys.executable, "-c", _TASK_ROUTING_CHILD], env=env, capture_output=True, text=True, timeout=90
        )
    except subprocess.TimeoutExpired as e:
        pytest.fail(f"[{mode}, {case}] the child hung: {e.stdout!r}")
    assert child.returncode == 0, child.stdout + child.stderr
    result = json.loads(child.stdout.strip().splitlines()[-1])
    assert result["mode"] == mode
    return result


@pytest.mark.xpu
@pytest.mark.parametrize("mode", ["l0", "host_task"])
def test_a_failed_forward_releases_its_moe(bridge_env, mode):
    """The CPU task holds the MoE until its forward has run, and must let go of it when the forward throws too:
    the task queue keeps a finished task until the next one runs, which after a failed last forward could be
    never. The forward of an MoE whose weights were never loaded fails; once Python drops the MoE, nothing may
    hold it."""
    result = _run_task_routing_child(mode, "failed_forward")
    assert result["error"] is not None and "Not Loaded" in result["error"], result
    assert result["count_before"] == 1, result
    assert result["count_after"] == 0, f"[{mode}] the failed forward kept its MoE alive: {result}"


@pytest.mark.xpu
@pytest.mark.parametrize("mode", ["l0", "host_task"])
def test_submits_never_write_the_instance_into_the_task_arguments(bridge_env, mode):
    """Every submit of a task, to any instance, and a graph's replays of it share its arguments, so neither submit
    path may write the instance into them: a concurrent submit elsewhere would redirect this one. Each MoE task
    adapter has to find its instance without them, and still run."""
    result = _run_task_routing_child(mode, "args_untouched")
    assert result["args_first_word"] == dict.fromkeys(result["args_first_word"], 0), result
    assert result["output_matches"], result


@pytest.mark.xpu
def test_the_mask_copy_is_freed_with_its_moe(bridge_env):
    """Each MoE owns a copy of its expert mask, held by its shared_ptr's deleter. The forward tasks' Args are never
    freed and keep the MoE's control block, and with it the deleter, so the deleter has to free the copy as it
    deletes the MoE: otherwise every MoE that ever made a forward task would leak its mask."""
    result = _run_task_routing_child("l0", "mask_freed")
    assert result["mask_while_alive"] == [0, 1], f"the control block layout is not the one expected: {result}"
    assert result["count_after"] == 0, result
    assert result["mask_after_drop"] is None, f"the MoE is gone but its mask copy is not: {result}"


@pytest.mark.xpu
@pytest.mark.parametrize("mode", ["l0", "host_task"])
def test_an_moe_holds_what_it_borrows_until_its_queued_work_ran(bridge_env, mode):
    """AVX2 RAWINT4 reads its weights in place, through pointers the wrapper's tensors own. Queued (and recorded)
    work keeps the MoE alive after Python drops it, so the MoE holds the owner it is given for as long as it lives,
    and releases it once that work has run, from a thread without the GIL."""
    result = _run_task_routing_child(mode, "borrowed_held")
    assert result["queued_when_dropped"], f"[{mode}] the setup did not hold: {result}"
    assert result["held_while_queued"], f"[{mode}] the owner went before the forward that reads it ran: {result}"
    assert result["released_after_the_forward"], f"[{mode}] the owner outlived its MoE: {result}"
    assert result["count_after"] == 0, result
    assert result["second_held"] and result["second_released_at_once"], result


@pytest.mark.xpu
@pytest.mark.parametrize("mode", ["l0", "host_task"])
def test_a_task_submitted_to_two_instances_runs_on_each(bridge_env, mode):
    """A task's arguments are shared by every submit of it. Submitted to one CPUInfer behind GPU work and then to
    another on the host, the first callback must still run on the instance it was submitted to, even after the
    second instance is gone, and its drain must wait for that forward."""
    result = _run_task_routing_child(mode, "two_instances")
    assert result["other_ran"] and result["first_still_pending"], f"[{mode}] the setup did not hold: {result}"
    assert result["output_matches"], f"[{mode}] the first submit's forward did not run on its instance: {result}"


_SFT_LIFETIME_CHILD = """
import ctypes, gc, json, os, sys, time
import torch

sys.path[:0] = json.loads(os.environ["KT_TEST_CHILD_PATH"])
if os.environ["KT_TEST_CHILD_BARE_EXT"] == "1":
    import kt_kernel_ext as ext
else:
    import kt_kernel

    ext = kt_kernel.kt_kernel_ext

experts, hidden, inter, rank, qlen = 3, 256, 256, 8, 32
generator = torch.Generator().manual_seed(20261216)


def randn(shape, scale):
    return (torch.randn(shape, generator=generator) * scale).to(torch.bfloat16).contiguous()


cpu_infer = ext.CPUInfer(4)
base = [randn(s, 0.08) for s in ((experts, inter, hidden), (experts, inter, hidden), (experts, hidden, inter))]
lora = [randn(s, 0.04) for s in ((experts, rank, hidden), (experts, inter, rank), (experts, rank, hidden),
                                 (experts, inter, rank), (experts, rank, inter), (experts, hidden, rank))]
physical_to_logical_map = torch.arange(experts, dtype=torch.int64)
config = ext.moe.MOESFTConfig(experts, 1, hidden, inter)
config.max_len = qlen
config.max_cache_depth = 1
config.layer_idx = 0
config.lora_rank = rank
config.lora_alpha = 8.0
config.full_weight_grad = False
config.authoritative_optimizer_grads = True
config.share_backward_bb = False
config.share_cache_pool = False
config.physical_to_logical_map = physical_to_logical_map.data_ptr()
config.gate_proj, config.up_proj, config.down_proj = (w.data_ptr() for w in base)
(config.gate_lora_a, config.gate_lora_b, config.up_lora_a, config.up_lora_b, config.down_lora_a,
 config.down_lora_b) = (w.data_ptr() for w in lora)
config.pool = cpu_infer.backend_
moe = ext.moe.AMXInt8_SFT_MOE(config)
moe.load_weights()
bsz = torch.tensor([qlen], dtype=torch.int32)
ids = (torch.arange(qlen) % experts).reshape(qlen, 1).to(torch.int64)
gate = torch.ones((qlen, 1), dtype=torch.float32)
x = randn((qlen, hidden), 0.2)


def forward(out):
    # save_for_backward=False, as the inference fallback (KExpertsSFTWrapper.submit_forward_inference) submits it.
    return moe.forward_sft_task(bsz.data_ptr(), 1, ids.data_ptr(), gate.data_ptr(), x.data_ptr(), out.data_ptr(),
                                False)


def nans():
    return torch.full((qlen, hidden), float("nan"), dtype=torch.bfloat16)


reference = nans()
cpu_infer.submit(forward(reference))
cpu_infer.sync()
out = nans()
task = forward(out)


def strong_count():
    # As the inference forward's (see _TASK_ROUTING_CHILD): the CPUInfer*, then a std::weak_ptr to the MoE.
    control = ctypes.c_uint64.from_address(task[1] + 16).value
    return ctypes.c_int32.from_address(control + 8).value


case = os.environ["KT_TEST_SFT_CASE"]
result = {"mode": ext.xpu_stream_bridge_mode()}
if case == "bridged":
    busy = torch.randn((8192, 8192), dtype=torch.bfloat16, device="xpu")
    stream = torch.xpu.Stream()
    torch.xpu.synchronize()
    with torch.xpu.stream(stream):
        for _ in range(20):  # ~0.2 s of GPU work ahead of both callbacks
            torch.matmul(busy, busy)
        queue = int(stream.sycl_queue)
        cpu_infer.submit_with_cuda_stream(queue, task)
        cpu_infer.sync_with_cuda_stream(queue, 0)
    del moe
    gc.collect()
    result["pending_when_dropped"] = not stream.query()
else:  # submit: the inference fallback's path, a host submit and a later sync
    scratch = nans()
    start = time.perf_counter()
    for _ in range(8):
        cpu_infer.submit(forward(scratch))
        cpu_infer.sync()
    ahead = max(32, round(0.2 / ((time.perf_counter() - start) / 8)))  # ~0.2 s of forwards queued ahead of the task
    for _ in range(ahead):
        cpu_infer.submit(forward(scratch))
    cpu_infer.submit(task)
    del moe
    result["pending_when_dropped"] = strong_count() > 0  # before anything else can let the queue drain
    gc.collect()
# Reuse whatever a destroyed MoE freed, so that a forward reading it no longer matches the reference.
junk = [torch.full((n,), float("nan"), dtype=torch.float32) for n in (1 << 10, 1 << 14, 1 << 16) * 64]
if case == "bridged":
    torch.xpu.synchronize()
    ext.check_xpu_stream_bridge()
cpu_infer.sync()
result["output_matches"] = bool(torch.equal(out, reference))
result["count_after"] = strong_count()
ext.shutdown_xpu_stream_bridge()
print(json.dumps(result), flush=True)
os._exit(0)
"""


def _run_sft_lifetime_child(mode, case):
    if not hasattr(kt_kernel_ext.moe, "AMXInt8_SFT_MOE"):
        pytest.skip("kt_kernel_ext.moe.AMXInt8_SFT_MOE is not available in this build")
    env = {k: v for k, v in os.environ.items() if not k.startswith("KT_XPU_BRIDGE")}
    env.update(KT_XPU_BRIDGE=mode, KT_TEST_SFT_CASE=case)
    env.update(_child_import_env())
    try:
        child = subprocess.run(
            [sys.executable, "-c", _SFT_LIFETIME_CHILD], env=env, capture_output=True, text=True, timeout=90
        )
    except subprocess.TimeoutExpired as e:
        pytest.fail(f"[{mode}, {case}] the child hung: {e.stdout!r}")
    assert child.returncode == 0, child.stdout + child.stderr
    result = json.loads(child.stdout.strip().splitlines()[-1])
    assert result["mode"] == mode
    return result


@pytest.mark.xpu
@pytest.mark.parametrize(
    "mode, case", [("l0", "bridged"), ("host_task", "bridged"), ("l0", "submit")], ids=["l0", "host_task", "submit"]
)
def test_sft_moe_outlives_its_queued_forward(bridge_env, mode, case):
    """forward_sft_task() is what the SFT wrapper's inference fallback submits on XPU, from the host, and returns
    before the forward has run; Python may drop the MoE in between. Like forward_task(), the bridge or the submit and
    then the CPU task have to hold the MoE until the forward ran, and let go of it afterwards. Submitted behind GPU
    work, and on the host behind ~0.2 s of other forwards; the child reuses what a destroyed MoE would have freed."""
    result = _run_sft_lifetime_child(mode, case)
    assert result["pending_when_dropped"], f"[{mode}, {case}] the setup did not hold: {result}"
    assert result["output_matches"], f"[{mode}, {case}] the forward did not run on a live MoE: {result}"
    assert result["count_after"] == 0, f"[{mode}, {case}] the MoE was kept alive after its forwards: {result}"


@pytest.mark.xpu
@pytest.mark.parametrize("mode", ["l0", "host_task"])
def test_host_function_cannot_reenter_the_bridge(mode):
    """A host function that calls back into the bridge gets an error, not a deadlock.

    The probe runs a host function that calls launch_sync() and then shutdown() while another
    thread is inside shutdown(). In l0 mode that thread holds the registry lock and is joining the
    worker the host function runs on, so a launch that waited for the lock would never return. It
    runs in a child process, so that a deadlock fails this test instead of hanging the session.
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith("KT_XPU_BRIDGE")}
    env["KT_XPU_BRIDGE"] = mode
    env.update(_child_import_env())
    try:
        child = subprocess.run(
            [sys.executable, "-c", _REENTRY_CHILD], env=env, capture_output=True, text=True, timeout=90
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"[{mode}] a host function calling back into the bridge deadlocked against shutdown()")
    assert child.returncode == 0, child.stdout + child.stderr
    result = json.loads(child.stdout.strip().splitlines()[-1])
    assert result["mode"] == mode
    assert result["launch"] != "timeout", "shutdown() deadlocked against a host function that called launch_sync()"
    assert "launch_sync() called from inside a bridged host function" in result["launch"], result
    assert "shutdown() called from inside a bridged host function" in result["shutdown"], result


@pytest.mark.xpu
@pytest.mark.parametrize("capture_mode", ["l0", "host_task"])
def test_stream_bridge_xpu_graph_replay(bridge_env, moe_under_test, capture_mode):
    # l0: recording queues must switch to host_task on their own. host_task: the bridge is restarted in l0 mode after
    # the capture, and a host task recorded before the restart must still keep the device off the l0 path.
    moe = moe_under_test
    _select_bridge(bridge_env, "l0")

    input_dev, expert_ids_dev, weights_dev = _fresh_inputs()
    staging = _Staging()
    stream = torch.xpu.Stream()

    with torch.inference_mode(mode=True):
        # Warm-up on the capture stream (as with CUDA graphs) doubles as an eager correctness check.
        staging.poison()
        torch.xpu.synchronize()
        with torch.xpu.stream(stream):
            _busy_gpu()
            moe.stage_and_run(staging, input_dev, expert_ids_dev, weights_dev)
        torch.xpu.synchronize()
        _check_output(staging.out_dev, moe.reference(input_dev, expert_ids_dev, weights_dev), "[graph] eager")

        # Drop the l0 worker the eager round created for this queue. Everything below must then run
        # without one: a recording queue uses host_task whatever KT_XPU_BRIDGE says, and a
        # misdetection would otherwise only show up as a hang.
        _select_bridge(bridge_env, capture_mode)
        assert _settled_bridge_thread_count(0) == 0

    # Capture and replay outside inference mode. torch creates its generator's graph state at the first
    # capture in the process; created under inference mode, it makes every later capture outside it
    # fail ("Inplace update to inference tensor outside InferenceMode").
    with torch.no_grad():
        graph = torch.xpu.XPUGraph()
        try:
            with torch.xpu.graph(graph, stream=stream):
                assert torch.xpu.current_stream().sycl_queue == stream.sycl_queue
                moe.stage_and_run(staging, input_dev, expert_ids_dev, weights_dev)
        except (RuntimeError, NotImplementedError) as e:
            # Native recording (torch 2.14) refuses SYCL host tasks; that is the one known limitation.
            # Anything else, including the bridge's own errors (also RuntimeError), is a failure.
            if "not supported in native recording" not in str(e):
                raise
            _select_bridge(bridge_env, "l0")
            # Nothing was recorded, so the device must still take the l0 path: an eager round on another of its
            # queues starts a worker thread. (After a recorded host task it would not, see below.)
            staging.poison()
            with torch.xpu.stream(torch.xpu.Stream()):
                moe.stage_and_run(staging, input_dev, expert_ids_dev, weights_dev)
            torch.xpu.synchronize()
            _check_output(
                staging.out_dev,
                moe.reference(input_dev, expert_ids_dev, weights_dev),
                "[graph] eager after the refused capture",
            )
            assert _settled_bridge_thread_count(1) == 1, "a refused capture took the device off the l0 path"
            pytest.skip(f"torch.xpu.graph could not capture the stream-bridge sequence: {e!r}")
        assert _bridge_thread_count() == 0, "a recording queue must use host_task, not an l0 worker thread"
        # Restart in l0 mode: shutdown() forgets the mode but not the recorded host task, so the device stays pinned.
        _select_bridge(bridge_env, "l0")

        for replay in range(3):
            new_input, new_expert_ids, new_weights = _fresh_inputs()
            input_dev.copy_(new_input)
            expert_ids_dev.copy_(new_expert_ids)
            weights_dev.copy_(new_weights)
            # Poison both ends: a replay that skips the captured D2H copies runs the CPU MoE on
            # the poisoned input, and one that skips the host callbacks copies NaNs back instead.
            staging.poison()
            torch.xpu.synchronize()
            # An eager round on the replay's queue right before it. A host task has been recorded, so the device's
            # queues take the host_task path: the replay's drain cannot overtake the eager round's callback.
            eager = _Staging()
            eager.poison()
            moe.stage_and_run(eager, input_dev, expert_ids_dev, weights_dev)
            graph.replay()
            torch.xpu.synchronize()
            expected = moe.reference(new_input, new_expert_ids, new_weights)
            _check_output(eager.out_dev, expected, f"[graph] eager round before replay {replay}")
            _check_output(staging.out_dev, expected, f"[graph] replay {replay}")
        assert _bridge_thread_count() == 0, "neither the replays nor eager rounds may start an l0 worker thread"


if __name__ == "__main__":
    if _SKIP_REASON is not None:
        print(f"Skipping XPU stream bridge tests: {_SKIP_REASON}")
        raise SystemExit(0)
    raise SystemExit(pytest.main([__file__, "-q"]))
