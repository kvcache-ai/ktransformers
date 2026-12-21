# Autograd function for KT MoE SFT training
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import os
import time
from typing import Any

import torch

from .dist_utils import (
    _all_gather_qlens,
    _qlen_offsets,
    _dist_gather_varlen_to_rank0,
    _dist_scatter_varlen_from_rank0,
)
from . import expert_timing
from .debug_dump import dump_backward, dump_dw, dump_forward
from .gpu_offload import get_gpu_offload, gpu_experts_enabled
from .hub_io import get_hub_io
from .shm_hub import shm_hub_enabled
from .base import RETURN_BUFFER_VIEW

_KT_SFT_DEBUG = os.environ.get("KT_SFT_DEBUG", "0") == "1"

logger = logging.getLogger(__name__)


def _poison_checkpoint_cache(wrapper: Any, error: BaseException | str) -> None:
    if wrapper is None:
        return
    poison = getattr(wrapper, "poison_checkpoint_output", None)
    if poison is not None:
        poison(error)


def _clear_checkpoint_cache(wrapper: Any) -> None:
    clear = getattr(wrapper, "clear_checkpoint_output", None)
    if clear is not None:
        clear()


def _sync_rank0_exception(
    error: BaseException | None,
    *,
    device: torch.device,
    context: str,
) -> None:
    """Broadcast a rank-0-only failure before peers enter the next collective."""
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_world_size() <= 1:
        if error is not None:
            raise RuntimeError(f"{context}: {error}") from error
        return

    rank = dist.get_rank()
    encoded = (
        f"{type(error).__name__}: {error}".encode("utf-8", errors="replace")
        if rank == 0 and error is not None
        else b""
    )
    length = torch.tensor([len(encoded)], device=device, dtype=torch.int64)
    dist.broadcast(length, src=0)
    payload_length = int(length.item())
    if payload_length == 0:
        return

    if rank == 0:
        payload = torch.tensor(list(encoded), device=device, dtype=torch.uint8)
    else:
        payload = torch.empty(payload_length, device=device, dtype=torch.uint8)
    dist.broadcast(payload, src=0)
    message = bytes(payload.cpu().tolist()).decode("utf-8", errors="replace")
    synced_error = RuntimeError(f"{context}: {message}")
    if error is not None:
        raise synced_error from error
    raise synced_error


def _sync_any_rank_exception(
    error: BaseException | None,
    *,
    device: torch.device,
    context: str,
) -> None:
    """Raise the lowest-rank failure coherently on every distributed peer."""
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_world_size() <= 1:
        if error is not None:
            raise RuntimeError(f"{context}: {error}") from error
        return

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    encoded = (
        f"{type(error).__name__}: {error}".encode("utf-8", errors="replace")
        if error is not None
        else b""
    )
    local_length = torch.tensor([len(encoded)], device=device, dtype=torch.int64)
    lengths = [torch.empty_like(local_length) for _ in range(world_size)]
    dist.all_gather(lengths, local_length)
    failing_ranks = [idx for idx, value in enumerate(lengths) if int(value.item()) > 0]
    if not failing_ranks:
        return

    source = failing_ranks[0]
    payload_length = int(lengths[source].item())
    if rank == source:
        payload = torch.tensor(list(encoded), device=device, dtype=torch.uint8)
    else:
        payload = torch.empty(payload_length, device=device, dtype=torch.uint8)
    dist.broadcast(payload, src=source)
    message = bytes(payload.cpu().tolist()).decode("utf-8", errors="replace")
    synced_error = RuntimeError(f"{context} on rank {source}: {message}")
    if rank == source and error is not None:
        raise synced_error from error
    raise synced_error


def _record_cpu(layer_idx: int, kind: str, total_qlen: int, wrapper: Any) -> None:
    """Rank 0: CPU expert wall time since submission (KT_GPU_EXPERTS_TIMING_DIR)."""
    if not expert_timing.enabled():
        return
    dt = expert_timing.since(layer_idx, kind)
    if dt is None:
        return
    rows = None
    if gpu_experts_enabled():
        from .gpu_offload import _OFFLOAD

        rows = _OFFLOAD.cpu_rows(layer_idx) if _OFFLOAD is not None else None
    if rows is None:
        rows = total_qlen * int(getattr(wrapper, "num_experts_per_tok", 0))
    expert_timing.record(0, kind=kind, layer=layer_idx, rows=rows, seconds=dt, total_qlen=total_qlen)


class KTMoEFunction(torch.autograd.Function):
    """Unified autograd function for KTMoE forward/backward."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        wrapper: Any,
        lora_ref: torch.Tensor,
        hidden_size: int,
        num_experts_per_tok: int,
        layer_idx: int,
        training: bool,
        train_lora: bool,
        all_qlens: list[int] | tuple[int, ...] | None,
        cache_checkpoint_forward: bool = False,
        reuse_cached_forward: bool = False,
        gate_proj_param: torch.Tensor | None = None,
        up_proj_param: torch.Tensor | None = None,
        down_proj_param: torch.Tensor | None = None,
    ) -> torch.Tensor:

        if _KT_SFT_DEBUG:
            logging.debug(
                "KTMoEFunction.forward: layer=%d training=%s train_lora=%s",
                layer_idx,
                training,
                train_lora,
            )

        original_device = hidden_states.device
        original_dtype = hidden_states.dtype
        batch_size, seq_len, _ = hidden_states.shape
        qlen = batch_size * seq_len

        import torch.distributed as dist

        dist_on = dist.is_initialized() and dist.get_world_size() > 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        world_size = dist.get_world_size() if dist_on else 1

        ctx.use_broadcast = wrapper is None

        # ---- Sync CPU expert result and distribute ----
        if dist_on and shm_hub_enabled():
            all_qlens_list = [int(q) for q in all_qlens]
            if len(all_qlens_list) != world_size or all_qlens_list[rank] != qlen:
                raise RuntimeError(f"Rank {rank} shm-hub qlen mismatch: local={qlen}, all_qlens={all_qlens_list}")
            total_qlen = sum(all_qlens_list)
            hub_io = get_hub_io()
            use_slab = cache_checkpoint_forward or reuse_cached_forward
            forward_error = None
            if rank == 0:
                try:
                    if wrapper is None:
                        raise RuntimeError("Rank 0 does not own the KT backend")
                    if reuse_cached_forward:
                        wrapper.validate_checkpoint_output(total_qlen)
                    elif cache_checkpoint_forward:
                        with torch.profiler.record_function("kt.sft.cpu_forward_sync"):
                            cpu_view = wrapper.sync_forward(output_device=RETURN_BUFFER_VIEW)
                        _record_cpu(layer_idx, "cpu_fwd", total_qlen, wrapper)
                        slab = hub_io.checkpoint_slab(layer_idx)[:total_qlen]
                        slab.copy_(cpu_view)
                        wrapper.cache_checkpoint_output(slab, total_qlen)
                    else:
                        with torch.profiler.record_function("kt.sft.cpu_forward_sync"):
                            wrapper.sync_forward(output_device=RETURN_BUFFER_VIEW)
                except Exception as exc:
                    forward_error = exc
                    if use_slab:
                        _poison_checkpoint_cache(wrapper, exc)
            offload = (
                get_gpu_offload(hub_io, original_device, world_size) if gpu_experts_enabled() and training else None
            )
            gpu_partials = offload is not None and not reuse_cached_forward
            # Without GPU experts peers only need rank 0; with them everybody's partial.
            hub_io.signal.post(forward_error)
            if forward_error is not None:
                raise RuntimeError(
                    f"Layer {layer_idx} CPU forward synchronization failed: {forward_error}"
                ) from forward_error
            with torch.profiler.record_function("kt.sft.hub_output_wait"):
                hub_io.signal.wait(None if gpu_partials else [0], context=f"Layer {layer_idx} MoE forward outputs")
            src = hub_io.checkpoint_slab(layer_idx) if use_slab else hub_io.io("output")
            offset = _qlen_offsets(all_qlens_list)[rank]
            rows = hub_io.read_rows(src, offset, qlen, original_device)
            if gpu_partials:
                gpus = offload.gpus_with_work(layer_idx, getattr(wrapper, "num_experts", 0))
                rows = offload.combine_rows(rows, "out", gpus, offset, qlen)
                if cache_checkpoint_forward:
                    # Replay reads the combined CPU+GPU output from the slab.
                    hub_io.write_rows(hub_io.checkpoint_slab(layer_idx), rows, offset)
            output = rows.to(dtype=original_dtype).view(batch_size, seq_len, hidden_size)
            if cache_checkpoint_forward:
                dump_forward(layer_idx, rank, rows)
        elif dist_on:
            if all_qlens is None:
                all_qlens_list = _all_gather_qlens(qlen, original_device, world_size)
            else:
                all_qlens_list = [int(q) for q in all_qlens]
                if len(all_qlens_list) != world_size:
                    raise RuntimeError(f"all_qlens length mismatch: got {len(all_qlens_list)}, expected {world_size}")
            if int(all_qlens_list[rank]) != qlen:
                raise RuntimeError(f"Rank {rank} qlen mismatch: local={qlen}, all_qlens[{rank}]={all_qlens_list[rank]}")
            total_qlen = sum(all_qlens_list)

            # Rank 0 owns the backend. Synchronize its failure before peers
            # enter the output scatter.
            forward_error = None
            if rank == 0:
                try:
                    if wrapper is None:
                        raise RuntimeError("Rank 0 does not own the KT backend")
                    if reuse_cached_forward:
                        with torch.profiler.record_function("kt.sft.checkpoint_cached_cpu_moe"):
                            cpu_output = wrapper.get_checkpoint_output(total_qlen, output_device=original_device)
                    elif cache_checkpoint_forward:
                        with torch.profiler.record_function("kt.sft.cpu_forward_sync"):
                            cached_output = wrapper.sync_forward(output_device=None)
                        wrapper.cache_checkpoint_output(cached_output, total_qlen)
                        cpu_output = cached_output.to(device=original_device, non_blocking=True)
                    else:
                        with torch.profiler.record_function("kt.sft.cpu_forward_sync"):
                            cpu_output = wrapper.sync_forward(output_device=original_device)
                    cpu_output = cpu_output.to(dtype=original_dtype).view(total_qlen, hidden_size)
                    offsets = _qlen_offsets(all_qlens_list)
                    scatter_list = [
                        cpu_output[offsets[i] : offsets[i + 1]].contiguous()
                        for i in range(world_size)
                    ]
                except Exception as exc:
                    forward_error = exc
                    if cache_checkpoint_forward or reuse_cached_forward:
                        _poison_checkpoint_cache(wrapper, exc)
            else:
                scatter_list = None
            _sync_rank0_exception(
                forward_error,
                device=original_device,
                context=f"Layer {layer_idx} CPU forward synchronization failed",
            )

            output_flat = _dist_scatter_varlen_from_rank0(
                rank0_chunks=scatter_list,
                all_qlens=all_qlens_list,
                rank=rank,
                world_size=world_size,
                feature_shape=(hidden_size,),
                device=original_device,
                dtype=original_dtype,
            )
            output = output_flat.view(batch_size, seq_len, hidden_size)
            del output_flat
        elif wrapper is not None:
            # Single-GPU: sync directly
            try:
                if reuse_cached_forward:
                    with torch.profiler.record_function("kt.sft.checkpoint_cached_cpu_moe"):
                        cpu_output = wrapper.get_checkpoint_output(qlen, output_device=original_device)
                elif cache_checkpoint_forward:
                    with torch.profiler.record_function("kt.sft.cpu_forward_sync"):
                        cached_output = wrapper.sync_forward(output_device=None)
                    wrapper.cache_checkpoint_output(cached_output, qlen)
                    cpu_output = cached_output.to(device=original_device, non_blocking=True)
                else:
                    with torch.profiler.record_function("kt.sft.cpu_forward_sync"):
                        cpu_output = wrapper.sync_forward(output_device=original_device)
                output = cpu_output.view(batch_size, seq_len, hidden_size).to(dtype=original_dtype)
            except Exception as exc:
                if cache_checkpoint_forward or reuse_cached_forward:
                    _poison_checkpoint_cache(wrapper, exc)
                raise
        else:
            # Broadcast-only rank (no wrapper)
            output = torch.empty(batch_size, seq_len, hidden_size, device=original_device, dtype=original_dtype)

        ctx.wrapper = wrapper
        ctx.hidden_size = hidden_size
        ctx.qlen = qlen
        ctx.batch_size = batch_size
        ctx.seq_len = seq_len
        ctx.original_device = original_device
        ctx.original_dtype = original_dtype
        ctx.weights_shape = topk_weights.shape
        ctx.weights_dtype = topk_weights.dtype
        ctx.weights_device = topk_weights.device
        ctx.dist_on = dist_on
        ctx.world_size = world_size
        ctx.all_qlens = all_qlens_list if dist_on else None
        ctx.num_experts_per_tok = num_experts_per_tok
        ctx.layer_idx = layer_idx
        ctx.cache_checkpoint_forward = bool(cache_checkpoint_forward)
        ctx.reuse_cached_forward = bool(reuse_cached_forward)

        # Store base weight param references for gradient flow in full mode
        ctx.full_weight_grad = (
            wrapper is not None and getattr(wrapper, "_full_weight_grad", False) and gate_proj_param is not None
        )
        ctx.authoritative_optimizer_grads = bool(
            wrapper is not None and getattr(wrapper, "_uses_authoritative_optimizer_grads", False)
        )

        # Save a sentinel tensor so non-reentrant checkpoint's saved_tensors
        # hooks can intercept it.  When backward accesses ctx.saved_tensors,
        # the checkpoint unpack hook triggers a full recompute of the decoder
        # layer — which re-runs the MoE forward with save_for_backward=True,
        # populating the C++ cache BEFORE this backward proceeds.
        # Without this, MoE backward runs before the recompute (MoE comes
        # after attention in forward order → its backward runs first), and
        # the C++ cache is empty when first-forward cache-skip is active.
        ctx.save_for_backward(hidden_states.new_empty(()))

        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        import torch.distributed as dist

        dist_on = ctx.dist_on
        rank = dist.get_rank() if dist.is_initialized() else 0

        # Trigger checkpoint recompute before the CPU wrapper waits for BufferB.
        recompute_error = None
        try:
            with torch.profiler.record_function("kt.sft.checkpoint_recompute"):
                _ = ctx.saved_tensors
        except Exception as exc:
            recompute_error = exc

        retained_cache = ctx.cache_checkpoint_forward or ctx.reuse_cached_forward
        if retained_cache and dist_on:
            try:
                _sync_any_rank_exception(
                    recompute_error,
                    device=ctx.original_device,
                    context=f"Layer {ctx.layer_idx} checkpoint recompute failed",
                )
            except Exception as exc:
                _poison_checkpoint_cache(ctx.wrapper, exc)
                raise
        elif recompute_error is not None:
            if retained_cache:
                _poison_checkpoint_cache(ctx.wrapper, recompute_error)
            raise recompute_error

        qlen = ctx.qlen
        hidden_size = ctx.hidden_size
        batch_size = ctx.batch_size
        seq_len = ctx.seq_len
        world_size = ctx.world_size
        num_experts_per_tok = ctx.num_experts_per_tok

        if _KT_SFT_DEBUG:
            logging.debug(
                "KTMoEFunction.backward: layer=%d dist_on=%s qlen=%d",
                getattr(ctx, "layer_idx", -1),
                dist_on,
                qlen,
            )

        if dist_on:
            all_qlens = getattr(ctx, "all_qlens", None)
            if all_qlens is None or len(all_qlens) != world_size:
                all_qlens = _all_gather_qlens(qlen, ctx.original_device, world_size)
            else:
                all_qlens = [int(q) for q in all_qlens]
            if int(all_qlens[rank]) != qlen:
                raise RuntimeError(
                    f"Backward qlen mismatch on rank {rank}: local={qlen}, all_qlens[{rank}]={all_qlens[rank]}"
                )

            grad_out_flat = grad_output.view(qlen, hidden_size).contiguous()

        if dist_on and shm_hub_enabled():
            hub_io = get_hub_io()
            offsets = _qlen_offsets(all_qlens)
            total_qlen = offsets[-1]
            write_error = None
            try:
                hub_io.write_rows(hub_io.io("grad_output"), grad_out_flat, offsets[rank])
            except Exception as exc:
                write_error = exc
            try:
                with torch.profiler.record_function("kt.sft.hub_grad_output_rendezvous"):
                    hub_io.signal.rendezvous(write_error, context=f"Layer {ctx.layer_idx} MoE grad_output rows")
            except Exception as exc:
                if rank == 0 and (ctx.cache_checkpoint_forward or ctx.reuse_cached_forward):
                    _poison_checkpoint_cache(ctx.wrapper, exc)
                raise

            offload = get_gpu_offload(hub_io, ctx.original_device, world_size) if gpu_experts_enabled() else None
            num_experts = int(getattr(ctx.wrapper, "num_experts", 0))
            if offload is not None and num_experts == 0:
                # Peers own no backend; the published plan carries the expert count.
                num_experts = int(offload.plan(ctx.layer_idx, 0).numel())
            dw_scale = 1.0 / world_size
            authoritative_grad_published = False
            backward_error = None
            if rank == 0:
                try:
                    if ctx.wrapper is None:
                        raise RuntimeError("Rank 0 does not own the KT backend")
                    expert_timing.mark(ctx.layer_idx, "cpu_bwd")
                    if offload is None:
                        with torch.profiler.record_function("kt.sft.cpu_backward"):
                            ctx.wrapper.backward(
                                hub_io.io("grad_output")[:total_qlen],
                                output_device=RETURN_BUFFER_VIEW,
                                optimizer_grad_scale=dw_scale,
                            )
                    else:
                        with torch.profiler.record_function("kt.sft.cpu_backward_submit"):
                            ctx.wrapper.submit_backward_async(
                                hub_io.io("grad_output")[:total_qlen],
                                output_device=RETURN_BUFFER_VIEW,
                                optimizer_grad_scale=dw_scale,
                            )
                        gpu_error = None
                        try:
                            if getattr(
                                ctx.wrapper, "_last_accumulate_optimizer_grads", False
                            ) and offload.gpus_with_work(ctx.layer_idx, num_experts):
                                raise NotImplementedError("KT_GPU_EXPERTS does not support gradient accumulation yet")
                            t0 = time.perf_counter()
                            with torch.profiler.record_function("kt.sft.gpu_experts_backward"):
                                n_e, n_rows = offload.backward(ctx.layer_idx, total_qlen, num_experts, dw_scale)
                            if n_e:
                                expert_timing.record(
                                    rank,
                                    kind="gpu_bwd",
                                    layer=ctx.layer_idx,
                                    experts=n_e,
                                    rows=n_rows,
                                    seconds=time.perf_counter() - t0,
                                    total_qlen=total_qlen,
                                )
                        except Exception as exc:
                            gpu_error = exc
                        with torch.profiler.record_function("kt.sft.cpu_backward_sync"):
                            ctx.wrapper.sync_backward()
                        if gpu_error is not None:
                            raise gpu_error
                        # Earlier GPU gradients remain live until the next optimizer window.
                        if not getattr(ctx.wrapper, "_last_accumulate_optimizer_grads", False):
                            offload.clear_stale_gpu_grads(ctx.layer_idx, num_experts)
                    _record_cpu(ctx.layer_idx, "cpu_bwd", total_qlen, ctx.wrapper)
                    authoritative_grad_published = ctx.authoritative_optimizer_grads
                except Exception as exc:
                    backward_error = exc
                    if ctx.cache_checkpoint_forward or ctx.reuse_cached_forward:
                        _poison_checkpoint_cache(ctx.wrapper, exc)
                finally:
                    try:
                        _clear_checkpoint_cache(ctx.wrapper)
                    except Exception as clear_exc:
                        if backward_error is None:
                            backward_error = clear_exc
                        _poison_checkpoint_cache(ctx.wrapper, clear_exc)
                if backward_error is not None and authoritative_grad_published:
                    ctx.wrapper.release_authoritative_optimizer_grads()
            elif offload is not None:
                try:
                    t0 = time.perf_counter()
                    with torch.profiler.record_function("kt.sft.gpu_experts_backward"):
                        n_e, n_rows = offload.backward(ctx.layer_idx, total_qlen, num_experts, dw_scale)
                    if n_e:
                        expert_timing.record(
                            rank,
                            kind="gpu_bwd",
                            layer=ctx.layer_idx,
                            experts=n_e,
                            rows=n_rows,
                            seconds=time.perf_counter() - t0,
                            total_qlen=total_qlen,
                        )
                except Exception as exc:
                    backward_error = exc
            # (A) rank 0: CPU backward done; peers: dx/da partials written.
            hub_io.signal.post(backward_error)
            if backward_error is not None:
                raise RuntimeError(f"Layer {ctx.layer_idx} MoE backward failed: {backward_error}") from backward_error
            try:
                with torch.profiler.record_function("kt.sft.hub_grad_input_wait"):
                    hub_io.signal.wait([0], context=f"Layer {ctx.layer_idx} CPU backward")
                gpus: list[int] = []
                if offload is not None:
                    # (B) dW lands after C++ lazy clearing; everyone done before rows are read.
                    flush_error = None
                    try:
                        with torch.profiler.record_function("kt.sft.gpu_experts_dw_flush"):
                            offload.flush_dw(ctx.layer_idx)
                    except Exception as exc:
                        flush_error = exc
                    hub_io.signal.rendezvous(flush_error, context=f"Layer {ctx.layer_idx} GPU expert dW flush")
                    gpus = offload.gpus_with_work(ctx.layer_idx, num_experts)
                gi_rows = hub_io.read_rows(hub_io.io("grad_input"), offsets[rank], qlen, ctx.original_device)
                gw_rows = hub_io.read_rows(hub_io.io("grad_weights"), offsets[rank], qlen, ctx.weights_device)
                if gpus:
                    gi_rows = offload.combine_rows(gi_rows, "dx", gpus, offsets[rank], qlen)
                    gw_rows = offload.combine_rows(gw_rows, "da", gpus, offsets[rank], qlen)
                grad_input = gi_rows.to(dtype=ctx.original_dtype).view(batch_size, seq_len, hidden_size)
                # Match the NCCL path, which rounds routing-weight grads to BF16.
                grad_weights = gw_rows.to(dtype=torch.bfloat16).view(ctx.weights_shape).to(dtype=ctx.weights_dtype)
                dump_backward(ctx.layer_idx, rank, gi_rows, gw_rows)
                if rank == 0:
                    if getattr(ctx.wrapper, "is_packed_full_weight", False):
                        raise RuntimeError(
                            "KT_DEBUG_DUMP_DIR dump_dw is not supported when kt_full_weight_storage='packed'"
                        )
                    dump_dw(
                        ctx.layer_idx,
                        (ctx.wrapper.grad_gate_proj_buf, ctx.wrapper.grad_up_proj_buf, ctx.wrapper.grad_down_proj_buf),
                        offload.plan(ctx.layer_idx, num_experts) if offload is not None else None,
                    )
            except Exception:
                if rank == 0 and authoritative_grad_published:
                    ctx.wrapper.release_authoritative_optimizer_grads()
                raise

        elif dist_on:
            gathered_go = _dist_gather_varlen_to_rank0(
                grad_out_flat,
                all_qlens=all_qlens,
                rank=rank,
                world_size=world_size,
            )
            authoritative_grad_published = False

            def close_published_authoritative_window() -> None:
                nonlocal authoritative_grad_published
                if not (rank == 0 and authoritative_grad_published and ctx.wrapper is not None):
                    return
                try:
                    ctx.wrapper.release_authoritative_optimizer_grads()
                except Exception:
                    logger.exception(
                        "Failed to close authoritative optimizer-gradient window after distributed backward error"
                    )
                finally:
                    authoritative_grad_published = False

            backward_error = None
            if rank == 0:
                try:
                    if ctx.wrapper is None:
                        raise RuntimeError("Rank 0 does not own the KT backend")
                    all_go = torch.cat(gathered_go, dim=0)
                    total_qlen = int(all_go.shape[0])

                    with torch.profiler.record_function("kt.sft.cpu_backward"):
                        # Rank 0 computes one dWeight over every rank's gathered
                        # rows. Match DDP averaging at the C++ gradient producer
                        # so grad clipping and GAS both observe normalized values.
                        backward_out = ctx.wrapper.backward(
                            all_go,
                            output_device=ctx.original_device,
                            optimizer_grad_scale=1.0 / world_size,
                        )
                    authoritative_grad_published = ctx.authoritative_optimizer_grads
                    if isinstance(backward_out, tuple) and len(backward_out) == 2:
                        all_grad_input, all_grad_weights = backward_out
                    elif isinstance(backward_out, tuple) and len(backward_out) == 3:
                        all_grad_input, _, all_grad_weights = backward_out
                    else:
                        raise ValueError("KTMoEWrapper.backward returned unexpected format.")

                    all_grad_input = all_grad_input.to(dtype=ctx.original_dtype).view(total_qlen, hidden_size)
                    all_grad_weights = all_grad_weights.to(dtype=torch.bfloat16).view(
                        total_qlen, num_experts_per_tok
                    )

                    offsets = _qlen_offsets(all_qlens)
                    scatter_gi = [
                        all_grad_input[offsets[i] : offsets[i + 1]].contiguous() for i in range(world_size)
                    ]
                    scatter_gw = [
                        all_grad_weights[offsets[i] : offsets[i + 1]].contiguous() for i in range(world_size)
                    ]
                except Exception as exc:
                    backward_error = exc
                    close_published_authoritative_window()
                    if ctx.cache_checkpoint_forward or ctx.reuse_cached_forward:
                        _poison_checkpoint_cache(ctx.wrapper, exc)
                finally:
                    try:
                        _clear_checkpoint_cache(ctx.wrapper)
                    except Exception as clear_exc:
                        if backward_error is None:
                            backward_error = clear_exc
                        _poison_checkpoint_cache(ctx.wrapper, clear_exc)
                        close_published_authoritative_window()
            else:
                scatter_gi = None
                scatter_gw = None
            _sync_rank0_exception(
                backward_error,
                device=ctx.original_device,
                context=f"Layer {ctx.layer_idx} CPU backward failed",
            )

            try:
                grad_input_flat = _dist_scatter_varlen_from_rank0(
                    rank0_chunks=scatter_gi,
                    all_qlens=all_qlens,
                    rank=rank,
                    world_size=world_size,
                    feature_shape=(hidden_size,),
                    device=ctx.original_device,
                    dtype=ctx.original_dtype,
                )
                grad_weights_flat = _dist_scatter_varlen_from_rank0(
                    rank0_chunks=scatter_gw,
                    all_qlens=all_qlens,
                    rank=rank,
                    world_size=world_size,
                    feature_shape=(num_experts_per_tok,),
                    device=ctx.weights_device,
                    dtype=torch.bfloat16,
                )
                grad_input = grad_input_flat.view(batch_size, seq_len, hidden_size)
                grad_weights = grad_weights_flat.view(ctx.weights_shape).to(dtype=ctx.weights_dtype)
            except Exception:
                close_published_authoritative_window()
                raise

        elif not ctx.use_broadcast:
            # ---- Single-GPU path ----
            grad_output_flat = grad_output.view(qlen, hidden_size)
            try:
                with torch.profiler.record_function("kt.sft.cpu_backward"):
                    if ctx.authoritative_optimizer_grads:
                        backward_out = ctx.wrapper.backward(
                            grad_output_flat,
                            output_device=ctx.original_device,
                            optimizer_grad_scale=1.0,
                        )
                    else:
                        backward_out = ctx.wrapper.backward(
                            grad_output_flat,
                            output_device=ctx.original_device,
                        )
                if isinstance(backward_out, tuple) and len(backward_out) == 2:
                    grad_input, grad_weights = backward_out
                elif isinstance(backward_out, tuple) and len(backward_out) == 3:
                    grad_input, _, grad_weights = backward_out
                else:
                    raise ValueError("KTMoEWrapper.backward returned unexpected format.")
                grad_input = grad_input.view(batch_size, seq_len, hidden_size).to(dtype=ctx.original_dtype)
                grad_weights = grad_weights.to(dtype=torch.bfloat16)
            except Exception as exc:
                if ctx.cache_checkpoint_forward or ctx.reuse_cached_forward:
                    _poison_checkpoint_cache(ctx.wrapper, exc)
                if ctx.authoritative_optimizer_grads and ctx.wrapper is not None:
                    try:
                        ctx.wrapper.release_authoritative_optimizer_grads()
                    except Exception:
                        logger.exception(
                            "Failed to close authoritative optimizer-gradient window after local backward error"
                        )
                raise
            finally:
                try:
                    _clear_checkpoint_cache(ctx.wrapper)
                except Exception:
                    if ctx.authoritative_optimizer_grads and ctx.wrapper is not None:
                        try:
                            ctx.wrapper.release_authoritative_optimizer_grads()
                        except Exception:
                            logger.exception(
                                "Failed to close authoritative optimizer-gradient window "
                                "after checkpoint cache cleanup error"
                            )
                    raise
        else:
            # No wrapper, no dist — shouldn't happen in normal flow
            grad_input = torch.zeros(
                batch_size, seq_len, hidden_size, device=ctx.original_device, dtype=ctx.original_dtype
            )
            grad_weights = torch.zeros(ctx.weights_shape, device=ctx.weights_device, dtype=ctx.weights_dtype)

        # Trigger async repack for next MoE layer in backward order
        next_bwd = getattr(ctx.wrapper, "_next_backward_wrapper", None)
        repack_submit_error = None
        if (not dist_on or rank == 0) and next_bwd is not None and getattr(next_bwd, "share_backward_bb", False):
            try:
                with torch.profiler.record_function("kt.sft.submit_backward_repack"):
                    next_bwd.submit_backward_repack()
            except Exception as exc:
                repack_submit_error = exc
                if ctx.authoritative_optimizer_grads and ctx.wrapper is not None:
                    try:
                        ctx.wrapper.release_authoritative_optimizer_grads()
                    except Exception:
                        logger.exception(
                            "Failed to close authoritative optimizer-gradient window after repack submission error"
                        )
        if dist_on:
            _sync_rank0_exception(
                repack_submit_error,
                device=ctx.original_device,
                context=f"Layer {ctx.layer_idx} backward repack submission failed",
            )
        elif repack_submit_error is not None:
            raise repack_submit_error

        # Legacy backends still use PyTorch AccumulateGrad.  AMXBF16_SFT
        # publishes the C++ buffers directly as Parameter.grad, so returning
        # them here would create a second giant copy and an aten::add_.
        if ctx.full_weight_grad and ctx.wrapper is not None and not ctx.authoritative_optimizer_grads:
            grad_gate_proj = ctx.wrapper.grad_gate_proj_buf
            grad_up_proj = ctx.wrapper.grad_up_proj_buf
            grad_down_proj = ctx.wrapper.grad_down_proj_buf
        else:
            grad_gate_proj = None
            grad_up_proj = None
            grad_down_proj = None

        return (
            grad_input,
            None,
            grad_weights,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            grad_gate_proj,
            grad_up_proj,
            grad_down_proj,
        )
