# Qwen4-35B-A3B text inference with KT and SGLang

Install the matching KT and SGLang wheels in a fresh Linux x86-64 environment
with Python 3.11 or 3.12 and glibc 2.35 or later.

```bash
python -m pip install 'ktransformers[sglang]==0.7.3'
python -m pip check
```

Install the tokenizer files with
the checkpoint. The official tokenizer requires `tiktoken` and trusted remote
code. Use a checkpoint revision you trust.

| Checkpoint | `--kt-method` | CPU routed experts | Pinned host PLE table |
| --- | --- | --- | --- |
| [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | BF16 | Packed gate/up and down | 38.15 GiB BF16 |
| [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | FP8 | 128 × 128 block scales | 19.07 GiB FP8 with one scale |

Both variants use BF16 activations, KV cache, dense projections and shared
experts. Allow host memory for the routed weights (about 60 GiB BF16 or
30 GiB FP8 plus scales), the pinned per-layer embedding (PLE) table, loading
and runtime buffers. The GPU reads selected table rows over CUDA UVA.

## Launch on a single GPU

This example uses one CPU pool on NUMA node 0. Adjust the CPU thread count
and NUMA binding for your host. FP8 supports 1, 2 or 4 CPU pools, each with
an integral number of 128-wide blocks. Point both paths at the same local
checkpoint and set the matching method.

```bash
model=/models/Qwen4-35B-A3B
method=BF16
# For FP8, change both settings.
# model=/models/Qwen4-35B-A3B-FP8
# method=FP8

CUDA_VISIBLE_DEVICES=0 python -m sglang.launch_server \
  --model-path "$model" --kt-weight-path "$model" --kt-method "$method" \
  --kt-cpuinfer 22 --kt-threadpool-count 1 --kt-numa-nodes 0 \
  --kt-num-gpu-experts 0 --kt-expert-placement-strategy uniform \
  --moe-runner-backend triton --tp 1 --dtype bfloat16 \
  --attention-backend triton --page-size 64 --context-length 8192 \
  --max-total-tokens 16384 --max-running-requests 8 \
  --chunked-prefill-size 1024 --mem-fraction-static 0.80 \
  --disable-radix-cache --mamba-scheduler-strategy no_buffer \
  --max-mamba-cache-size 32 --disable-overlap-schedule \
  --disable-cuda-graph-padding --cuda-graph-bs 1 2 4 8 \
  --trust-remote-code --grammar-backend none --skip-server-warmup \
  --host 127.0.0.1 --port 30000
```

Only the listed decode batch sizes use CUDA Graphs. Other sizes run eagerly.
For eager-only execution replace both graph flags with `--disable-cuda-graph`.
Keep prefix caching disabled. A cache hit would also need to restore PLE
history, incomplete sparse index groups and recurrent attention state.

This path supports text with all routed experts on CPU and the shared
expert on GPU. It excludes vision, speculative decoding, GPU expert
placement, graph padding and prefill graphs.

## Check the chat endpoint

```bash
curl -fsS http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"default","messages":[{"role":"user","content":"What is 12 + 7? Answer only with the number."}],"reasoning_effort":"off","temperature":0,"max_tokens":32}'
```

The Qwen4 tokenizer accepts `off`, `low`, `high` and `xhigh`. Omit the field
to use the tokenizer default. To disable thinking you can also pass
`"chat_template_kwargs":{"enable_thinking":false}` on its own.
