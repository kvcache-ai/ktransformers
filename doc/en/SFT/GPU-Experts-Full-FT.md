# Fine-Tuning GLM-4.5-Air with On-Demand GPU Experts

This tutorial demonstrates how to fine-tune GLM-4.5-Air using LLaMA-Factory and KTransformers with on-demand GPU experts. During training, KT assigns busy routed experts to GPUs while keeping their parameters and optimizer state in CPU memory. This can improve throughput when CPU expert computation becomes the bottleneck.

The examples use `zai-org/GLM-4.5-Air` in BF16 on a single server with **8 GPUs, 64 CPU worker threads, and 2 CPU thread pools**. Adjust the CPU settings for your hardware. Use **full-parameter training with gradient accumulation set to 1** for GPU placement on every microbatch.

## Table of Contents

- [Prerequisites](#prerequisites)
- [Step 1: Download Model Weights](#step-1-download-model-weights)
- [Step 2: Prepare the Dataset](#step-2-prepare-the-dataset)
- [Step 3: Configure Training](#step-3-configure-training)
- [Step 4: Start Training](#step-4-start-training)
- [Recommended Parameters](#recommended-parameters)
- [Troubleshooting](#troubleshooting)
- [Additional Resources](#additional-resources)

## Prerequisites

Before starting, ensure you have:

1. **A Linux x86-64 server** with glibc 2.35 or later, Python 3.11 or 3.12, a CPU with AVX-512 BF16 or AMX BF16, and eight NVIDIA GPUs with native BF16 support.
2. **Sufficient host RAM and shared memory.** GLM-4.5-Air needs approximately **400 GB of shared memory for expert weights and gradients**, plus buffers and activations. The 5090 reference server has approximately 1.5 TiB RAM. A `/dev/shm` limit of 512 GiB is a starting point, provided enough physical RAM is available.
3. **Persistent storage** for the original model, environment, and training output. Allow roughly 500 GiB for the BF16 model, one weight-only output, and working space; additional checkpoints need more.

Check the machine before installing:

```bash
nvidia-smi
lscpu
free -h
df -h /dev/shm .
```

For containers, configure shared memory when creating the container, for example with `--shm-size=512g`. All training processes must share the same `/dev/shm` mount. Increasing this limit does not increase physical RAM.

### Install the training environment

The [KTransformers 0.7.3 release](https://github.com/kvcache-ai/ktransformers/releases/tag/v0.7.3) includes on-demand GPU experts in the `kt-kernel` wheel. The `sft` extra installs the matching kernel, PyTorch and training packages. No source build is required.

Create a fresh virtual environment on persistent storage. For Python 3.12, replace `python3.11` with `python3.12`. Run the rest of the tutorial from this directory in the same terminal.

```bash
mkdir kt-gpu-experts-tutorial
cd kt-gpu-experts-tutorial
python3.11 -m venv .venv
source .venv/bin/activate
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1

python -m pip install --upgrade pip
python -m pip install 'ktransformers[sft]==0.7.3'
python -m pip check
```

Verify the package versions, GPU expert imports and native BF16 support on GPUs 0–7:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python - <<'PY'
from importlib.metadata import version

import torch
from kt_kernel.sft import gpu_offload, shm_hub
from accelerate.utils.dataclasses import KTransformersPlugin

for package in ('ktransformers', 'kt-kernel'):
    installed = version(package)
    print(package, installed)
    assert installed == '0.7.3', f'Expected {package}==0.7.3, found {installed}'

print('GPU experts:', gpu_offload.__file__)
print('Shared-memory hub:', shm_hub.__file__)
print('CUDA:', torch.version.cuda, 'GPUs:', torch.cuda.device_count())
assert torch.cuda.is_available() and torch.cuda.device_count() >= 8
for device in range(8):
    with torch.cuda.device(device):
        assert torch.cuda.is_bf16_supported(including_emulation=False), f'GPU {device} lacks native BF16'
PY
```

## Step 1: Download Model Weights

Download the original BF16 checkpoint. If you already have the complete model, skip this command.

```bash
hf download zai-org/GLM-4.5-Air \
  --local-dir /path/to/GLM-4.5-Air
```

**Note:** Replace `/path/to/GLM-4.5-Air` with your actual model directory throughout this tutorial. Use the BF16 checkpoint, not an FP8 or GGUF variant.

## Step 2: Prepare the Dataset

This example uses [Alpaca Cleaned](https://huggingface.co/datasets/yahma/alpaca-cleaned), an instruction-following dataset. You can replace it with your own data using the same `instruction`, `input`, and `output` fields.

```bash
mkdir -p data configs outputs
hf download yahma/alpaca-cleaned alpaca_data_cleaned.json \
  --repo-type dataset --local-dir ./data
```

Create **`data/dataset_info.json`** to register the dataset with LLaMA-Factory:

```json
{
  "alpaca_cleaned": {
    "file_name": "alpaca_data_cleaned.json",
    "formatting": "alpaca",
    "columns": {
      "prompt": "instruction",
      "query": "input",
      "response": "output"
    }
  }
}
```

## Step 3: Configure Training

Create two YAML files: one for the training task and one for multi-GPU execution.

### Training configuration

Save the following as **`configs/glm-full.yaml`**:

```yaml
model_name_or_path: /path/to/GLM-4.5-Air
stage: sft
do_train: true
finetuning_type: full
flash_attn: sdpa

# Dataset
dataset_dir: ./data
dataset: alpaca_cleaned
template: glm4_moe
cutoff_len: 4096
packing: false
train_on_prompt: false
preprocessing_num_workers: 1
dataloader_num_workers: 0

# Output: the launch command supplies a new output directory
output_dir: ./outputs/glm-full
logging_steps: 1
save_strategy: 'no'
save_only_model: true
overwrite_output_dir: false
report_to: none

# Training
per_device_train_batch_size: 1
gradient_accumulation_steps: 1
num_train_epochs: 1.0
learning_rate: 1.0e-5
lr_scheduler_type: cosine
warmup_ratio: 0.03
optim: adamw_torch
max_grad_norm: 1.0
bf16: true
pure_bf16: true
disable_gradient_checkpointing: false
use_reentrant_gc: false
seed: 42
data_seed: 42
ddp_timeout: 1800

# KTransformers
use_kt: true
kt_cpu_activation: retain
kt_config:
  kt_backend: auto
  kt_expert_weight_format: bf16
  kt_num_gpu_experts: 0
  kt_num_threads: 64
  kt_tp_enabled: true
  kt_threadpool_count: 2
  kt_max_cache_depth: 2
  kt_share_backward_bb: true
```

Keep `kt_cpu_activation: retain` and gradient checkpointing enabled. Set `kt_num_threads` to your CPU worker budget and `kt_threadpool_count` to the number of NUMA nodes on your server.

**Important:** `kt_num_gpu_experts: 0` is intentional. It controls static placement. KT schedules on-demand experts separately.

### Multi-GPU configuration

Save the following as **`configs/fsdp2-8gpu.yaml`**:

```yaml
compute_environment: LOCAL_MACHINE
distributed_type: FSDP
fsdp_config:
  fsdp_auto_wrap_policy: TRANSFORMER_BASED_WRAP
  fsdp_transformer_layer_cls_to_wrap: Glm4MoeDecoderLayer
  fsdp_cpu_ram_efficient_loading: true
  fsdp_offload_params: false
  fsdp_reshard_after_forward: true
  fsdp_state_dict_type: FULL_STATE_DICT
  fsdp_version: 2
machine_rank: 0
mixed_precision: bf16
num_machines: 1
num_processes: 8
rdzv_backend: static
same_network: true
use_cpu: false
```

Keep all KT settings in the training YAML. Accelerate handles GPU process launching and FSDP2; KT manages the routed experts in CPU memory.

## Step 4: Start Training

KT enables on-demand GPU experts by default for BF16 Full training with legacy weights and non-reentrant GPU gradient checkpointing. Both CPU activation policies work. The job needs an initialized single-node process group with multiple CUDA ranks (`LOCAL_WORLD_SIZE=WORLD_SIZE`) and enough free shared memory for the weights, gradients and buffers. Other configurations keep their existing defaults, including LoRA and Hybrid.

Keep `gradient_accumulation_steps: 1` and leave `KT_SHM_HUB` and `KT_GPU_EXPERTS` unset for automatic selection. To measure a baseline with GPU experts disabled, uncomment the `export KT_GPU_EXPERTS=0` line below. For hub-only mode, set `KT_SHM_HUB=1` after the `unset` commands. Use the same settings on every rank.

Launch training on GPUs 0–7:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export USE_KT=1
unset KT_SHM_HUB KT_GPU_EXPERTS
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
unset KT_GPU_EXPERTS_TOPK KT_GPU_EXPERTS_LAYERS
unset FORCE_TORCHRUN USE_MCA USE_MEGATRON_BRIDGE USE_V1
unset FSDP_ACTIVATION_CHECKPOINTING ACCELERATE_GRADIENT_ACCUMULATION_STEPS
# export KT_GPU_EXPERTS=0

export KT_SHM_TAG="glm-full-$(date +%Y%m%d-%H%M%S)-$$"
export KT_RUN_DIR="$PWD/outputs/$KT_SHM_TAG"
export KT_GPU_EXPERTS_TIMING_DIR="$KT_RUN_DIR/expert-timing"
mkdir "$KT_RUN_DIR" || exit 1

set -o pipefail
accelerate launch --config_file configs/fsdp2-8gpu.yaml --main_process_port 0 \
  --no_python "$VIRTUAL_ENV/bin/llamafactory-cli" train configs/glm-full.yaml \
  output_dir="$KT_RUN_DIR" \
  2>&1 | tee "$KT_RUN_DIR/train.log"
```

`USE_KT=1` lets Accelerate handle multi-process launching without LLaMA-Factory starting another launcher. The global batch size is **8**: eight GPUs × one sample per GPU × one accumulation step.

For a short first run, append `max_steps=3 cutoff_len=512` after `output_dir="$KT_RUN_DIR"` and before the log redirection. Each launch should use a new `KT_SHM_TAG` and output directory.

### Check training progress

The log should show training steps, loss, and gradient norms. Model loading and shared-memory setup can take time before the first step.

To confirm GPU experts participated in both forward and backward computation, inspect the timing files:

```bash
python - <<'PY'
import json
import os
from collections import Counter
from pathlib import Path

counts = Counter(
    json.loads(line)['kind']
    for path in Path(os.environ['KT_GPU_EXPERTS_TIMING_DIR']).glob('rank*.jsonl')
    for line in path.read_text().splitlines()
)
print(dict(counts))
print('GPU experts active:', counts['gpu_fwd'] > 0 and counts['gpu_bwd'] > 0)
PY
```

**Note:** short inputs may stay entirely on the CPU. `cutoff_len: 4096` is a length limit, not padding to 4096 tokens. Alpaca examples are often short; use representative long sequences when evaluating the performance benefit.

### Training output

After training, the result is saved in `$KT_RUN_DIR`. Keep the ordinary model/config/tokenizer files together with **`kt_full_experts.index.json`** and its referenced expert shard files.

`save_strategy: 'no'` disables periodic checkpoints; LLaMA-Factory still saves the final model. This example saves weights only. For resumable training, set `save_only_model: false`, choose `save_strategy: steps` and `save_steps`, and reserve space for the additional checkpoints.

## Recommended Parameters

| Parameter | Recommended setting | Usage |
| --- | --- | --- |
| `KT_SHM_HUB` / `KT_GPU_EXPERTS` | Unset | Select automatically. Set both to `1` only to force the existing manual path. |
| `gradient_accumulation_steps` | `1` | An explicit `ACCELERATE_GRADIENT_ACCUMULATION_STEPS` other than `1` disables automatic selection. If gradients are already accumulated at runtime, subsequent microbatches use CPU experts until gradients are reset. |
| `kt_cpu_activation` | `retain` | Retain CPU activations to avoid a second expert forward. Omit this option to recompute with less host memory. |
| `disable_gradient_checkpointing` / `use_reentrant_gc` | Both `false` | Use KT's non-reentrant checkpoint path. |
| `cutoff_len` | `4096`; reduce for a first run or OOM | Longer actual sequences can benefit more from GPU expert computation. |
| `kt_num_threads` / `kt_threadpool_count` | `64` / `2` in this example | Adjust for available CPU cores and NUMA nodes. |
| `KT_GPU_EXPERTS_TIMING_DIR` | A directory per run | Record expert activity. Unset it after checking the setup to avoid diagnostic logging overhead. |
| `KT_GPU_EXPERTS_TOPK` | Unset | Use automatic placement. A fixed count is useful for diagnosis. |

The default scheduler coefficients were calibrated on the RTX 5090 reference server. Other machines can tune `KT_GPU_EXPERTS_C_CPU`, `KT_GPU_EXPERTS_C_GPU`, `KT_GPU_EXPERTS_P`, and `KT_GPU_EXPERTS_Q` using per-layer timings. Start with the defaults and compare performance on your own workload.

## Troubleshooting

**The GPU expert modules cannot be imported**

Run `python -m pip show ktransformers kt-kernel` and check that both packages are version `0.7.3` in the active virtual environment. If you previously installed a kernel from source, [install the training environment](#install-the-training-environment) in a fresh directory and repeat the checks.

**No GPU expert activity appears**

Check the `KT on-demand GPU experts` startup log, shared memory and launcher settings. The scheduler may choose CPU for every expert. For short inputs, try `export KT_GPU_EXPERTS_TOPK=8` after the `unset` commands and before launching a new run. This assigns up to eight active experts per layer across all GPUs. Run `unset KT_GPU_EXPERTS_TOPK` afterward to restore automatic scheduling.

**Shared-memory allocation or `cudaHostRegister` fails**

Check `free -h`, `df -h /dev/shm`, container memory limits, and `ulimit -l`. All processes must share the same memory mount and tag. After a crash, remove a leftover `/dev/shm/<tag>` only after confirming all owning processes have exited and no mappings remain.

**CUDA out of memory**

Reduce `cutoff_len` or per-device batch size, and remove any forced expert count. Keep gradient accumulation at **1**. Host-memory exhaustion requires separate attention: reducing sequence length does not remove the fixed expert-weight and optimizer-state cost.

**Checkpointing or gradient accumulation error**

Use the checkpoint settings from the training YAML above. Do not add `gradient_checkpointing: true`, `gradient_checkpointing_kwargs`, or an FSDP activation-checkpointing setting. Keep `kt_cpu_activation: retain` and `gradient_accumulation_steps: 1`.

## Additional Resources

- [GLM-4.5-Air Model Card](https://huggingface.co/zai-org/GLM-4.5-Air)
- [Alpaca Cleaned Dataset](https://huggingface.co/datasets/yahma/alpaca-cleaned)
- [KTransformers Fine-Tuning Cookbook](./KTransformers-Fine-Tuning_Cookbook.md)
- [PR #2297: On-Demand GPU Experts](https://github.com/kvcache-ai/ktransformers/pull/2297)
