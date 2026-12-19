# 用 Intel CPU、iGPU 和 NPU 加速 MoE 推理

本教程在 Ubuntu 24.04 x86-64 上，从源码安装 KTransformers（KT）和 SGLang，
启动 Qwen3.5-35B-A3B-GPTQ-Int4，发送第一条请求，再用同一份输入判断 NPU 是否参与、是否提速。
只需本仓库和公开依赖，不需要额外的测试仓库。所有命令使用 **Bash**。

**先选目标**：已有带 NPU 的 KT 扩展和模型？先在服务终端[检查 NPU 运行环境](#npu-runtime)，再[启动服务](#start)。
只用 CPU + NPU 而不构建 SYCL 的用户请参阅 [VNNI + NPU](Intel-NPU-VNNI-Prefill_zh.md)。
第一次安装按顺序执行；已装好的驱动不要重复安装。只想运行 iGPU、不需要 NPU 时，
请改读 [iGPU 源码安装](Intel-iGPU-Installation_zh.md)和 [XMX 使用说明](Intel-iGPU_zh.md)。

## 1. 选择后端和检查硬件

五种模式都需要 **NVIDIA 独显** 运行 Attention 等算子及每层固定的 0–7 号专家。
下表只描述其余专家。Prefill 是处理输入、准备生成第一个 token 的阶段；decode 是后续逐个生成的阶段。
NPU 只在 prefill 时按路由选取负载高的专家，不是独立推理设备。

| 本文模式名 | Prefill 使用的硬件 | Decode | 可分流到 NPU 的实际块长（token） |
|---|---|---|---|
| `vnni-packed` | CPU（AVX-VNNI） | CPU | 不分流 |
| `vnni-npu` | CPU + NPU | CPU | 512、1024、2048 |
| `xmx` | iGPU（XMX 矩阵单元） | iGPU | 不分流 |
| `xmx-npu` | iGPU + NPU | iGPU | 1024、2048 |
| `tri` | iGPU + NPU + CPU（小专家） | iGPU | 1024、2048 |

验证平台：Core Ultra 7 356H（Panther Lake）、Intel iGPU `0xb0a0`、Intel NPU、
RTX 5060 Laptop 8 GiB、32 GiB 系统内存、8 GiB swap。模型文件约 23 GiB，另需 Python 环境、
编译与缓存空间。这是验证配置，不是最低要求。三路调度按本机核编号调优，需要进程可用的
逻辑 CPU 至少 12 个且支持 AVX-VNNI。其他拓扑先对比 `xmx` 和 `xmx-npu`。

```bash
uname -mr
lscpu | grep -E 'Model name|avx_vnni'
nproc
free -h
df -h "$HOME"
```

## 2. 安装驱动和编译工具

### NVIDIA 显卡与 Intel 核显

1. 按 [NVIDIA Linux 安装指南](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/)
   为 Ubuntu 配置兼容的 NVIDIA 驱动和 CUDA 软件源。安装 Toolkit（含 `nvcc`），
   不能只装 PyTorch 的 CUDA 运行库。
2. 按 [Intel 客户端 GPU 安装指南](https://dgpu-docs.intel.com/driver/client/overview.html)
   配置支持本机核显的内核和图形软件源。新平台不要仅根据包名判断旧版驱动能否识别设备。
3. 按 [Intel oneAPI APT 指南](https://www.intel.com/content/www/us/en/docs/oneapi-toolkit/installation-guide-linux/latest/install-oneapi-toolkit-with-apt.html)
   添加 oneAPI 软件源。下列命令假定这些源已配置；如更新了内核或驱动，请先重启再检查设备。

```bash
sudo apt-get update
sudo apt-get install -y build-essential git curl cmake ninja-build pkg-config \
  libnuma-dev libhwloc-dev libtbb12 libze-dev libze1 libze-intel-gpu1 intel-opencl-icd \
  intel-oneapi-compiler-dpcpp-cpp cuda-toolkit-13-2
```

```bash
export PATH="/usr/local/cuda/bin:$PATH"
source /opt/intel/oneapi/setvars.sh --force
nvidia-smi
nvcc --version
icpx --version
sycl-ls
ls -l /dev/dri/renderD* /dev/accel/accel*
id -nG
```

`nvidia-smi` 应显示独显，`sycl-ls` 应有 Intel 的 `[level_zero:gpu]`，仅有 OpenCL 不够。
本机验证过 CUDA Toolkit 13.2、oneAPI DPC++ 2026.2.1、Level Zero loader 1.24.0。
如设备属 `render` 组且当前用户无权限，执行 `sudo usermod -aG render "$USER"`，退出登录后重新登录。
不要用 root 运行服务。

### Intel NPU：内核、固件和用户态库

- **没有 `/dev/accel/accel0`**：先检查 BIOS 中 NPU 是否启用，按
  [Intel Linux NPU 驱动说明](https://github.com/intel/linux-npu-driver)核对系统内核、`intel_vpu` 驱动及固件。
  按发行版或 [Intel 发布页](https://github.com/intel/linux-npu-driver/releases)说明安装匹配的固件和驱动，重启并检查设备权限。
  下面的用户态库不能代替内核驱动或固件。
- **有设备节点**：还需要 NPU 的 Level Zero 驱动和编译器。已在系统安装时跳过下方解包，
  直接做第 3 节的设备检查。不要混用多套运行库。

可选：本机已有可用内核和固件，使用 [Intel v1.39.1](https://github.com/intel/linux-npu-driver/releases/tag/v1.39.1)
的 Ubuntu 24.04 amd64 包，只解出两个用户态库包，不修改系统。其他系统请用匹配的发行包。
以下命令在临时目录下载、校验后解包；任何一步失败都应先处理错误。

```bash
(
  set -e
  cd "$(mktemp -d)"
  file=linux-npu-driver-v1.39.1.20261119-44517102376-ubuntu2404.tar.gz
  curl -fL "https://github.com/intel/linux-npu-driver/releases/download/v1.39.1/$file" -o "$file"
  echo "884a461b152281f259cd6759a8ae17a77968712b939543607360ec562d4741fc  $file" | sha256sum -c -
  tar -xzf "$file"
  for pkg in intel-level-zero-npu_*.deb intel-driver-compiler-npu_*.deb; do
    dpkg-deb -x "$pkg" "$HOME/.local/opt/kt-npu-1.39.1"
  done
)
```

## 3. 创建 Python 环境并检查设备

准备好 [Conda](https://docs.conda.io/projects/conda/en/stable/user-guide/install/linux.html)。
以下版本与本教程的 SGLang 源码配套。`cu128` 是 [PyTorch 安装包](https://pytorch.org/get-started/previous-versions/)
的运行库版本，不是本机 `nvcc` 的版本。`sgl-kernel` 提供原生模块，不要同时安装 `sgl-kernel-kt`。

```bash
conda create -n kt-intel python=3.11 pip -y
conda activate kt-intel
python -m pip install torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install openvino==2026.4.1 sgl-kernel==0.3.21
```

<a id="npu-runtime"></a>

### 每次启动前：在服务终端检查 NPU 运行环境

**在启动 SGLang 的同一个 Bash 终端**执行。已安装 KT 也需要这一步。
其他终端或测试脚本设置的库路径不会自动传到当前终端。

```bash
conda activate kt-intel
export PATH="/usr/local/cuda/bin:$PATH"
source /opt/intel/oneapi/setvars.sh --force
export MODEL="$HOME/models/Qwen3.5-35B-A3B-GPTQ-Int4"
```

按 NPU 用户态库的安装方式二选一：

- **已安装到系统库目录**：跳过下面的路径设置，直接做 OpenVINO 检查。
- **解包到个人目录**：执行下面的命令。默认路径仅对应第 2 节的解包操作。
  已有其他安装时，把第一行改成**直接包含下列库文件**的目录，不是解包根目录或 OpenVINO 的 `cmake` 目录。

```bash
NPU_LIB="$HOME/.local/opt/kt-npu-1.39.1/usr/lib/x86_64-linux-gnu"
ls -l "$NPU_LIB/libze_intel_npu.so.1" "$NPU_LIB/libopenvino_intel_npu_compiler.so" &&
  export LD_LIBRARY_PATH="$NPU_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

如果 `ls` 报错，先修正路径，不要继续启动。可用
`find "$HOME/.local" -name libze_intel_npu.so.1 -print` 查找已解包的库。

**两种安装方式都要检查**：不仅要能枚举 NPU，还要能创建与 KT 相同的 NPU 上下文。

```bash
python - <<'PY'
import sys, torch, openvino as ov
print(sys.executable, torch.__version__, ov.__version__)
assert torch.cuda.is_available(), "PyTorch 无法使用 CUDA"
print(torch.cuda.get_device_name(0))
core = ov.Core()
devices = core.available_devices
print("OpenVINO:", devices)
if not any(d.split(".")[0] == "NPU" for d in devices):
    sys.exit("未发现 Intel NPU，请检查当前终端的 LD_LIBRARY_PATH、驱动和设备权限")
print("NPU 上下文:", core.get_default_context("NPU").get_device_name())
PY
```

看到 `NPU 上下文: NPU` 才继续混合模式。仅出现 `CPU`、`GPU.0`、`GPU.1` 不表示有 NPU。
OpenVINO 的 Python 包提供构建所需的 CMake 配置，但不安装系统 NPU 驱动。

## 4. 从源码安装并验证 KT

已有本仓库的用户进入仓库根目录即可。首次安装用下面的命令；若在评审未合入的 PR，
请先切换到包含本教程的 PR 分支或提交，再初始化对应子模块。可在克隆后执行
`git fetch origin pull/编号/head && git switch --detach FETCH_HEAD`（将“编号”替换为实际 PR 号）。

```bash
git clone https://github.com/kvcache-ai/ktransformers.git
cd ktransformers
```

```bash
export OpenVINO_DIR="$(python -c 'import pathlib, openvino; print(pathlib.Path(openvino.__file__).parent / "cmake")')"
ls "$OpenVINO_DIR/OpenVINOConfig.cmake" && \
  CPUINFER_USE_INTEL_NPU=1 ./install.sh --sycl
```

根目录的 `install.sh` 自动初始化子模块并安装 kt-kernel 和 SGLang。
`--sycl` 构建 iGPU 和 CPU 内核；`CPUINFER_USE_INTEL_NPU=1` 才会额外编入 NPU 支持。
只执行一次上述完整安装即可切换五种模式。不要设置 `CPUINFER_USE_CUDA=1`，它与 `--sycl` 互斥，
但 SGLang 仍通过 CUDA 使用独显。不要单独安装上游 SGLang 覆盖此版本。

```bash
python -m pip check
python - <<'PY'
from importlib.metadata import version
from kt_kernel import kt_kernel_ext as e
print(version("kt-kernel"), version("sglang-kt"), e.__file__)
assert e.moe.SYCLXMXGPTQInt4_MOE.implementation_revision() >= 7
for cls in (e.moe.SYCLXMXGPTQInt4_MOE, e.moe.AVXVNNI256GPTQInt4Packed_MOE):
    assert hasattr(cls, "enable_hot_npu_prefill"), cls
print("XMX 和 VNNI packed 均已编入 NPU 接口")
PY
```

## 5. 下载并检查模型

以下命令使用 [Qwen 发布的 GPTQ INT4 权重](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-GPTQ-Int4)。
已有模型可跳过下载，将 `MODEL` 改为本地目录。不要用 BF16、FP8、AWQ、GGUF 或 OpenVINO IR 替代。

```bash
hf download Qwen/Qwen3.5-35B-A3B-GPTQ-Int4 \
  --revision 3af5ca2972faf6de1fd6f4efc4d8d319ca751e8b --local-dir "$MODEL"
```

```bash
python - <<'PY'
import json, os
from pathlib import Path
p = Path(os.environ["MODEL"])
c = json.loads((p / "config.json").read_text())
q = c["quantization_config"]
assert c["model_type"] == "qwen3_5_moe" and c["text_config"]["num_hidden_layers"] == 40
assert (q["quant_method"], q["bits"], q["group_size"], q["sym"], q["desc_act"]) == ("gptq", 4, 128, True, False)
files = set(json.loads((p / "model.safetensors.index.json").read_text())["weight_map"].values())
missing = [f for f in files | {"tokenizer.json"} if not (p / f).is_file()]
assert not missing, missing
print(p, "权重分片数:", len(files))
PY
```

<a id="start"></a>

## 6. 启动服务（终端 A）

**只选一个基础后端**：以 iGPU 为主选 6.1，以 CPU 为主选 6.2。
直接运行是基线；要加速 prefill，去掉对应 `export` 行开头的 `#` 即可，下面的启动参数不用改。
`KT_*` 是环境变量，不是 SGLang 命令行参数。开关要在启动前设置，运行中修改不会生效。

在干净的 Bash 终端完成[第 3 节的环境初始化](#npu-runtime)，确认 `MODEL` 指向可信的模型目录。
**使用 NPU 时，先在终端 A 确认 NPU 上下文创建成功**。即使 NPU 初始化失败，服务仍可能用本地后端正常返回文本。
以下是两种后端共用的运行设置，每个终端执行一次：

```bash
export KT_GPTQ_DROP_CACHE=1 MALLOC_ARENA_MAX=2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export SGLANG_DISABLE_CUDNN_CHECK=1 SGLANG_MAMBA_CONV_DTYPE=float16
```

示例允许执行模型代码，使用 SGLang 默认地址 `127.0.0.1:30000`。
切换模式时按 Ctrl+C 停服，等显存释放后再启动。**重新注释不会清除已导出的变量**，请用下文的 `unset` 或换新终端。
`KT_GPTQ_DROP_CACHE=1` 是可选的内存优化，提示系统回收干净的权重文件缓存，可能增加其他进程的读盘。

### 6.1 以 iGPU（XMX）为基础

先设置本机验证过的 Level Zero 路径和 XMX 配置。三种模式都使用相同的低内存分配策略：

```bash
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu
export SYCL_UR_USE_LEVEL_ZERO_V2=0 UR_L0_USE_IMMEDIATE_COMMANDLISTS=0
export KT_SYCL_XMX_PROFILE=panther-lake KT_SYCL_XMX_LOW_MEMORY=1
```

**纯 XMX** 保留两行注释；**XMX + NPU** 只打开第一行；**三路** 同时打开两行。

```bash
# export KT_SYCL_NPU_PREFILL=hot      # 加 NPU：分担负载高的专家
# export KT_SYCL_XMX_VNNI_PREFILL=1  # 再加 CPU：用 VNNI 处理小专家，依赖上一行

python -m sglang.launch_server \
  --model "$MODEL" --kt-weight-path "$MODEL" \
  --kt-method SYCL_GPTQ_INT4 --kt-cpuinfer 8 --cuda-graph-bs 1 \
  --kt-threadpool-count 1 --kt-num-gpu-experts 8 \
  --dtype float16 --attention-backend triton \
  --chunked-prefill-size 2048 --max-prefill-tokens 4096 \
  --max-running-requests 1 --max-total-tokens 8192 --context-length 8192 \
  --mem-fraction-static 0.9 --disable-radix-cache --disable-shared-experts-fusion \
  --watchdog-timeout 1200 --random-seed 20261212 --trust-remote-code
```

从三路退回双路用 `unset KT_SYCL_XMX_VNNI_PREFILL`；
恢复纯 XMX 用 `unset KT_SYCL_XMX_VNNI_PREFILL KT_SYCL_NPU_PREFILL`。

### 6.2 以 CPU（VNNI packed）为基础

不使用 iGPU 时，跳过 6.1。在完成公共设置的终端中使用下面的命令。
与 XMX 相比，换用 `GPTQ_INT4`、12 个 CPU 线程并关闭 CUDA 图。

**纯 VNNI packed** 保留注释；**VNNI + NPU** 打开这一行即可。

```bash
export KT_GPTQ_INT4_BACKEND=packed
# export KT_VNNI_NPU_PREFILL=hot  # 加 NPU：分担负载高的专家

python -m sglang.launch_server \
  --model "$MODEL" --kt-weight-path "$MODEL" \
  --kt-method GPTQ_INT4 --kt-cpuinfer 12 --disable-cuda-graph \
  --kt-threadpool-count 1 --kt-num-gpu-experts 8 \
  --dtype float16 --attention-backend triton \
  --chunked-prefill-size 2048 --max-prefill-tokens 4096 \
  --max-running-requests 1 --max-total-tokens 8192 --context-length 8192 \
  --mem-fraction-static 0.9 --disable-radix-cache --disable-shared-experts-fusion \
  --watchdog-timeout 1200 --random-seed 20261212 --trust-remote-code
```

恢复纯 VNNI packed 用 `unset KT_VNNI_NPU_PREFILL` 并重启。两个后端的 NPU 开关不能混用。

**两种后端的共同限制**：保持默认 uniform 放置、单请求、单 NUMA 池和 TP/PP/DP 均为 1。
不要开启动态专家更新、投机解码、延迟专家、EPLB 或分段 CUDA 图。

<a id="trace"></a>

### 6.3 可选：查看每个 prefill 块的硬件分工

使用任一 NPU 混合模式时，启动服务前加一行：

```bash
export KT_INTEL_NPU_TRACE=1
```

在服务终端搜索 `[KT Hybrid Prefill]`。每个完整走过 40 层的多 token 块输出一行到标准错误，
不记录输入文本、token ID 或专家 ID。SGLang 启动预热也可能产生统计行；请与同一时刻的服务端
`Prefill batch, #new-token` 日志对照。纯后端和单 token decode 不输出。默认关闭；
测性能前用 `unset KT_INTEL_NPU_TRACE` 并重启。

**判断三路是否生效，看 `tri_layers` 而不是 `workers ready`。** 下面是一次 2453-token
对话的日志节选（省略部分字段）。第一块的 40 层都有 XMX、NPU 和 VNNI 共同计算，
剩余 405 个 token 不满足块长要求，只用 XMX 计算主机侧专家：

```text
[KT Hybrid Prefill] tokens=2048 layers=40 hybrid_layers=40 tri_layers=40 skipped_layers=0 fallback_layers=0 ... XMX_rows=403199 ... NPU_rows=162579 ... VNNI_rows=66541 ...
[KT Hybrid Prefill] tokens=405 layers=40 hybrid_layers=0 tri_layers=0 skipped_layers=40 fallback_layers=0 ... XMX_rows=125200 ... NPU_rows=0 ... VNNI_rows=0 unsupported_chunk_size=40 ...
```

- `hybrid_layers`：成功合并 NPU 结果的层数。`tri_layers` 是其中三种设备都有有效路由的层数，双路时为 0。
- `*_experts`：逐层累加该设备处理的非空专家数。`*_rows`：实际 token–专家路由数，
  不含填充和独显专家。一个 token 可路由到多个专家，行数不是输入长度，也不代表耗时。
- `skipped_layers`：正常跳过的层数。原因包括块长不支持（`unsupported_chunk_size`）、
  路由未达分流阈值（`no_plan`）、内存或 swap 保护（`memory_guard`）、请求池正忙（`pool_busy`）和输入不适用（`ineligible`）。
- `fallback_layers`：初始化失败（`init_failed`）、混合路径已禁用或未就绪（`disabled`）、
  NPU 推理或合并失败后本地重算（`retry`）的层数。被丢弃的任务不计入成功分流。

**如果 2048-token 块一直显示 `NPU_rows=0`**，先看 `init_failed` 和 `disabled`。
XMX 在首个符合条件的块才初始化 NPU；若初始化失败，后续块可能只显示 `disabled=40`。
向前查找第一条 `[KT Intel NPU]` 初始化错误。若有 `Level zero backend is not found`，
先按[运行环境检查](#npu-runtime)修正库路径，再**重启服务**。只改运行库路径不需要重新编译 KT。

## 7. 发送第一条请求（终端 B）

首次启动可能需要编译内核。等终端 A 显示服务就绪后，在另一个终端执行：

```bash
curl --fail http://127.0.0.1:30000/health
curl --fail http://127.0.0.1:30000/generate \
  -H 'Content-Type: application/json' \
  -d '{"text":"中国的首都是","sampling_params":{"temperature":0,"max_new_tokens":32}}'
```

健康检查应返回 HTTP 200，生成结果应含 `text` 和 `meta_info`。**短请求只验证服务能生成文本，
不会触发 NPU。** 保持终端 A 的服务运行，接着测长输入。

## 8. 验证分流并测量首 token 延迟（终端 B）

以下客户端直接调用 `/generate`。它用本地 tokenizer 构造固定长度输入，先预热两次，
再跑三次，排除图编译时间。每次用服务端返回的 token 数检查输入、输出及缓存。
在终端 B 激活同一个 Python 环境，`MODEL` 与终端 A 一致。测量期间不要运行其他 NPU 任务。

```bash
conda activate kt-intel
export MODEL="$HOME/models/Qwen3.5-35B-A3B-GPTQ-Int4"
python - <<'PY'
import json, os, statistics, time
from pathlib import Path
import requests
from tokenizers import Tokenizer

n = 2048  # 也可分别测试 512、1024、4096
tok = Tokenizer.from_file(os.path.join(os.environ["MODEL"], "tokenizer.json"))
text = "".join(f"第{i}站收到{i*17%91}件包裹。Calculate the daily total for station {i}.\n" for i in range(400))
ids = tok.encode(text, add_special_tokens=False).ids[:n]
assert len(ids) == n
payload = {"input_ids": ids, "stream": True,
           "sampling_params": {"temperature": 0, "max_new_tokens": 5, "ignore_eos": True}}
counter = Path("/sys/class/accel/accel0/device/npu_busy_time_us")

def busy():
    try:
        return int(counter.read_text())
    except (OSError, ValueError):
        return None

times = []
for i in range(5):
    before = busy()
    first = last = None
    start = time.perf_counter()
    with requests.post("http://127.0.0.1:30000/generate", json=payload,
                       stream=True, timeout=600) as response:
        response.raise_for_status()
        for line in response.iter_lines(chunk_size=1):
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            last = json.loads(data)["meta_info"]
            if first is None and last["completion_tokens"] > 0:
                assert last["completion_tokens"] == 1, "未单独收到首 token"
                first = time.perf_counter() - start
    after = busy()
    assert first and last["completion_tokens"] == 5, last
    assert last["prompt_tokens"] == n and last["cached_tokens"] == 0, last
    delta = "未知" if None in (before, after) or after < before else f"{(after-before)/1000:.1f} ms"
    print("预热" if i < 2 else "实测", f"TTFT={first*1000:.1f} ms, NPU busy={delta}")
    if i >= 2:
        times.append(first)
t = statistics.median(times)
print(f"{n} tokens: TTFT 中位数 {t*1000:.1f} ms，等效 prefill {n/t:.1f} token/s")
PY
```

**如何判断结果**：

- 终端 A 应有 `Created SYCL_XMX_GPTQ_INT4_MOE` 或 `Created AVXVNNI256_GPTQ_INT4_PACKED_MOE`。
  `hot layer … ready` 只表示准备就绪。三路还要看到 `XMX + NPU + VNNI workers ready`，
  它说明 CPU 线程池已就绪，不保证每层都有 CPU 任务。可用[分流统计](#trace)确认实际参与的层数。
- 查看**正式请求**的 NPU busy 增量。计数器是整台设备的；在无人共享 NPU 时，
  纯后端应接近零，混合组长请求应有增长。返回“未知”不能推断未使用 NPU。
  块长合格仍取决于实际路由；512 token 在两种 XMX 混合模式下仍走本地。
- 出现 `initialization failed`、`retrying on the local backend` 或 `using XMX + NPU without VNNI` 时，
  不能把结果算作目标混合模式成功。即便有 busy 增量，失败的结果也可能被丢弃重算。
- 按第 6 节逐个打开开关，分别对比 `xmx → xmx-npu → tri` 和 `vnni-packed → vnni-npu`，每次只运行一个服务。
  更换模式后重做预热和实测。加速比 = 纯后端 TTFT 中位数 / 混合后端 TTFT 中位数，
  大于 1 才是加速。TTFT 含客户端到首 token 的开销，并非纯算子时间。差距小时交换启动顺序复测。

### 如何看待参考数据

本机历史整模型测试的 TTFT 中位数（ms，越低越好）。测试使用多条固定输入，
与上面的单条示例不同，不能要求逐项复现。

| 输入 token | VNNI packed | VNNI + NPU | XMX | XMX + NPU + VNNI |
|---:|---:|---:|---:|---:|
| 1024 | 1539.3 | 989.2 | 586.9 | 568.0 |
| 2048 | 2914.5 | 1589.8 | 1073.1 | 1020.7 |
| 4096 | 5863.1 | 3156.1 | 2206.7 | 2025.7 |

NPU 不加速 decode，长输出的端到端收益可能很小。NPU 和本地量化路径的数值并不等价，
贪心生成也可能不同。样本数、精度测试及硬件回归命令见
[VNNI + NPU](Intel-NPU-VNNI-Prefill_zh.md) 和 [XMX 双路及三路](Intel-NPU-Prefill_zh.md)。

## 9. 常见问题

| 现象 | 处理方法 |
|---|---|
| `icpx`、`sycl-ls` 或 `libiomp5.so` 找不到 | 在**当前终端**执行第 3 节的初始化。安装脚本中的 `source` 不会修改父终端。 |
| 找不到 `level_zero/ze_api.h` 或 `OpenVINOConfig.cmake` | 安装 `libze-dev`；检查第 4 节的 `OpenVINO_DIR` 来自当前 Python，而不是另一个环境。 |
| 有设备节点但 OpenVINO 不列出 NPU | 在服务终端[检查库路径和 NPU 上下文](#npu-runtime)，再检查 `render` 权限、驱动与固件是否匹配。 |
| 找不到 `accelerate-kt` 开发版 | 确认已切换到包含本教程的源码并同步子模块。若当前 KT 扩展已验证通过，运行 `./install.sh sglang --sycl` 重新导出安装；不要修改子模块或临时构建目录。 |
| `No module named sgl_kernel` 或找不到 `ninja` | 激活服务环境，检查 `python -m pip show sgl-kernel` 和 `command -v ninja`，按第 2、3 节补齐。 |
| 没有 `enable_hot_npu_prefill` | 停止服务，确认 `e.__file__` 加载的是新扩展。重新设置 `OpenVINO_DIR`，运行 `CPUINFER_USE_INTEL_NPU=1 ./install.sh kt-kernel --sycl`，重启 Python。 |
| 已预热但没有分流或频繁回退 | 先用 2048 token 检查日志与 `free -h`。初始化需至少 5120 MiB 可用内存，运行时至少 4096 MiB；若启用 swap，剩余需至少 2304 MiB，且相对基线增长不得超过 1000 MiB。 |
| 三路退回双路 | 检查 `nproc`、`taskset -pc $$`、AVX-VNNI 和绑核失败日志。先运行 `xmx-npu` 确认双路正常。 |
