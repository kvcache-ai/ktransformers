# Intel NPU 与 iGPU 混合专家 prefill

首次配置 Intel NPU？请从[混合推理入门：安装、启动与分流验证](Intel-Hybrid-Inference_zh.md)开始。

如果主机侧使用 CPU VNNI packed 而不是 iGPU，参见
[Intel NPU 与 CPU VNNI packed 混合专家 prefill](Intel-NPU-VNNI-Prefill_zh.md)。

这是默认关闭的实验性 prefill 后端，面向 Panther Lake 上的
Qwen3.5-35B-A3B-GPTQ-Int4，要求对称 GPTQ INT4、group 128 和
`desc_act=false`。每层逻辑专家 0–7 固定驻留 NVIDIA GPU。仅指定
`--kt-num-gpu-experts 8`，保持默认 uniform 放置，不设置比例或动态更新。
主机侧默认由 iGPU XMX 计算。NPU 只参与 prefill，不参与 decode。

**建议先测三路**：下方命令用 NPU 处理路由最集中的专家，CPU VNNI 处理一批
小专家，剩余专家走 XMX。只在 Core Ultra 7 356H 的核编号上验证过三路调度；
其他拓扑请先用双路。所有模式均要求单请求、TP/PP/DP 为 1、单 NUMA pool，
不启用投机解码、延迟专家、分段 CUDA 图或 EPLB。

## 如何分流

- 两个分流开关均不设置：纯 XMX（仍保留 NVIDIA 端的计算）。
- `KT_SYCL_NPU_PREFILL=hot`：40 层均按当前块的实际路由选专家，
  从 8–255 号专家中按行数降序选择。只用能容纳它的最小静态容量，槽满则跳过。
  行数指分到该专家的 token 数。双路下，2048-token 块每个专家至少 160 行、
  最多 8 个、总计至少 768 行；1024-token 块每个专家至少 96 行、最多 5 个、
  总计至少 384 行。两档均须占主机侧路由至少 5%。
- 额外设置 `KT_SYCL_XMX_VNNI_PREFILL=1` 开启三路，仅支持 hot，预算见下文。

双路 hot 使用本机校准的耗时估计（微秒），不是实时计时。XMX 剩余时间约为
`2100 + 1.02 × 剩余主机路由行数`，NPU 每增加一个专家约增加
`1050 + 0.55 × 静态容量`。预计再加一个专家会让 NPU 不早于当前 XMX 完成时停止。
XMX 比 CPU VNNI 更快，且分流时需在 CPU 上把 XMX 分块权重及 scale 转回 N-major
布局，因此只分流少数高负载专家。hot 借用只读权重视图，不常驻第二份模型。

OpenVINO 使用 128、256、512、1024、2048 行的静态图，最多两个请求同时在飞。
hot 直接写入各请求预绑定的权重张量，CPUInfer 按 32 个 token 一组并行合并，
以 FP32 加权累加、统一舍入为 BF16。NPU 图的 FP16 输入输出与 XMX 的 INT8
计算路径并不等价。仅按实际块长分流，符合条件的尾块也可参与；其他块长和 decode 均沿用 XMX。
原生调用若输入输出内存重叠或要求增量累加，直接走本地后端，不进行混合分流。

## 从源码安装

先准备 Intel iGPU 的源码构建环境。参见 [Intel iGPU 源码安装](Intel-iGPU-Installation_zh.md)。
再安装本机 Intel NPU 的内核驱动、固件及用户态运行库。当前用户需能访问
`/dev/accel/accel0` 和 Intel GPU 的对应 render node。安装 Level Zero
开发文件及带 NPU 插件的 OpenVINO Runtime SDK。用于构建的
`OpenVINO_DIR` 应指向包含 `OpenVINOConfig.cmake` 的目录。本机验证使用
OpenVINO 2026.4.1。

在已激活的 Python 环境和 KT 仓库根目录执行以下命令。

```bash
CPUINFER_USE_INTEL_NPU=1 OpenVINO_DIR=/path/to/openvino/cmake ./install.sh --sycl
```

构建完成后可检查扩展是否包含混合入口。

```bash
python -c 'from kt_kernel import kt_kernel_ext as e; assert hasattr(e.moe.SYCLXMXGPTQInt4_MOE, "enable_hot_npu_prefill")'
```

## 启动与验证

在服务终端先[检查 NPU 运行库和 OpenVINO 上下文](Intel-Hybrid-Inference_zh.md#npu-runtime)。
仅编译了 NPU 接口不代表运行时可以使用 NPU。

可选：启动前设置 `export KT_INTEL_NPU_TRACE=1`，查看[每个 prefill 块的分流统计](Intel-Hybrid-Inference_zh.md#trace)。
`NPU_rows` 只统计成功合并的路由，默认关闭日志。

下面的三路配置只捕获单请求 decode 的 CUDA 图；若需关闭，
把 `--cuda-graph-bs 1` 替换为 `--disable-cuda-graph`。
启用 NPU 时，XMX 使用共享工作区及
Level Zero 512 KiB host VMM 权重分配。下面的运行时设置选择已经实测的
Level Zero 路径。多 Intel GPU 的环境应确认 SYCL 选择的是目标 iGPU。

```bash
source /opt/intel/oneapi/setvars.sh --force
MODEL=/path/to/Qwen3.5-35B-A3B-GPTQ-Int4

KT_SYCL_XMX_PROFILE=panther-lake \
KT_SYCL_NPU_PREFILL=hot KT_SYCL_XMX_VNNI_PREFILL=1 \
ONEAPI_DEVICE_SELECTOR=level_zero:gpu \
KT_GPTQ_DROP_CACHE=1 MALLOC_ARENA_MAX=2 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
SYCL_UR_USE_LEVEL_ZERO_V2=0 \
UR_L0_USE_IMMEDIATE_COMMANDLISTS=0 \
SGLANG_DISABLE_CUDNN_CHECK=1 \
SGLANG_MAMBA_CONV_DTYPE=float16 \
python -m sglang.launch_server \
  --model "$MODEL" \
  --kt-weight-path "$MODEL" \
  --kt-method SYCL_GPTQ_INT4 \
  --host 127.0.0.1 \
  --port 30000 \
  --kt-cpuinfer 8 \
  --kt-threadpool-count 1 \
  --kt-num-gpu-experts 8 \
  --tensor-parallel-size 1 \
  --dtype float16 \
  --attention-backend triton \
  --chunked-prefill-size 2048 \
  --max-prefill-tokens 4096 \
  --max-running-requests 1 \
  --max-total-tokens 8192 \
  --context-length 8192 \
  --mem-fraction-static 0.9 \
  --disable-radix-cache \
  --cuda-graph-bs 1 \
  --disable-shared-experts-fusion \
  --watchdog-timeout 1200 \
  --trust-remote-code
```

本机默认 Level Zero V2 路径曾在首次提交 SYCL 任务时崩溃，以上示例使用已验证的
旧路径。`KT_GPTQ_DROP_CACHE=1` 可选，每两层提示内核回收模型分片的干净文件缓存，
可能增加重新读盘并影响其他共享分片的进程。建议先发送完整 2048-token 请求预热：
`[KT Intel NPU] XMX hot layer … ready` 只代表权重视图就绪，首次 1024 或 2048 行的块还需
初始化 NPU、编译图和预热请求池。

驱动如导出 `/sys/class/accel/accel0/device/npu_busy_time_us`，NPU 独占时可检查
请求前后的计数差。初始化失败、推理失败或 NPU 输出非有限时，使用原始路由在 XMX
上计算。初始化至少需要 5120 MiB 可用内存，运行时低于 4096 MiB 则跳过分流。配置了 swap 时，剩余 swap 至少 2304 MiB，相对初始化
基线增长不能超过 1000 MiB。hot 在权重加载后的首次符合块长要求时建立基线。

对比整模型性能时，保留相同的模型、专家放置、prefill 块大小和请求配置。
只去掉 `KT_SYCL_XMX_VNNI_PREFILL` 并重启即为双路。纯 XMX 对照还需去掉
`KT_SYCL_NPU_PREFILL` 并设置 `KT_SYCL_XMX_LOW_MEMORY=1`，以保持相同的
XMX 分配策略。此开关需要带 NPU 的扩展。两组保持相同的 CUDA 图设置。
检查流式 TTFT、decode ITL、固定续写 logprob 及内存峰值。

在上述 oneAPI 和 Level Zero 环境、NPU 空闲且计数器可读时可执行硬件回归：

```bash
SYCL_UR_USE_LEVEL_ZERO_V2=0 UR_L0_USE_IMMEDIATE_COMMANDLISTS=0 ONEAPI_DEVICE_SELECTOR=level_zero:gpu \
KT_TEST_XMX_NPU=1 python -m pytest -q kt-kernel/test/test_vnni_npu_hardware.py
```

## 三路调度与 CPU 亲和性

按创建线程池时允许的逻辑 CPU 编号升序，跳过前两个，将 10 个 VNNI 工作线程
分别绑定到接下来 10 个 CPU。在本机全核可用时为 CPU 2–11（2 个 P 核、8 个 E 核）。
这不是按核类型自动调优，不改变其他线程的亲和性。若允许的逻辑 CPU 不足 12 个、
不支持 AVX-VNNI、绑核或建池失败，记录原因并保留双路。
启动首个符合条件的块后，日志应出现 `XMX + NPU + VNNI workers ready`。
这只是线程池就绪，不表示每层都使用了三路。

实际块长为 1024 或 2048、且该层满足 NPU 分流条件时，NPU 先挑热门专家，
CPU 从剩余专家中选择最多 38 个，其他交给 XMX。排序分数为有效行数加上两倍
XMX 16 行 down tile 的空行数，优先减少填充。512 和 decode 不分流。
NVIDIA 专家放置不变。建议仍使用 2048 的服务块上限，恰好 1024 行的尾块也能受益。

| 实际块长 | CPU 单专家行数 | CPU 每层预算 | NPU 专家上限 |
|---:|---:|---:|---:|
| 1024 | 1–48 | 240 | 6 |
| 2048 | 1–64 | 310 | 10 |

每个 CPU 专家消耗 `ceil(行数 / 8) + 2` 个预算单位，额外两单位估算读权重和解包的
成本。超出剩余预算则跳过，选好后按行数降序派发。预算沿用原有 8 行计量单位，
并非内核实际分块。三路模式下 NPU 单专家耗时估算调整为
`820 + 0.45 × 静态容量` 微秒；双路仍用原估算和 5/8 个专家上限。
这些是针对本机的经验参数，不是实时计时反馈。

CPU 内核直接读取 XMX 的分块 INT4 权重，每组 128 个元素量化激活，以
AVX-VNNI 做点积、FP32 累加。各线程独立计算完整专家，不使用 TP 的共享输出
工作区。CPU 结果经过 BF16 舍入后放入 FP16 槽，与 NPU 一起合并，不再遍历
一次完整输出。与纯 XMX 不是逐位等价实现。关闭该选项不分配额外线程及其工作区。

## 单请求解码图的限制

只有 XMX hot 模式（双路或三路）允许使用 `--cuda-graph-bs 1`，且要求
`--chunked-prefill-size 2048`。VNNI + NPU 要求关闭 CUDA Graph。

这是 SGLang 的 CUDA Graph，不是 SYCL 图，`KT_SYCL_XMX_GRAPH` 仍须为 0
或不设置。SGLang 必须在捕获前通过 `KTMoEWrapper.set_capture_batch_sizes`
注册单行缓冲区，让回调引用的地址在不同长度 prefill 之间保持有效。图重放的是
单行 XMX 的提交与等待回调及独显计算，输入、路由和权重系数每步更新。多行
prefill 仍走原来的动态调度，NPU 不参与 decode。启动时检查
`Capture cuda graph bs [1]`，长生成时检查 `Decode batch` 的 `cuda graph: True`，
多行预填充应为 False。版本不匹配或更看重首 token 时恢复 `--disable-cuda-graph`。

在前面的硬件回归命令中同时设置 `KT_TEST_XMX_NPU=1 KT_TEST_XMX_CUDA_GRAPH=1`
可验证 CUDA 重放，需要额外的 NVIDIA GPU。双路和三路各换 64 组单行输入、
路由及权重，中间插入一次 2048 行混合 prefill。本机 128 组重放输出与直接调用
XMX 的 BF16 输出逐位相同，重放期间 NPU busy 计数未增加。

## 本机整模型对照（2026-12-14）

Core Ultra 7 356H、32 GiB RAM、RTX 5060 Laptop 8 GiB，同一份带 NPU 的扩展。
按纯 XMX、三路、三路、纯 XMX 启动服务，均使用低内存分配、8 个 CPUInfer
线程、2048 的块上限、单请求 CUDA 解码图。每次启动预热两次，再将固定 token ID
正反序各测一次，贪心生成 5 或 129 token，缓存命中为零。表中为客户端流式
首 token 延迟中位数（ms），不含启动、编译和预热。加速按每对请求的
纯 XMX / 三路时间比取几何均值计算，并非纯算子吞吐。

| 输入 token | 请求对数 | 纯 XMX | XMX + NPU + VNNI | 等效速度提升 |
|---:|---:|---:|---:|---:|
| 1024 | 8 | 586.9 | 568.0 | 3.8% |
| 2048 | 8 | 1073.1 | 1020.7 | 5.7% |
| 4096 | 4 | 2206.7 | 2025.7 | 8.6% |

20 对均缩短首 token 延迟，三路请求的 NPU busy 均有增长。此对照衡量三路整体，
不能分离 CPU 和 NPU 各自的贡献。12 对长生成请求中，后 120 个 token 的平均
间隔中位数为 25.72 / 25.92 ms，端到端仅 7 对更快，未观察到稳定的解码收益。

**精度限制**：12 道 2048-token 上下文的计算、提取、复述等短答题，两轮均答对
（忽略空白）。但性能组仅 9/20 对生成序列完全相同。另取 8 条输入的最后
64 个位置，两轮共 1024 次比较中 43 次 top-1 不同；纯 XMX 概率 ≥ 0.8 的
679 次中有 4 次改变。纯 XMX 两次启动之间也有 21/512 次不同，其中高置信位置
4/344 次改变。不能将变化全部归于 NPU，也不能据此声称精度无损。
