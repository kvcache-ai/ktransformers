# Intel NPU 与 CPU VNNI packed 混合专家 prefill

首次配置 Intel NPU？请从[混合推理入门：安装、启动与分流验证](Intel-Hybrid-Inference_zh.md)开始。

这是 `GPTQ_INT4` 的可选实验模式，默认关闭，不需要 iGPU。以 Panther Lake 上的
Qwen3.5-35B-A3B-GPTQ-Int4 为目标，要求对称 GPTQ INT4、group 128、`desc_act=false`，
以及每层逻辑专家 0–7 驻留 NVIDIA GPU。只指定 `--kt-num-gpu-experts 8`，
保留 uniform，不设置比例或动态更新。其余专家的 CPU packed 权重保持常驻。
使用 iGPU 的双路及三路模式见 [XMX 与 NPU 混合 prefill](Intel-NPU-Prefill_zh.md)。

## 如何分流

- 不设置 `KT_VNNI_NPU_PREFILL`：原始 VNNI packed 路径。
- `KT_VNNI_NPU_PREFILL=hot`：40 层分别统计当前块的实际路由，按行数从多到少，
  从 8–255 号 CPU 专家中按预计完成时间选择，最多 48 个。每个专家只用能容纳它的最小静态容量
  （128/256/512/1024/2048），对应的请求槽用完则跳过，不升档。

hot 支持下表中的实际块长，
包括符合这些长度的尾块；不把其他长度补齐到下一档。还要求分流量至少占该层
主机侧路由的 5%。路由行数指 token 与专家的配对数，一个 token 可对应多行。

| hot 实际块长 | 单专家最少行数 | 全层最少分流行数 |
|---:|---:|---:|
| 512 | 40 | 192 |
| 1024 | 48 | 384 |
| 2048 | 96 | 768 |

调度器用本机 12 线程校准的估算值（微秒）做负载均衡。CPU 剩余时间约为
`4700 + 4.43 × 剩余主机路由行数`，NPU 每增加一个专家约增加
`620 + 0.30 × 静态容量`。若再分流一个专家会让 NPU 不早于当前 CPU 完成，
就停止分流。这是经验值，不是实时计时。

`hot` 不常驻第二份模型。加载后保留 CPU packed BufferB 的只读视图。每次分流，
工作线程复制 gate/up/down 的 N-major INT4 权重，把分组 scale 从 FP32 转为 FP16，
直接写入 OpenVINO 请求预绑定的 6 个输入张量。所有层共享 78 个请求槽，每个槽有独立
权重输入和输出，而不是反复绑定两份临时权重。最多两个请求同时在飞，合并完成后才复用槽。

CPU 和 NPU 并行计算不同的专家。hot 按分流顺序为每个 token 建立一次路由表，
再由现有 CPUInfer 线程池按每 32 个 token 一组并行合并。每个 token 内以 FP32
加权累加，最后一次舍入为 BF16。decode 和未通过分流门槛的块仍走 VNNI。
NPU 图使用 U4 权重解量化和 FP16 激活，与 CPU VNNI 的分组激活量化不等价，
即使贪心解码也可能产生不同文本。

## 从源码安装

安装 Intel NPU 内核驱动、固件、用户态运行库，以及带 NPU 插件的 OpenVINO
Runtime SDK；当前用户需要能访问 `/dev/accel/accel0`。
`OpenVINO_DIR` 指向包含 `OpenVINOConfig.cmake` 的目录。
在已激活的 SGLang Python 环境中，从 KT 仓库根目录构建：

```bash
CPUINFER_USE_CUDA=1 CPUINFER_USE_INTEL_NPU=1 \
OpenVINO_DIR=/path/to/openvino/cmake ./install.sh kt-kernel
```

上面的命令只安装内核，适用于已有匹配 SGLang 环境的用户。若使用 oneAPI / SYCL 构建，
去掉 `CPUINFER_USE_CUDA=1`，保留 `CPUINFER_USE_INTEL_NPU=1` 和 `OpenVINO_DIR`，
首次安装改用 `./install.sh --sycl`，只更新内核用 `./install.sh kt-kernel --sycl`。运行本模式不会初始化 iGPU。
使用 oneAPI 构建时，启动前执行 `source /opt/intel/oneapi/setvars.sh --force`。

```bash
python -c 'from kt_kernel import kt_kernel_ext as e; assert hasattr(e.moe.AVXVNNI256GPTQInt4Packed_MOE, "enable_hot_npu_prefill")'
```

## 启动与验证

在服务终端先[检查 NPU 运行库和 OpenVINO 上下文](Intel-Hybrid-Inference_zh.md#npu-runtime)。
仅编译了 NPU 接口不代表运行时可以使用 NPU。

可选：启动前设置 `export KT_INTEL_NPU_TRACE=1`，查看[每个 prefill 块的分流统计](Intel-Hybrid-Inference_zh.md#trace)。
`NPU_rows` 只统计成功合并的路由，默认关闭日志。

使用单请求、单 NUMA pool、TP/PP/DP 均为 1，关闭投机解码、CUDA Graph、
延迟专家和 EPLB。继续使用
`--kt-method GPTQ_INT4`，不设置 iGPU 的环境变量：

```bash
MODEL=/path/to/Qwen3.5-35B-A3B-GPTQ-Int4

KT_GPTQ_INT4_BACKEND=packed \
KT_VNNI_NPU_PREFILL=hot KT_GPTQ_DROP_CACHE=1 \
MALLOC_ARENA_MAX=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
SGLANG_DISABLE_CUDNN_CHECK=1 \
SGLANG_MAMBA_CONV_DTYPE=float16 \
python -m sglang.launch_server \
  --model "$MODEL" --kt-weight-path "$MODEL" --kt-method GPTQ_INT4 \
  --host 127.0.0.1 --port 30000 \
  --kt-cpuinfer 12 --kt-threadpool-count 1 --kt-num-gpu-experts 8 \
  --tensor-parallel-size 1 --dtype float16 --attention-backend triton \
  --chunked-prefill-size 2048 --max-prefill-tokens 4096 \
  --max-running-requests 1 --max-total-tokens 8192 --context-length 8192 \
  --mem-fraction-static 0.9 --disable-radix-cache --disable-cuda-graph \
  --disable-shared-experts-fusion --watchdog-timeout 1200 --trust-remote-code
```

`KT_GPTQ_DROP_CACHE=1` 是可选的加载期优化，两组测试都启用。32 GiB 主机上，
SGLang 首轮扫描的模型页缓存可能挤出匿名页，即使 MemAvailable 仍高也会触发 swap 保护。
此开关每 10 层（含第 0 层）对该模型的 safetensors 分片调用
`posix_fadvise(..., POSIX_FADV_DONTNEED)`，提示系统回收干净的文件缓存。
不修改系统 VM 设置，但可能增加重新读盘和启动耗时，影响共享这些分片的其他进程。

`[KT Intel NPU] VNNI hot layer … ready` 只表示预热完成，不代表已分流。
驱动若提供 `/sys/class/accel/accel0/device/npu_busy_time_us`，在 NPU
独占时可用长输入请求前后的计数增量确认设备是否参与。NPU 初始化和预热要求
至少 5120 MiB 可用内存；运行时降到 4096 MiB 以下或触发 swap 保护时保留纯
VNNI。NPU 初始化或执行失败、输出非有限值时会记录原因并使用原始路由在
VNNI 上完整计算。关闭本模式或测试纯 VNNI 对照时，仅取消设置
`KT_VNNI_NPU_PREFILL`，其余参数保持一致。

安装后可在 NPU 空闲且计数器可读时运行硬件回归：

```bash
KT_TEST_VNNI_NPU=1 python -m pytest -q kt-kernel/test/test_vnni_npu_hardware.py
```

## 本机整模型对照（2026-12-14）

Core Ultra 7 356H、32 GiB RAM、RTX 5060 Laptop 8 GiB。两组使用同一份
SYCL + NPU 扩展，运行 CPU packed 模式，12 个 CPUInfer 线程，块上限 2048，
关闭 CUDA 图。纯 VNNI 和 hot 各启动一次，分别预热两次，固定输入 token ID
正反序各测一次，贪心生成 5 token、无缓存命中。下表为客户端流式首 token
延迟中位数（ms），不含启动、编译和预热。提升按每对请求的纯 VNNI / hot
时间比取几何均值计算，并非纯算子吞吐。

| 输入 token | 请求对数 | 纯 VNNI packed | VNNI packed + NPU | 等效速度提升 |
|---:|---:|---:|---:|---:|
| 512 | 2 | 837.4 | 672.2 | 24.6% |
| 1024 | 4 | 1539.3 | 989.2 | 55.8% |
| 2048 | 4 | 2914.5 | 1589.8 | 83.3% |
| 4096 | 2 | 5863.1 | 3156.1 | 85.8% |

12 对请求均缩短首 token 延迟，hot 的 NPU busy 均有增长。未交换服务启动顺序复测；
样本较少，不能外推到其他机器或长生成负载。

**精度限制**：12 道 2048-token 上下文的短答题两组都答对（忽略空白），
性能组有 10/12 对生成序列完全相同。另取 8 条输入的最后 64 个位置，512 个
位置有 28 个 top-1 不同，纯 VNNI 概率 ≥ 0.8 的 342 个位置中有 1 个改变。
尚不能据此声称精度无损。
