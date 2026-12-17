# InferenceConfig 类使用指南

## 1. 概述

`InferenceConfig` 是推理框架中统一的配置入口类，用于替代原有的 `runner_settings` 字典。它采用了结构化的 `dataclass` 设计，提供了类型安全检查、嵌套配置管理以及自动化的验证逻辑，使得模型推理的参数配置更加清晰、易维护。

## 2. 配置类结构

`InferenceConfig` 聚合了多个维度的子配置类，每个类负责特定的功能领域，主要通过yaml文件配置，可参考各模型config目录下的示例yaml进行配置：

### 2.1 DataConfig (数据配置)
管理输入数据相关的参数。
- `dataset`: 数据集名称（默认 "default"）。
- `dataset_path`: 数据集基目录（默认 ""）。离线入口留空时使用仓库的 `dataset` 目录；例如 LongBench 优先使用该目录下的 `LongBench` 子目录，不存在时尝试使用 `THUDM/LongBench`。具体数据集仍需在本地或远端可用。
- `input_truncated_len`: 最大输入序列长度（默认 256），如果prompt超过这一长度会被截断。
- `temperature`: 采样温度（默认 0.0）。设置为 0 时使用 greedy decoding；值越大，采样随机性越强。
- `top_p`: 采样参数-top_p（默认 1.0）。
- `top_k`: 采样参数-top_k（默认 0）。
- `seed`: 采样参数-seed（默认 None）。

### 2.2 ModelConfig (模型配置)
管理模型运行时的特有行为。
- `model_name`: 模型名称（默认 "model"）。
- `model_path`: 模型权重路径（默认 ""）。
- `output_path`: 图编译缓存和部分结果文件（如离线 MMMU 结果）的目录；离线入口未指定时使用 `WORK_DIR` 和 `RES_PATH` 拼出的目录。`infer.sh` 写出的日志和执行器的 profiling 数据使用 `WORK_DIR` 与 `RES_PATH` 拼出的目录，不受该字段控制。
- `dtype`: 计算使用的数据类型（默认 "bfloat16"）。
- `with_ckpt`: 是否加载权重检查点（默认 True）。
- `enable_load_weight_prefetch`: 是否启用 safetensors 权重文件预读（默认 `False`）。设为 `True` 时，在后台将文件预读到主机 page cache，按本节点 rank 分配预读文件，不保证预读先于权重消费完成。关闭时按需读取权重。
- `enable_load_weight_stagger`: 是否按本地 rank 错开 safetensors 权重文件加载顺序（默认 `False`）。设为 `True` 时，各 rank 从不同文件位置开始循环加载全部文件；与预读开关独立生效，启用前需确认模型支持任意文件加载顺序。
- `exe_mode`: 执行模式，可选 eager, ge_graph, npugraph_ex（默认 "eager"）。
- `enable_static_kernel`: 指定npugraph_ex是否开启静态kernel（默认 False）。
- `enable_cache_compile`: 是否启用缓存编译（默认 False）。
- `enable_dynamic_graph`: 在 npugraph_ex 图模式下是否使能动态图编译（默认 True），在 eager 和 ge_graph 模式下无效。
- `force_eplb`: 是否为 MoE 模型开启强制的专家负载均衡（默认 False）。
- `enable_profiler`: 是否启用性能分析器（默认 False）。
- `profiler_config`：分别配置 mm_encode、prefill 和 decode profiling 窗口。`skip_first` 表示跳过的 step 数，`active` 表示随后采集的连续 step 数，例如：
    ```yaml
    profiler_config:
      mm_encode: {skip_first: 0, active: 1}
      prefill: {skip_first: 0, active: 1}
      decode: {skip_first: 3, active: 3}
    ```
    未配置时保持旧行为：mm_encode/prefill 采集 1 个 step，decode 跳过 3 步后采集 3 步。只有启用可能产生多个 prefill 的 `cp_mini_batch` 或 `max_prefill_tokens`，以及启用 `max_mm_encode_tokens` 后，才能为对应阶段配置非默认窗口。
- `enable_weight_nz`: 是否启用权重 NZ 格式（默认 True）。
- `platform_version`：指定运行推理的平台，支持配置为 A2、A3 或 950。不传入时使用torch.npu.get_device_name()获取设备名，如果获取失败，则指定为A3。不建议传入此参数。
- `custom_params`：存放模型特有特性的字典（默认{}）。

### 2.3 SpeculativeConfig（投机推理配置）

- `num_speculative_tokens`: 每轮最多生成的 Draft token 数，也是投机推理开关；配置为 0 时关闭投机推理，配置为正数时启用。主模型批量 Verify 的输入宽度通常为 `num_speculative_tokens + 1`，该参数与 `scheduler_config.block_size` 表示不同概念。
- `method`: 投机方法。启用投机推理时必须配置；当前公共框架实现 `mtp` 和 `dspark` 两种方法，具体模型可用的方法由模型注册决定。关闭投机推理时该字段会被忽略。
- `draft_model_path`: 可选的独立 Draft checkpoint 目录；未配置或配置为空字符串时复用 `model_config.model_path`。
- `confidence_threshold`: DSpark Confidence Head 的有效前缀阈值，支持满足 `0.0 <= confidence_threshold <= 1.0` 的任意浮点数，默认为 `0.0`。配置为 `0.0` 表示关闭 Confidence 截断；配置为大于 `0.0` 的值时，只改变每条请求实际参与校验的 Draft token 数，不改变主模型 Verify 图的固定输入长度。MTP 不使用该参数。
- `draft_temperature`: DSpark Proposal 的独立采样温度。未配置或保留为空时继承每条请求的 Target `temperature`；配置为非负浮点数时，Draft 使用该温度生成 Proposal 并保存对应概率 `q`，下一轮仍使用请求自己的 Target 分布 `p` 完成拒绝采样。

```yaml
speculative_config:
  num_speculative_tokens: 5
  method: dspark
  confidence_threshold: 0.0
  draft_temperature:
```

旧版 `model_config.next_n` 仍可用于 MTP 兼容路径。存在 `speculative_config` 时以新配置为准；不存在时，正数 `model_config.next_n` 会映射为原生 MTP。

不同投机后端可能具有额外的模型、并行和部署约束，例如 proposal block 大小、独立 Cache、PD 分离或 CP 支持范围；启用前请同时查看对应模型 README。

### 2.4 ParallelConfig (并行配置)
定义分布式推理时的并行维度和 Rank 信息。
- `world_size`: 总进程数（默认 1）。
- `global_rank`: **不支持yaml配置**。全局 Rank ID，可在脚本中获取环境变量后传入。
- `local_rank`: **不支持yaml配置**。节点内 Rank ID，可在脚本中获取环境变量后传入。
- `local_world_size`: **不支持yaml配置**。本节点启动的 worker 数（默认 0，表示未知），用于权重预读分工和文件错序；使用这两项优化时需要有效的本节点进程数。离线入口读取启动脚本设置的 `LOCAL_WORLD_SIZE`；在线入口使用 `WorkerManager` 传入的本节点 worker 数，并同步设置该环境变量。
- `attn_tp_size`: Attention 层TP并行数（默认 1）。
- `attn_dp_size`: **不支持配置**。Attention 层DP并行数，推导方式：`world_size // attn_tp_size`。
- `cp_prefill_dp_size`: **不支持配置**。CP prefill 阶段内部使用的DP并行数，推导方式：`world_size // (attn_tp_size * cp_size)`。
- `embed_tp_size`: Embedding 层TP并行数（默认 1）。
- `embed_dp_size`: **不支持配置**。Embedding 层DP并行数，推导方式：`world_size // embed_tp_size`。
- `moe_tp_size`: MoE 层TP并行数，只有MoE模型支持（默认 1）。
- `moe_ep_size`: **不支持配置**。MoE 层专家并行度，推导方式：`world_size // moe_tp_size`。
- `lmhead_tp_size`: LM Head 层TP并行数（默认 1）。
- `dense_tp_size`: dense层TP并行数（默认 1）。
- `o_proj_tp_size`: attention output 映射层TP并行数（默认 1）。
- `cp_size`: context并行度（默认 1）。当前仅支持 `cp_size = 1`（不开启 CP）或 `cp_size == world_size`配置。
- `shared_tp_size`: 共享专家层TP并行数（默认1）。

### 2.5 SchedulerConfig (调度配置)
控制请求调度器的策略。
- `batch_size`: 全局总 Batch Size（默认 1），batch_size 必须为 attn_dp_size 的整数倍。
- `max_new_tokens`: 最大生成 token 数（默认 32）。
- `max_prefill_tokens`: 单次 prefill batch 的最大 prompt token 预算（默认 0）。
  当设置为 0 时，框架根据输入长度和 Prefill 批大小计算预算：
  - `cp_size = 1` 时，预算为 `input_truncated_len * batch_size_per_dp_rank`。
  - `cp_size > 1` 时，先按 `batch_size // cp_prefill_dp_size` 计算 Prefill 批大小；若 `cp_mini_batch > 0`，则取该值与 `cp_mini_batch` 的较小值，再乘以 `input_truncated_len`。
  在 executor-core 支持的模型中，prefill 默认采用 packed sequence 方式执行，该参数用于限制 packed 后单批次的 token 总量。
- `max_mm_encode_tokens`: 单次 MM Encode 的全局多模态 token 打包目标（默认 0）。
  设置为 0 或负数时不限制该目标；正数时，每个 Prefill DP 副本使用 `ceil_div(max_mm_encode_tokens, cp_prefill_dp_size)` 作为本地目标。
  调度器按 FIFO 累计 `Request.mm_token_count`，整请求入批；队头请求可单独超过目标，因此该参数不是单请求长度限制或严格的内存上限。
- `batch_size_per_dp_rank`: **不支持配置**。每个 Rank 的 Batch Size。推导方式：`batch_size // attn_dp_size`。
- `rand_prompt_rate`: 离线批量 prompt 随机化请求占 batch 的比例，默认 `0`，范围为 `[0, 1]`。配置为 `0` 时使用确定性的变长输入，多请求 batch 的最后一条 prompt 保留前 99% 的 token，长度向下取整（输入长度不足 2 时保持原样）；大于 `0` 时抽取对应数量的请求，并将被抽中的 prompt 随机截断为前缀。
- `mem_fraction_static`: 静态内存分配比例（默认 0.85），用于控制推理阶段可用于静态占用的设备内存比例。
- `block_size`: 单个 KV Cache block 可容纳的 token 数（默认 128），用于控制 Paged Attention 的 block 粒度。
- `cp_mini_batch`: CP prefill 场景下单次调度的请求数上限（默认 -1，表示不额外限制）。当 `parallel_config.cp_size > 1` 时可用于将 prefill 请求拆成更小的 mini-batch；DeepSeek-V4 当前 CP 路径要求设置为 1。
- `prefill_timing_rounds`: 离线完整 prefill 的平均耗时采集轮数（默认 `3`）。仅当非 AFD、非 mini-batch 的首个完整 prefill 批次满足采集条件时生效；在线推理、带等待请求的批次、MM pending 或 AFD 路径仍按单轮执行。设置为 `1` 表示关闭额外重复执行，仅运行一次 prefill。示例：`scheduler_config: { prefill_timing_rounds: 3 }`。
- `num_reserved_decode_tokens`: （仅 PD decode 端）每个在途请求保留的 KV token 数（默认 64），由 `DecodePreallocQueue.pop_preallocated` 用于准入控制。prealloc/transfer/running 流水线中的每条请求都会按此值预留近期 decode 步所需的 KV block 余量；若新请求的接纳会令 KV 池超出该余量，则不再准入。值越小吞吐越高，但突发负载下 retraction 抖动也越多。

## 3. 日志配置

在线/离线主入口（`executor/online/server.py`、`executor/model_runner.py`、`executor/offline/infer.py::main()`）启动时统一调用 `executor/utils/logging_config.py::setup_logging()` 完成根日志器配置，保证所有模块共享一致的格式与级别。

- **日志格式**：`[INFO][2026-04-25 19:35:12.345][example.py:42] message`，时间精度到毫秒；位置包含文件名和行号。
- **级别控制**：通过环境变量 `CANN_RECIPES_LOG_LEVEL` 指定，默认 `INFO`，支持 `DEBUG` / `INFO` / `WARNING` / `ERROR` / `CRITICAL`。
- **库代码规范**：所有库模块统一使用 `logger = logging.getLogger(__name__)`，**不要**在库代码中调用 `logging.basicConfig`，避免覆盖根配置。
- **第三方降噪**：`paramiko` / `httpx` / `httpcore` / `urllib3` 自动降级到 `WARNING`，避免 INFO 级别的握手 / 连接日志淹没业务输出。

## 4. 基本用法

### 4.1 从字典创建
通常与 YAML 解析器配合使用：

```python
import yaml
from executor.core.config import InferenceConfig

# 读取 YAML 配置文件
with open("config.yaml", "r") as f:
    yaml_data = yaml.safe_load(f)

# 构造配置对象，需要传入 rank 信息
config = InferenceConfig.from_dict(
    yaml_data,
    global_rank=0,
    local_rank=0
)

# 访问配置（注意：所有配置均需通过子配置对象访问）
print(config.model_config.model_name)
print(config.model_config.exe_mode)
print(config.parallel_config.attn_tp_size)
print(config.scheduler_config.max_new_tokens)
print(config.scheduler_config.batch_size)
```
