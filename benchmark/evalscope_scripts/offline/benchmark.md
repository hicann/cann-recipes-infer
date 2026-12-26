# 一、基于 EvalScope 的 Offline PD 混部数据集测评

## 1. 概述

本文档用于验证 **cann-recipes-infer** 仓库 Offline PD 混部模式的离线推理能力和数据集评测可用性。

Benchmark 测评目标：基于 **EvalScope** 对本地离线推理引擎进行数据集精度测评，验证模型输出和评分结果达到预期标准。

离线测评入口会将 EvalScope 的多个独立请求组成一个物理 batch，由本地推理引擎统一执行。数据集适配、答案比对和最终评分仍由 EvalScope 完成。

## 2. 测评准备

本测评适用于已经能够通过仓库离线推理入口启动的模型和配置，重点验证离线 PD 混部场景下的批量推理与数据集精度。

### 使用范围

- **推理模式**：Offline PD 混部
- **请求组织**：多个独立数据集样本组成一个物理 batch
- **并行配置**：支持配置允许的 DP、CP 场景
- **评分方式**：由 EvalScope 数据集适配器统一评分
- **适用对象**：已完成模型适配、权重准备和离线 YAML 配置的模型

### 测试模型

- 支持 Offline 模式的 Dense LLM 和 MoE LLM
- 模型必须具有可运行的离线 YAML 配置
- 模型权重、卡数、并行配置和 `batch_size` 必须匹配

### Benchmark 数据集

本测评的数据集范围，包含以下公开 Benchmark：

| Benchmark | 能力类型 |
| --- | --- |
| HumanEval | Python 代码生成 |
| MATH-500 | 数学推理 |
| MMLU | 综合知识理解 |
| LongBench-v2 | 长上下文理解 |

### 测评框架

- EvalScope

### 支持的产品型号

- Atlas A3、A5（950PR/DT）系列产品

模型支持的硬件、CANN 版本、卡数和 YAML 并行配置以对应模型的 README 为准。

## 3. 环境准备

### 1. 安装模型依赖

本文以 DeepSeek V4.1（dsv41）测评 MATH-500 为例，模型目录为 `models/deepseek_v4_1`。按照 [模型 README](../../../models/deepseek_v4_1/README.md) 完成驱动、CANN、PyTorch、torch_npu、模型依赖和权重准备，并先验证普通 Offline 推理能够运行。

### 2. 安装 EvalScope

在已验证的模型推理环境中安装测评依赖：

```bash
pip3 install 'evalscope[sandbox]==1.16.0'
evalscope --version
```

测评依赖固定为 EvalScope 1.16.0，包含 HumanEval 所需的 Sandbox 扩展；Sandbox 运行环境仍需按 EvalScope 文档准备。结果可视化组件按需安装：

| 功能 | 安装命令 | 说明 |
| --- | --- | --- |
| 结果可视化 | `pip install evalscope[service]==1.16.0` | 使用 EvalScope 可视化服务时安装 |

## 4. 配置模型 YAML

以 `models/deepseek_v4_1/config/deepseek_v4_1_flash_rank_8_8ep.yaml` 为例，该配置使用 8 个 rank、`attn_tp_size: 1` 和 `cp_size: 1`。先按实际环境配置权重路径，并确认普通 Offline 推理能够运行，再新增或修改以下配置项；其余模型及并行配置保留：

```yaml
eval_config:
  enable: true
  backend: offline
  datasets: math_500
  dataset_local_path: /path/to/math_500

scheduler_config:
  batch_size: 8
  max_new_tokens: 8192

data_config:
  temperature: 0.0
  top_p: 1.0
  top_k: 0
```

该示例的 DP size 为 8，`batch_size` 使用 8 便于小批量试跑，也可以沿用已验证的、能够被 8 整除的 batch 配置。生成长度和 batch 大小需结合显存及模型配置调整。

数据集由 `eval_config.datasets` 配置，MATH-500 对应的 EvalScope 名称为 `math_500`。使用本地数据时，可选填 `eval_config.dataset_local_path: /path/to/math_500`；不指定时使用 EvalScope 默认的数据集加载方式。采样参数由 YAML 的 `data_config` 提供；`max_new_tokens` 同时决定每个请求的生成上限和离线调度的计算步数。上述参数是启动示例，复现官方得分时应遵循该基准的评测协议。

## 5. 启动评测

### 1. 准备本次运行目录

启动脚本会先加载 `executor/scripts/set_env.sh`，请按仓库规范配置其中的 CANN 路径和节点环境；如果模型目录提供 `set_env.sh`，脚本也会自动加载。

离线入口复用仓库推理脚本的 `WORK_DIR` 和 `RES_PATH`。建议每次运行创建独立目录：

```bash
export WORK_DIR=$PWD
export RES_PATH=res/offline_eval_$(date +%Y%m%d_%H%M%S)
mkdir -p "$WORK_DIR/$RES_PATH"
```

### 2. 多卡评测

推荐复用仓库统一入口 `executor/scripts/infer.sh`，使用 `offline_eval` 模式。它会加载仓库和模型环境，校验 YAML，准备标准 `res` 目录，并按 rank 保存日志：

```bash
bash executor/scripts/infer.sh \
  --model deepseek_v4_1 \
  --mode offline_eval \
  --yaml deepseek_v4_1_flash_rank_8_8ep.yaml \
  --limit 10
```

`--yaml` 是模型配置目录下的文件名，本例对应 `models/deepseek_v4_1/config/deepseek_v4_1_flash_rank_8_8ep.yaml`。数据集从 YAML 的 `eval_config.datasets` 读取。脚本会按 rank 分别启动进程，控制台只显示 local rank 0，行为与普通 offline 推理一致。`--limit 10` 用于先试跑 10 道题，正式评测时删除该参数。

如需直接使用 torchrun，在完成相同环境加载并设置上述运行目录后，于仓库根目录执行：

```bash
torchrun \
  --nproc_per_node=8 \
  --log-dir "$WORK_DIR/$RES_PATH/logs" \
  --redirects 3 \
  --tee 3 \
  --local-ranks-filter 0 \
  benchmark/evalscope_scripts/offline/eval_offline.py \
  --yaml-file-path models/deepseek_v4_1/config/deepseek_v4_1_flash_rank_8_8ep.yaml \
  --limit 10
```

正式评测时删除 `--limit`。

使用本地 MATH-500 数据时，也可以在上述 torchrun 命令末尾追加 `--dataset-local-path /path/to/math_500`，该参数优先于 YAML 中的本地路径。

多卡运行应使用与模型 `parallel_config.world_size` 匹配的进程数。所有 rank 都参与推理和通信，只有 rank 0 运行 EvalScope 任务并向其他 rank 广播请求。

## 6. 支持的数据集和评分

与 Online 测评一样，`--datasets` 使用 EvalScope 注册的数据集名称；本地数据集通过对应适配器的 `--dataset-local-path` 指定。上述 Benchmark 的命令参数如下，其中 LongBench 使用 `longbench_v2`：

```bash
--datasets math_500       # 数学题
--datasets mmlu           # 综合知识
--datasets longbench_v2   # 长上下文
--datasets humaneval      # 需要 Sandbox
```

评分规则由 EvalScope 对应的数据集适配器决定，生成参数由 YAML 提供：

| 参数 | 配置项 |
| --- | --- |
| 温度 | `data_config.temperature` |
| 核采样 | `data_config.top_p` |
| Top-K | `data_config.top_k` |
| 最大生成长度 | `scheduler_config.max_new_tokens` |
| 随机种子 | `data_config.seed` |

当前 EvalScope 传入的生成配置不会覆盖这些推理参数，复现结果时以 YAML 为准。

## 7. 批处理和并行说明

EvalScope 每收到一个样本就调用一次模型接口。rank 0 的协调器先暂存请求，凑到 `scheduler_config.batch_size` 后统一执行；尾批使用唯一的 padding key 补齐物理 batch，padding 结果不会提交给 EvalScope。

离线入口会为每个请求使用 YAML 中的 `temperature`、`top_p`、`top_k`、`seed` 和 `max_new_tokens` 创建 `SamplingParams`。模型返回文本后交给 EvalScope，评分规则完全由 EvalScope 的数据集适配器决定。

CP 大于 1 时，所有 CP rank 仍接收完整的本地请求以保持通信对齐，但只由对应 CP owner 提供结果。这样可以保证 DP 和 CP 场景下每个真实样本只产生一条评测记录。

## 8. 运行结果和日志

评测会产生三类独立产物：

1. **EvalScope 结果**：保存到 `${WORK_DIR}/${RES_PATH}/evalscope/`，包含预测结果、评分和汇总报告。离线入口会复用原有推理启动脚本创建的运行目录，并将 EvalScope 的 `work_dir` 指向该目录下的 `evalscope` 子目录。
2. **运行日志**：`infer.sh --mode offline_eval` 按照普通 offline 推理的方式将 rank 0 日志同时输出到控制台和 `log_0.log`，其他 rank 只写入对应日志文件：

   ```text
   log_0.log
   log_1.log
   ...
   ```

3. **性能数据和编译缓存**：引擎的 profiler 使用 `WORK_DIR/RES_PATH` 作为根目录，结果写入 `WORK_DIR/RES_PATH/prof/`；图编译缓存使用 YAML 的 `model_config.output_path/compile_cache/`。直接执行 Python 时，如果没有设置 `WORK_DIR` 和 `RES_PATH`，profiler 通常会落在当前工作目录的 `prof/` 下。

## 9. 性能采集

在 YAML 中设置：

```yaml
model_config:
  enable_profiler: true
```

Profiler 会根据配置采集 Prefill/Decode 阶段，并将 trace 写入 `${WORK_DIR}/${RES_PATH}/prof/`。短于采集窗口的 `--limit` 试跑可能没有完整 trace。

## 10. 投机解码统计

开启投机解码后，评测结束时 rank 0 会打印累计的：

- `spec_num_accepted_tokens`
- `spec_num_draft_tokens`
- `spec_num_forward_ct`
- `acceptance_rate`
- `mean_accept_length`

当前离线入口只打印这些统计，不额外生成 JSON 文件。需要保存时可以重定向日志，或后续根据日志内容归档。

## 11. 常见问题

- 终端出现多份相同日志，通常是多个 rank 的输出交织，不代表发生了多次重编译；使用按 rank 的日志重定向确认。
- 得分明显偏低时，优先检查 `finish_reason=length` 和 `max_new_tokens` 是否过小。
- 使用图模式时，首次遇到新的输入规格可能出现正常的建图开销；如怀疑持续重编译，应打开 PyTorch recompiles 日志并查看具体 guard 失败原因。
- HumanEval 无法运行时，确认已安装 `evalscope[sandbox]==1.16.0`，并按 EvalScope 要求准备 Sandbox 环境。
