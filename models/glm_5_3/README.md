# GLM-5.3-Flash Inference on NPU

**中文** | [English](./README_eng.md)

- 本实践的优化特性参见[GLM-5.3-Flash CANN 优化实践](../../docs/models/glm_5_3/glm_5_3_cann_tech_report.md)。

## 概述

GLM-5.3-Flash 是智谱发布的**混合注意力 + mHC + MoE** 大模型，本实践适配 GLM-5.3-Flash 权重（~306B 总参数，发布格式为 FP8 量化），在 CANN 平台上完成量化与性能优化，面向昇腾 `950DT` 平台 **Hybrid HiF8-MXFP8-MXFP4** 推理部署。

- **混合注意力**：45 层中 34 层为 **KDA**（Kimi Delta Attention，线性注意力，ShortConv + 门控 delta 递推），每 4 层插入 1 层 **MLA + DSA**（共 11 层：吸收式 MLA 全程 NoPE + k-pool 压缩 indexer 的稀疏注意力）。
- **mHC**（Manifold-Constrained Hyper-Connections）：层间隐藏态是 4 条并行流 `[T, 4, D]`，每个子层前用 Sinkhorn 归一化的组合矩阵折叠、子层后再展开。
- **MoE**：288 路由专家 top-8 + 1 共享专家，前 `first_k_dense_replace` 层为稠密 MLP，共享专家侧支持多流与路由专家计算并行。
- **量化方案**：**Hybrid HiF8-MXFP8-MXFP4**，DSA 投影 + dense MLP 走 **HiF8 W8A8**，共享专家走 **MXFP8 W8A8**，路由专家走 **MXFP4 W4A8**。KDA 全部权重、DSA 的 `kv_b_proj`、整个 indexer、mHC 参数、各 norm、`mlp.gate`、embed/lm_head 保持 BF16/FP32。
- **图模式**：decode 默认使用 **npugraph_ex**。

---

## 硬件要求

| 项 | 要求 |
|----|------|
| 产品型号 | 昇腾 `950DT` 系列 |
| 操作系统 | Linux ARM |
| 部署规模 | 默认 `world_size: 8`（见 `models/glm_5_3/config/glm_5_3_flash_ep8.yaml`），可按实际卡数调整；MoE EP = world_size |
| 驱动 / 固件 | 按所在平台的标准要求安装；`npu-smi info` 确认固件与驱动已正确安装 |
| CANN | CANN Toolkit 与 950 ops 使用 9.3.0，安装到固定路径（如 `/usr/local/Ascend/cann`） |
| 自定义算子包 | `custom_ops`（mHC 与 MoE 路由 AscendC 算子）、`cann_ops_transformer`（`causal_conv1d` 算子）以及 `CANNBot-DSL` 算子包（KDA 算子），安装方法与路径见「环境准备 · 4」 |

---

## 环境准备

### 1. 安装 CANN 软件包

本样例的编译与执行依赖 CANN 开发套件包（toolkit）与昇腾 950 对应的二进制算子包（ops），建议所有节点使用相同的 CANN、驱动和固件版本。请从 [CANN 下载页](https://www.hiascend.com/cann/download?currentTab=1) 选择昇腾 950DT（Linux ARM / `aarch64`）对应的 `Ascend-cann-toolkit` 与 `Ascend-cann-950-ops`（9.3.0）软件包并安装到固定路径（如 `/usr/local/Ascend/cann`）：

```shell
chmod +x Ascend-cann-toolkit_9.3.0*_linux-aarch64.run Ascend-cann-950-ops_9.3.0*_linux-aarch64.run
./Ascend-cann-toolkit_9.3.0*_linux-aarch64.run --install --install-path=/usr/local/Ascend/cann
./Ascend-cann-950-ops_9.3.0*_linux-aarch64.run --install --install-path=/usr/local/Ascend/cann
source /usr/local/Ascend/cann/bin/setenv.bash
export ASCEND_HOME_PATH=/usr/local/Ascend/cann
```

### 2. 安装 Ascend Extension for PyTorch（torch_npu）

`torch_npu` 为 PyTorch 在 NPU 上运行提供适配。请安装与当前 CANN 和 Python 版本匹配的 `torch_npu`、PyTorch 及其依赖（建议 Python 3.11），本目录其余 Python 依赖版本记录在 `models/glm_5_3/requirements.txt` 中。安装 [torch_npu](https://pypi.org/project/torch-npu/2.10.0.post7/) 时可参考链接中的指导，或通过命令行安装：

```shell
# 以 PyTorch 2.10.0 为例，请按实际 CANN 配套版本调整
pip3 install torch==2.10.0
pip3 install torch_npu==2.10.0.post7
```

### 3. 下载源码并安装 Python 依赖

```shell
mkdir -p /home/code && cd /home/code
git clone https://gitcode.com/cann/cann-recipes-infer.git
cd cann-recipes-infer
pip3 install -r models/glm_5_3/requirements.txt
```

### 4. 安装自定义算子包

本模型依赖以下三类自定义算子包：

| 算子包 | 提供的算子 | 安装路径 |
|---|---|---|
| `custom_ops` | `npu_hc_pre` / `npu_hc_post` / `npu_moe_init_routing_group_quant` | `${ASCEND_HOME_PATH}/opp/vendors/customize` 与 Python `site-packages` |
| `cann_ops_transformer` | `causal_conv1d_fn` / `causal_conv1d_update` | `${ASCEND_HOME_PATH}/opp/vendors/custom_transformer` 与 Python `site-packages` |
| `CANNBot-DSL` 算子包 | `flash_kda` / `flash_kda_metadata` / `fused_recurrent_kda_snapshot` | Python `site-packages/ops` |

#### （1）`custom_ops` 算子包（mHC 与 MoE 路由 AscendC 算子）

本模型依赖仓内 `ops/ascendc` 中的 `hc_pre`、`hc_post` 与 `moe_init_routing_group_quant` 三个 AscendC 自定义算子。由于自定义算子包的 `op_api` 层为整体替换，三个算子需通过 `-n` 一次打包安装，既避免分开安装互相覆盖，也避免编入 `swiglu_group_quant` 与 CANN 主线实现冲突：

```shell
source /usr/local/Ascend/cann/bin/setenv.bash
cd ops/ascendc
bash build.sh -n "hc_pre;hc_post;moe_init_routing_group_quant" -c "ascend950"
./output/CANN-custom_ops-*.run --quiet --install-path="${ASCEND_HOME_PATH}/opp"
source "${ASCEND_HOME_PATH}/opp/vendors/customize/bin/set_env.bash"
cd torch_ops_extension
bash build_and_install.sh
cd ../../..
```

#### （2）`cann_ops_transformer` 算子包（ShortConv `causal_conv1d` 算子）

提供 [`causal_conv1d_fn`](https://gitcode.com/cann/ops-transformer/blob/master/mamba/causal_conv1d/docs/torchapi_causal_conv1d_fn.md) 与 [`causal_conv1d_update`](https://gitcode.com/cann/ops-transformer/blob/master/mamba/causal_conv1d/docs/torchapi_causal_conv1d_update.md)，源码位于 [CANN/ops-transformer](https://gitcode.com/cann/ops-transformer)。若当前 CANN 软件包或运行环境尚未内置该算子包，请参考 `ops-transformer` 仓库构建说明，将算子包安装至 `${ASCEND_HOME_PATH}/opp/vendors/custom_transformer` 并安装对应的 `cann_ops_transformer` Python 扩展。

#### （3）`CANNBot-DSL` 算子包（Native KDA 算子）

使用运行推理的同一 Python 环境安装 CANNBot-DSL 0.8.4 并拉取算子源码（第 3 步已安装算子编译所需的 `ninja==1.13.0`），然后构建并安装 `flash_kda` 与 `fused_recurrent_kda`。实际 wheel 路径以构建输出的 `Wheel:` 为准，更多构建参数见 [CANNBot-DSL Native 打包说明](https://gitcode.com/cann/cannbot-dsl/blob/master/packaging/README.md)：

```shell
source /usr/local/Ascend/cann/bin/setenv.bash
# 先卸载 CANN 软件包随附的 DSL、算子包和 opkit
pip uninstall cannbot-dsl cannbot-arena-net opkit
python3 -m pip install cannbot-dsl==0.8.4 'setuptools>=70.1' wheel
python3 -c 'import cannbotdsl; print(cannbotdsl.__version__)'
git clone -b master https://gitcode.com/cann/cannbot-dsl.git ../cannbot-dsl
cd ../cannbot-dsl
python3 packaging/native/build.py --ops flash_kda,fused_recurrent_kda --soc ascend950
python3 -m pip install --force-reinstall --no-deps packaging/native/output/*.whl
python3 -c 'import ops; print(ops.__file__)'
cd -
```

### 5. 配置样例运行环境并校验

修改仓库根目录公共的 `executor/scripts/set_env.sh` 中的以下字段：

- `IPs`：配置所有节点的 IP，按 rank 排序，多个节点以空格分隔，第一个为主节点，例如 `('xxx.xxx.xxx.xxx' 'xxx.xxx.xxx.xxx')`。
- `cann_path`：CANN 软件包安装路径，例如 `/usr/local/Ascend/cann`。

加载模型环境脚本并确认三类自定义算子包均可正常导入：

```shell
source executor/scripts/set_env.sh
source models/glm_5_3/set_env.sh
python3 -c "
import torch, torch_npu, custom_ops, cann_ops_transformer, cann_ops_nn
from ops.flash_kda import flash_kda
from ops.flash_kda_metadata import flash_kda_metadata
from ops.fused_recurrent_kda_snapshot import fused_recurrent_kda_op
print('hc_pre/post:', hasattr(torch.ops.custom, 'npu_hc_pre'), hasattr(torch.ops.custom, 'npu_hc_post'))
print('causal_conv1d:', hasattr(torch.ops.cann_ops_transformer, 'causal_conv1d_fn'), hasattr(torch.ops.cann_ops_transformer, 'causal_conv1d_update'))
print('swiglu_group_quant:', hasattr(torch.ops.cann_ops_nn, 'swiglu_group_quant'))
"
```

---

## 快速启动

以下操作默认在仓库根目录 `/home/code/cann-recipes-infer` 下执行。

### 1. 下载权重

下载 [GLM-5.3-Flash 原始权重](https://huggingface.co/zai-org/GLM-5.3-Flash)（FP8）到各节点的固定路径下，例如 `/data/models/GLM-5.3-Flash`。

### 2. 下载数据集

默认配置为 `dataset: "InfiniteBench"`，从[链接](https://huggingface.co/datasets/xinrongzhang2022/InfiniteBench/blob/main/longbook_qa_eng.jsonl)下载 `longbook_qa_eng.jsonl` 放到 `dataset/InfiniteBench/` 下。

> 目前支持的 `dataset` 取值：`default` / `LongBench` / `InfiniteBench`。

### 3. 转换权重（FP8 → HiF8）

用 `models/glm_5_3/utils/convert_model.py` 把发布的 FP8 权重转成运行时可执行的格式。该脚本同时改写 `config.json` 的 `quantization_config`。

| 入参 | 默认 | 说明 |
|------|------|------|
| `--input_hf_path` | — | **必填**，FP8 HF 权重路径 |
| `--output_hf_path` | — | **必填**，输出路径（不支持原地转换） |

```shell
# Hybrid HiF8-MXFP8-MXFP4
python3 models/glm_5_3/utils/convert_model.py \
    --input_hf_path /data/models/GLM-5.3-Flash \
    --output_hf_path /data/models/GLM-5.3-Flash-HIF8
```

### 4. 修改配置

修改 `models/glm_5_3/config/glm_5_3_flash_ep8.yaml` 中的 `model_path` 为上一步转换后的权重路径（例如 `/data/models/GLM-5.3-Flash-HIF8`）。YAML 通用参数说明见 [YAML 参数描述](../../docs/common/inference_config_guide.md)。图模式支持 `eager` 和 `npugraph_ex`，模型暂不支持 MTP 功能。

除框架统一配置外，本模型支持以下可选参数，配置在 `model_config.custom_params` 中：

| 参数名 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `enable_multi_streams` | bool | `True` | 共享专家多流，decode 阶段用侧流计算共享专家，与路由专家的 dispatch / GMM / combine 重叠 |

当前配置采用以下并行参数：

```yaml
parallel_config:
  world_size: 8
  cp_size: 1
  attn_tp_size: 1
  dense_tp_size: 1
  moe_tp_size: 1
  embed_tp_size: 1
  lmhead_tp_size: 1
```

- `moe_tp_size=1`，框架据此派生 `moe_ep_size = world_size`，路由专家按 Expert 维切分。
- `cp_size`、`attn_tp_size`、`dense_tp_size`、`moe_tp_size`、`o_proj_tp_size`、`shared_tp_size` 必须为 1。

### 5. 拉起多卡推理

配置完成后，在各节点同步执行：

```shell
bash executor/scripts/infer.sh --model glm_5_3 --yaml glm_5_3_flash_ep8.yaml
```

8K 序列下，不同 BS 吞吐如下：

| 每卡BS | Decode每步耗时(ms) | 每卡TPS | 8卡总TPS |
|--------|-------------------|---------|---------|
| 1 | 16.60 | 60.24 | 481.93 |
| 16 | 24.07 | 664.73 | 5317.82 |
| 64 | 35.69 | 1793.22 | 14345.76 |
| 128 | 49.88 | 2566.16 | 20529.27 |

### 6. 日志与性能采集

- 推理日志默认输出到 `models/glm_5_3/res/<日期>/glm_5_3_<yaml名>/log_<rank>.log`。
- 如需采集性能数据，在 YAML 中设置 `model_config.enable_profiler: True`，结果将保存在本次运行的 `<res_path>/prof/` 目录下。
