# GLM-5.3-Flash Inference on NPU

[中文](./README.md) | **English**

## Overview

GLM-5.3-Flash is a **hybrid attention + mHC + MoE** large model released by Zhipu AI. This recipe adapts the GLM-5.3-Flash weights (~306B total parameters, released in FP8 quantized format), performs quantization and performance optimization on the CANN platform, and targets **Hybrid HiF8-MXFP8-MXFP4** inference deployment on the Ascend `950DT` platform.

- **Hybrid attention**: among the 45 layers, 34 are **KDA** layers (Kimi Delta Attention, a linear attention built on short convolution and gated delta recurrence); one **MLA + DSA** layer is inserted every 4 layers (11 layers in total: absorption-style MLA using NoPE throughout, combined with sparse attention driven by a k-pool compressed indexer).
- **mHC** (Manifold-Constrained Hyper-Connections): the hidden state between layers consists of 4 parallel streams `[T, 4, D]`, folded by a Sinkhorn-normalized combination matrix before each sub-layer and unfolded again afterwards.
- **MoE**: 288 routed experts with top-8 routing plus 1 shared expert. The first `first_k_dense_replace` layers are dense MLPs, and the shared-expert branch supports multi-stream execution in parallel with routed-expert computation.
- **Quantization scheme**: **Hybrid HiF8-MXFP8-MXFP4**. The DSA projections and dense MLPs use **HiF8 W8A8**, the shared expert uses **MXFP8 W8A8**, and the routed experts use **MXFP4 W4A8**. All KDA weights, the DSA `kv_b_proj`, the entire indexer, the mHC parameters, all norms, `mlp.gate`, and embed/lm_head remain in BF16/FP32.
- **Graph mode**: decode uses **npugraph_ex** by default.

---

## Hardware Requirements

| Item | Requirement |
|----|------|
| Product model | Ascend `950DT` series |
| Operating system | Linux ARM |
| Deployment scale | `world_size: 8` by default (see `models/glm_5_3/config/glm_5_3_flash_ep8.yaml`); adjust it to the actual number of cards. MoE EP = world_size |
| Driver / firmware | Install according to the standard requirements of your platform; run `npu-smi info` to confirm that the firmware and driver are installed correctly |
| CANN | CANN Toolkit and 950 ops 9.3.0, installed to a fixed path (for example `/usr/local/Ascend/cann`) |
| Custom operator packages | `custom_ops` (mHC and MoE routing AscendC operators), `cann_ops_transformer` (`causal_conv1d` operators), and `CANNBot-DSL` operator package (KDA operators); see "Environment Setup · 4" for installation steps and paths |

---

## Environment Setup

### 1. Install CANN packages

This recipe depends on the CANN toolkit (`Ascend-cann-toolkit`) and the binary operator package (`Ascend-cann-950-ops`) for Ascend 950. Use the same CANN, driver, and firmware versions across all nodes. Download `Ascend-cann-toolkit` and `Ascend-cann-950-ops` (9.3.0) for Ascend 950DT (Linux ARM / `aarch64`) from the [CANN Download Page](https://www.hiascend.com/cann/download?currentTab=1), and install them to a fixed path (for example `/usr/local/Ascend/cann`):

```shell
chmod +x Ascend-cann-toolkit_9.3.0*_linux-aarch64.run Ascend-cann-950-ops_9.3.0*_linux-aarch64.run
./Ascend-cann-toolkit_9.3.0*_linux-aarch64.run --install --install-path=/usr/local/Ascend/cann
./Ascend-cann-950-ops_9.3.0*_linux-aarch64.run --install --install-path=/usr/local/Ascend/cann
source /usr/local/Ascend/cann/bin/setenv.bash
export ASCEND_HOME_PATH=/usr/local/Ascend/cann
```

### 2. Install Ascend Extension for PyTorch (torch_npu)

`torch_npu` enables PyTorch execution on NPU. Install `torch_npu`, PyTorch, and dependencies matching your CANN and Python versions (Python 3.11 recommended); the remaining Python dependencies are listed in `models/glm_5_3/requirements.txt`. Follow the instructions on the [torch_npu](https://pypi.org/project/torch-npu/2.10.0.post7/) page or install via pip:

```shell
# Example using PyTorch 2.10.0; adjust to match your CANN release
pip3 install torch==2.10.0
pip3 install torch_npu==2.10.0.post7
```

### 3. Download the source code and install Python dependencies

```shell
mkdir -p /home/code && cd /home/code
git clone https://gitcode.com/cann/cann-recipes-infer.git
cd cann-recipes-infer
pip3 install -r models/glm_5_3/requirements.txt
```

### 4. Install custom operator packages

This model depends on three custom operator packages:

| Operator Package | Operators Provided | Install Path |
|---|---|---|
| `custom_ops` | `npu_hc_pre` / `npu_hc_post` / `npu_moe_init_routing_group_quant` | `${ASCEND_HOME_PATH}/opp/vendors/customize` and Python `site-packages` |
| `cann_ops_transformer` | `causal_conv1d_fn` / `causal_conv1d_update` | `${ASCEND_HOME_PATH}/opp/vendors/custom_transformer` and Python `site-packages` |
| `CANNBot-DSL` operator package | `flash_kda` / `flash_kda_metadata` / `fused_recurrent_kda_snapshot` | Python `site-packages/ops` |

#### (1) `custom_ops` operator package (mHC and MoE routing AscendC operators)

This model depends on three AscendC custom operators (`hc_pre`, `hc_post`, and `moe_init_routing_group_quant`) under `ops/ascendc` in this repository. Because the `op_api` layer of a custom operator package replaces existing registrations wholesale, build and install all three operators together via `-n` so they do not overwrite each other and `swiglu_group_quant` is excluded to avoid conflicting with CANN's built-in implementation:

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

#### (2) `cann_ops_transformer` operator package (ShortConv `causal_conv1d` operators)

Provides [`causal_conv1d_fn`](https://gitcode.com/cann/ops-transformer/blob/master/mamba/causal_conv1d/docs/torchapi_causal_conv1d_fn_en.md) and [`causal_conv1d_update`](https://gitcode.com/cann/ops-transformer/blob/master/mamba/causal_conv1d/docs/torchapi_causal_conv1d_update_en.md), sourced from [CANN/ops-transformer](https://gitcode.com/cann/ops-transformer). If your CANN package or runtime environment does not bundle these operators yet, follow the `ops-transformer` repository build instructions to install the vendor package to `${ASCEND_HOME_PATH}/opp/vendors/custom_transformer` and install the `cann_ops_transformer` Python extension.

#### (3) `CANNBot-DSL` operator package (Native KDA operators)

Using the same Python environment for inference, install `cannbot-dsl==0.8.4` and clone the operator repository (`ninja==1.13.0` was installed in Step 3), then build and install `flash_kda` and `fused_recurrent_kda`. Check the `Wheel:` output line for the generated wheel path; see the [CANNBot-DSL Native packaging guide](https://gitcode.com/cann/cannbot-dsl/blob/master/packaging/README.md) for more build options:

```shell
source /usr/local/Ascend/cann/bin/setenv.bash
# Uninstall the DSL, operator packages, and opkit bundled with CANN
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

### 5. Configure and verify the runtime environment

Edit the shared `executor/scripts/set_env.sh` in the repository root to set:

- `IPs`: IP addresses of all nodes ordered by rank and separated by spaces, with the master node first (for example `('xxx.xxx.xxx.xxx' 'xxx.xxx.xxx.xxx')`).
- `cann_path`: CANN installation path (for example `/usr/local/Ascend/cann`).

Source the environment scripts and verify all three custom operator packages can be imported:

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

## Quick Start

Unless noted otherwise, run the commands below from the repository root (`/home/code/cann-recipes-infer`).

### 1. Download the weights

Download the [original GLM-5.3-Flash weights](https://huggingface.co/zai-org/GLM-5.3-Flash) (FP8) to a fixed path on every node, for example `/data/models/GLM-5.3-Flash`.

### 2. Download the dataset

The default configuration is `dataset: "InfiniteBench"`. Download `longbook_qa_eng.jsonl` from [this link](https://huggingface.co/datasets/xinrongzhang2022/InfiniteBench/blob/main/longbook_qa_eng.jsonl) and place it under `dataset/InfiniteBench/`.

> Currently supported values of `dataset`: `default` / `LongBench` / `InfiniteBench`.

### 3. Convert the weights (FP8 → HiF8)

Use `models/glm_5_3/utils/convert_model.py` to convert the released FP8 weights into a format executable at runtime. The script also rewrites `quantization_config` in `config.json`.

| Argument | Default | Description |
|------|------|------|
| `--input_hf_path` | — | **Required**, path to the FP8 HF weights |
| `--output_hf_path` | — | **Required**, output path (in-place conversion is not supported) |

```shell
# Hybrid HiF8-MXFP8-MXFP4
python3 models/glm_5_3/utils/convert_model.py \
    --input_hf_path /data/models/GLM-5.3-Flash \
    --output_hf_path /data/models/GLM-5.3-Flash-HIF8
```

### 4. Modify the configuration

Set `model_path` in `models/glm_5_3/config/glm_5_3_flash_ep8.yaml` to the converted weight path produced in the previous step (for example `/data/models/GLM-5.3-Flash-HIF8`). For the general YAML parameters, see the [YAML parameter description](../../docs/common/inference_config_guide.md). Graph mode supports `eager` and `npugraph_ex`; this model does not support the MTP feature yet.

Besides the framework-wide configuration, this model supports the following optional parameter, configured under `model_config.custom_params`:

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `enable_multi_streams` | bool | `True` | Shared-expert multi-stream. During decode the shared expert is computed on a side stream, overlapping with the dispatch / GMM / combine of the routed experts |

The current configuration uses the following parallel parameters:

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

- With `moe_tp_size=1`, the framework derives `moe_ep_size = world_size`, and the routed experts are partitioned along the expert dimension.
- `cp_size`, `attn_tp_size`, `dense_tp_size`, `moe_tp_size`, `o_proj_tp_size` and `shared_tp_size` must all be 1.

### 5. Launch multi-card inference

Once the configuration is complete, run the following command on every node at the same time:

```shell
bash executor/scripts/infer.sh --model glm_5_3 --yaml glm_5_3_flash_ep8.yaml
```

The throughput at a sequence length of 8K under different batch sizes is as follows:

| BS per card | Decode latency per step (ms) | TPS per card | Total TPS (8 cards) |
|--------|-------------------|---------|---------|
| 1 | 16.60 | 60.24 | 481.93 |
| 16 | 24.07 | 664.73 | 5317.82 |
| 64 | 35.69 | 1793.22 | 14345.76 |
| 128 | 49.88 | 2566.16 | 20529.27 |

### 6. Logs and performance profiling

- Inference logs are written to `models/glm_5_3/res/<date>/glm_5_3_<yaml_name>/log_<rank>.log` by default.
- To collect profiling data, set `model_config.enable_profiler: True` in the YAML config; results are saved under `<res_path>/prof/` for that run.
