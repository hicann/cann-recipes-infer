# 在昇腾Atlas A2/A3/950 环境上适配HunyuanVideo模型的推理

HunyuanVideo模型是一款多模态视频生成模型，提供了文生视频功能。本项目旨在提供HunyuanVideo的昇腾适配版本。

本项目基于NPU主要完成了以下优化点，具体内容可至[NPU HunyuanVideo模型推理优化实践](../../docs/models/hunyuan-video/hunyuan_video_optimization.md)查看：

- 支持NPU npu_fused_infer_attention_score融合算子，npu_rms_norm融合算子，npu_rotary_mul融合算子；
- 支持ulysses序列并行；
- 支持ring attention序列并行和通算掩盖；
- 集成step-level Dit-Cache加速方案，支持[FBCache](https://github.com/chengzeyi/ParaAttention)和[TeaCache](https://github.com/ali-vilab/TeaCache)；
- 集成[TaylorSeer](https://github.com/Shenyi-Z/TaylorSeer) Dit-Cache加速方案，支持自定义DiT Cache方案，具备warmup、cutoff、offload功能；
- 支持VAE并行；
- 支持[UAA: Ulysses Anything Attention](https://cache-dit.readthedocs.io/en/latest/user_guide/CONTEXT_PARALLEL/#uaa-ulysses-anything-attention)；
- 支持950PR平台的量化加速特性，涵盖MXFP8 FA激活量化及MXFP8 A8W8全量化方案。
- 支持TopK，[SVG](https://github.com/svg-project/Sparse-VideoGen)稀疏attention算法；

## 执行样例

本样例支持Atlas A2/A3/950 环境的单卡、多卡推理。
> 使用CANNLab一站式开发平台的用户可直接跳转[CANNLab一站式开发平台的快速启动](#cannlab一站式开发平台的快速启动)章节。

### CANN环境准备


1. 本样例的编译执行依赖CANN开发套件包与CANN二进制算子包，支持的CANN软件版本为`CANN 9.1.0`。

    请从[CANN软件包下载地址](https://www.hiascend.com/developer/download/community/result?module=cann&cann=9.1.0)下载`Ascend-cann-toolkit_${version}_linux-${arch}.run`与`Ascend-cann-${soc}-ops_${version}_linux-${arch}.run`软件包，并参考[CANN安装文档](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/910/softwareinst/instg/instg_quick.html?Mode=PmIns&OS=openEuler&Software=cannToolKit)进行安装。

    - `${soc}`表示芯片版本，如910b、A3。
    - `${version}`表示CANN包版本号，如9.1.0。
    - `${arch}`表示CPU架构，如aarch64、x86_64。


2. 安装Ascend Extension for PyTorch（torch_npu）。

   Ascend Extension for PyTorch（torch_npu）为支撑PyTorch框架运行在NPU上的适配插件，本样例支持的Ascend Extension for PyTorch版本为`v7.3.1`，PyTorch版本为`2.7.1`。

   请从[软件包下载地址](https://gitcode.com/Ascend/pytorch/releases/v7.3.1-pytorch2.7.1)下载`torch_npu-2.7.1.post3-cp311-cp311-manylinux_2_28_${arch}.whl`安装包，并参考[torch_npu安装文档](https://www.hiascend.com/document/detail/zh/Pytorch/730/configandinstg/instg/docs/zh/installation_guide/installation_description.md)进行安装。

    - `${arch}`表示CPU架构，如aarch64、x86_64。

### 依赖安装

本仓库依赖于[HunyuanVideo](https://github.com/Tencent-Hunyuan/HunyuanVideo)的开源仓库代码。

下载 HunyuanVideo 开源仓库代码：

```shell
git clone https://github.com/Tencent-Hunyuan/HunyuanVideo.git
```

下载本仓库代码：

```shell
git clone https://gitcode.com/cann/cann-recipes-infer.git
```

将 HunyuanVideo 仓库代码以**非覆盖模式**复制到本项目目录下，并进入本样例目录：

```shell
cp -rn HunyuanVideo/* cann-recipes-infer/models/hunyuan-video
cd cann-recipes-infer/models/hunyuan-video
```

```shell
# 安装Python依赖，仅支持python 3.11
pip install -r requirements.txt
```
Atlas A2/A3 使用默认的 `blitz_sparse_attention` 后端时，按以下步骤编译算子。Atlas A5 请跳过这一步，按[块稀疏 Attention](#块稀疏-attention)中的说明选择 BSA 或 QBSA。

```bash
git clone https://gitcode.com/cann/ops-transformer.git
cd ops-transformer

# 安装依赖
yum install patch  #centos/euleros使用yum
# apt install patch   #ubuntu/debian使用apt

pip install -r requirements.txt

bash build.sh --make_clean --experimental -j96 --pkg --soc=ascend910_93 --ops=blitz_sparse_attention #（--soc，A2：ascend910b，A3：ascend910_93）
./build/cann-ops-transformer-custom_linux-"$(uname -i)".run
(cd experimental/attention/blitz_sparse_attention/torch_interface && bash build.sh custom)

# short test: kernel & python api (remove 'test_joint.py' to run full test suite)
(cd experimental/attention/blitz_sparse_attention/benchmark && pytest test_joint.py)
```


### 准备模型权重
以下命令默认已在上一步进入 `cann-recipes-infer/models/hunyuan-video` 目录。
| 模型      | 版本                                           |
|---------|----------------------------------------------|
| HunyuanVideo | [HunyuanVideo](https://huggingface.co/tencent/HunyuanVideo#download-pretrained-models) |
| text_encoder | [llava-llama-3-8b](https://huggingface.co/xtuner/llava-llama-3-8b-v1_1-transformers) |
| text_encoder_2 | [CLIP](https://huggingface.co/openai/clip-vit-large-patch14) |

权重下载依赖`huggingface_hub[cli]`，安装方式如下：

```shell
python -m pip install "huggingface_hub[cli]"
```

**准备HunyuanVideo模型权重**，默认本地路径在`ckpts`：

```shell
huggingface-cli download tencent/HunyuanVideo --local-dir ./ckpts
```

国内用户可以考虑使用hf-mirror镜像：
```shell
HF_ENDPOINT=https://hf-mirror.com huggingface-cli download tencent/HunyuanVideo --local-dir ./ckpts
```

**准备text_encoder模型权重**:

```shell
huggingface-cli download xtuner/llava-llama-3-8b-v1_1-transformers --local-dir ./ckpts/llava-llama-3-8b-v1_1-transformers
```

为了节省npu内存，将llama3中的llm部分切分到`text_encoder`目录：
```shell
python hyvideo/utils/preprocess_text_encoder_tokenizer_utils.py --input_dir ckpts/llava-llama-3-8b-v1_1-transformers --output_dir ckpts/text_encoder
```

**准备text_encoder2模型权重**:

```shell
huggingface-cli download openai/clip-vit-large-patch14 --local-dir ./ckpts/text_encoder_2
```


```shell
hunyuan-video/
├── hyvideo/
|   └──...
├── scripts/
│   └──...
├── ckpts/
│  ├──README.md
│  ├──hunyuan-video-t2v-720p
│  │  ├──transformers
│  │  │  ├──mp_rank_00_model_states.pt
│  │  │  ├──mp_rank_00_model_states_fp8.pt
│  │  │  ├──mp_rank_00_model_states_fp8_map.pt
├  │  ├──vae
│  ├──text_encoder
│  ├──text_encoder_2
├──...
└──...
```

#### 自定义模型权重路径

所有预置 YAML 的 `model_args.model-base` 默认写为 `"ckpts"`，对应 `models/hunyuan-video/ckpts`。如需使用自定义权重目录，直接修改 YAML 中的 `model-base` 即可。DiT 权重默认从 `model-base` 下自动查找；如需单独指定 DiT 权重（例如 FP8 checkpoint），可在 `model_args` 中额外配置 `dit-weight`。其他 YAML 配置项说明可见下文“快速启动”章节。

### 快速启动

以下命令默认在 `cann-recipes-infer/models/hunyuan-video` 目录下执行。本样例通过 `bash infer.sh` 拉起，推理参数集中在 `config/*.yaml` 维护。

#### 1. 配置 CANN 环境变量

执行推理前先完成 CANN 环境变量配置（参考 [Ascend 社区](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/softwareinst/instg/instg_0000.html?Mode=PmIns&InstallType=localpack&OS=Ubuntu)）：

```shell
source /usr/local/Ascend/cann/set_env.sh
```

> 注意：`PYTHONPATH` 不会也不应全局设置项目根路径，`mm_function.sh` 会在 `torchrun` 子进程中按需注入，避免影响 CANN TBE 编译器的内置 Python 解释器。

#### 2. 选择推理配置

`config/` 目录下已预置以下 YAML，分别对应不同的推理场景：

| YAML 文件 | 卡数 | 适用场景 |
|-----------|------|----------|
| `single.yaml` | 1 | 单卡基线；`dit_cache.method` 可选 `NoCache / FBCache / TeaCache / TaylorSeer`，yaml 内有注释展示各方法参数 |
| `single_fp8.yaml` | 1 | 单卡 + FP8 量化权重（950PR） |
| `single_sparse.yaml` | 1 | 单卡 + 块稀疏 Attention（默认 SVG，可切 TopK），`720*1280*129` 规格 |
| `sp8.yaml` | 8 | 8 卡 Ulysses 序列并行 + VAE 并行，原生规格 `720*1280*129`；`dit_cache.method` 同上可选 |
| `sp8_sparse.yaml` | 8 | 8 卡 Ulysses + 块稀疏 Attention（默认 SVG，可切 TopK），`720*1280*129` 规格；与 Dit-Cache 互斥（`dit_cache.method: NoCache`） |
| `sp8_sparse_overlap.yaml` | 8 | 8 卡 Ring + 块稀疏 Attention overlap（默认 TopK，可切 SVG），`720*1280*129` 规格；SVG overlap 暂复用普通 Ring + SVG 路径 |

#### 3. 修改模型权重路径与提示词

打开所选 YAML，按需修改 `model_args` 中的 `prompt`、`video-size`、`video-length`、`seed` 等字段；多卡 YAML 通过 `ulysses-degree / ring-degree` 控制序列并行，通过 `use-vae-parallel` 启用 VAE 并行；FP8 YAML 通过 `dit-weight` 指定量化权重路径。

YAML 中 `model_args` 会按以下规则透传给 `sample_video.py`：

| YAML 类型 | 命令行效果 | 示例 |
|-----------|-----------|------|
| 字符串/数字 | `--key value` | `infer-steps: 50` → `--infer-steps 50` |
| 布尔 `true` | `--key`（flag） | `flow-reverse: true` → `--flow-reverse` |
| 布尔 `false` | 忽略 | `use-cpu-offload: false` → 不添加 |
| 列表 | `--key v1 v2 …` | `video-size: [720, 1280]` → `--video-size 720 1280` |

#### 4. 切换要使用的 YAML

`infer.sh` 中仅需指定一行 `YAML_FILE_NAME`：

```bash
# 默认：8 卡多卡推理
export YAML_FILE_NAME=sp8.yaml

# 单卡（通过 dit_cache.method 切换 FBCache / TeaCache / TaylorSeer）
# export YAML_FILE_NAME=single.yaml
```

#### 5. 拉起推理

```shell
bash infer.sh
```

拉起过程会自动：
- 解析 YAML 中的 `world_size`、`master_port`、`entry_script`、`env_vars`、`dit_cache`、`model_args`；
- 设置通用 NPU 优化环境变量（`PYTORCH_NPU_ALLOC_CONF`、`TASK_QUEUE_ENABLE`、`CPU_AFFINITY_CONF`、`TOKENIZERS_PARALLELISM`）以及 HCCL 通信配置；
- 在 `res/<YYYYMMDD>/<model_name>/` 下自动创建日志目录，并将推理输出 `tee` 到 `log_<timestamp>.log`；如未指定 `save-path`，生成视频默认保存到 `./results/<time_flag>_seed<seed>/<prompt>.mp4`，若 YAML 中配置了 `save-path`，则保存到对应目录；
- 调用 `torchrun --nproc_per_node=<world_size>` 启动 `sample_video.py`，并将 YAML 中的 `dit_cache` 段通过 `--cache-config <yaml>` 透传给 Python 侧的 `CacheManager`。

### Dit-Cache 说明

本样例集成了多种 Dit-Cache 方案（[FBCache](https://github.com/chengzeyi/ParaAttention)、[TeaCache](https://cvpr.thecvf.com/virtual/2025/poster/33872)、[TaylorSeer](https://github.com/Shenyi-Z/TaylorSeer)），通过 YAML 的 `dit_cache` 段配置：

```yaml
dit_cache:
  method: "TeaCache"                # [NoCache, FBCache, TeaCache, TaylorSeer]
  enable_separate_cfg: true
  params:                           # 方法特有参数（覆盖内置默认值）
    rel_l1_thresh: 0.15
    coefficients: [733.226126, -401.131952, 67.5869174, -3.149879, 0.0961237896]
    warmup: 2
```

常用调参：

- **FBCache `rel_l1_thresh`**：L1 差异阈值。`rel_l1_thresh=0.1` 时 DiT 加速比约 2.0；阈值越大越快，精度损失越大。
- **TeaCache `rel_l1_thresh / coefficients / warmup`**：累积 L1 阈值、多项式重缩放系数、前 N 步强制完整计算。`rel_l1_thresh=0.1` 约 1.6 倍加速，`rel_l1_thresh=0.15` 约 2.1 倍加速。
- **TaylorSeer `n_derivatives / skip_interval_steps / warmup / cutoff_steps / offload`**：Taylor 展开阶数、跳算间隔、前后强制完整计算步数、是否 offload 到 CPU。**`720*1280*129` 规格开启 offload 需保证 400GB 以上主机内存。**

> **内存提示**：开启 Dit-Cache 后内存占用会略增。若剩余可用内存过低（如不足 100MB），可在 YAML 的 `env_vars` 中移除/改写 `PYTORCH_NPU_ALLOC_CONF`，并在 `model_args` 中启用 `use-cpu-offload: true`。

### 量化

通过单卡 FP8 YAML（`single_fp8.yaml`）直接启用；也可向任意 YAML 的 `model_args` 添加：

- `fa-mxfp8: true`：启用 MXFP8 FA 激活值量化；
- `mm-mxfp8: true`：启用 MXFP8 A8W8 量化（per-channel 直转）。

量化**支持多卡推理**，**仅支持 950PR**。

### 块稀疏 Attention

在启动 YAML 顶层加 `sparse:` 段即可启用（单卡参考 `config/single_sparse.yaml`，多卡参考 `config/sp8_sparse.yaml`），`sparse.method` 可选 `no_sparse / TopK / SVG`；无 `sparse:` 段或 `method: no_sparse` 时稀疏分支关闭。`block_size_Q/K`、`model`、以及 `params.TopK / params.SVG` 各自的策略参数全部内联到同一份 yaml 中，不再依赖独立的 `sparse_config.yaml`。

TopK 和 SVG 分别在 `sparse.params.TopK` 和 `sparse.params.SVG` 下设置 `attn_backend`。后端只影响选中块的注意力计算。未设置时默认使用 Blitz，程序不会根据硬件自动切换。

| 硬件平台 | `attn_backend` | 适用场景及依赖 |
| --- | --- | --- |
| Atlas A2/A3 | [`blitz_sparse_attention`](https://gitcode.com/cann/ops-transformer/blob/master/experimental/attention/blitz_sparse_attention/docs/aclnnBlitzSparseAttention.md) | 默认后端，需按上文编译 Blitz。 |
| Atlas A5（950PR/950DT） | [`block_sparse_attn`](https://gitcode.com/cann/ops-transformer/blob/master/attention/block_sparse_attention/docs/aclnnBlockSparseAttention.md) | 非量化推理（BF16/FP16），使用 `torch_npu.npu_block_sparse_attention`，无需额外编译扩展。 |
| Atlas A5（950PR/950DT） | [`quant_block_sparse_attn`](https://gitcode.com/cann/ops-transformer/blob/master/experimental/attention/quant_block_sparse_attn/docs/QuantBlockSparseAttnMx.md) | MXFP8 量化推理，需安装 QBSA 算子包及 PyTorch 扩展。将 `QBSA_CUSTOM_OPS_PATH` 指向 `custom_ops_lib*.so` 文件或其所在目录。 |

本模型的 `head_dim` 为 128。两种 A5 后端均可使用样例的 `block_size_Q: 128` 和 `block_size_K: 512`。QBSA 要求 Q 块长为 128，KV 块长为 128 的倍数。SVG 还要求两种块长都能整除 512。其他规格见表中算子文档。

约束与注意事项：
- **支持单卡、Ulysses 多卡和 Ring Attention 多卡**：`hyvideo/sparse/sparse_block.py` 已适配 Ulysses 序列并行的 all-to-all 通信，`sample_video.py` 在 `ulysses_degree > 1` 时会自动调用 `apply_head_reorder_for_load_balance` 做 head 级负载均衡。Ring + TopK 支持普通路径和 overlap 路径；Ring + SVG overlap 暂复用普通 Ring + SVG 路径。详见[优化文档](https://gitcode.com/cann/cann-recipes-infer/blob/master/docs/models/hunyuan-video/hunyuan_video_optimization.md)联合优化章节。
- **与 Dit-Cache 互斥**：`sample_video.py` 启用 sparse 时会替换**所有** double/single block 的 forward，会覆盖 FBCache / TeaCache / TaylorSeer 设置的 block forward；同时启用时只有 sparse 生效，故 `single_sparse.yaml` / `sp8_sparse.yaml` 都固定 `dit_cache.method: NoCache`。
- **TopK 前置**：选择 `TopK` 时需先运行 `module/blockwise_sparse/offline_profiling/offline_profiling_hyvideo.py` 生成 sparsity 文件（路径由 yaml 中 `sparse.params.TopK.sparsity_files_path` 指定，规格须与 `video-size / video-length` 一致——单卡默认 `320*480*65`，多卡默认 `720*1280*129`），详见[优化文档](https://gitcode.com/cann/cann-recipes-infer/blob/master/docs/models/hunyuan-video/hunyuan_video_optimization.md) `TopK` 章节。

### 性能分析

本样例支持 Ascend PyTorch Profiler 接口采集并分析模型性能，在 YAML 的 `model_args` 中添加 `prof-dit: true` 即可启用性能分析，分析文件默认保存在 `.prof` 路径。具体使用方法请参考 CANN 社区文档[性能分析](https://www.hiascend.com/document/detail/zh/canncommercial/80RC3/devaids/devtools/profiling/atlasprofiling_16_0006.html)。**支持多卡推理**。

### 多卡推理约束与并行配置组合

本样例适配了 Ulysses / Ring Attention 两种序列并行方法，原生 HunyuanVideo 在 8 卡 Atlas 800I A2 上支持 `720*1280*129` 及以上规格。多卡推理需满足以下约束：

1. 混合并行策略约束：`world_size == ulysses-degree * ring-degree`（由 YAML 中 `world_size` 与 `ulysses-degree / ring-degree` 共同决定，`mm_function.sh` 会将 `world_size` 映射为 `torchrun --nproc_per_node`）；
2. 视频规格约束：`H % 16 % <SP number> == 0 or W % 16 % <SP number> == 0`；
3. 序列并行度约束：`<head num> % <SP number> == 0`，其中 `<head num> = 24`。

要使用不同的并行配置组合时，复制 `sp8.yaml` 并修改 `world_size / ulysses-degree / ring-degree / video-size / video-length` 即可：

|     video-size        | video-length | ulysses-degree x ring-degree | world_size |
|-----------------------|--------------|------------------------------|------------|
| 1280 720 or 720 1280  | 129          | 8x1, 4x2, 2x4, 1x8           | 8          |
| 1280 720 or 720 1280  | 129          | 1x5                          | 5          |
| 1280 720 or 720 1280  | 129          | 4x1, 2x2, 1x4                | 4          |
| 1280 720 or 720 1280  | 129          | 3x1, 1x3                     | 3          |
| 1280 720 or 720 1280  | 129          | 2x1, 1x2                     | 2          |
| 1104 832 or 832 1104  | 129          | 4x1, 2x2, 1x4                | 4          |
| 1104 832 or 832 1104  | 129          | 3x1, 1x3                     | 3          |
| 1104 832 or 832 1104  | 129          | 2x1, 1x2                     | 2          |
| 960 960               | 129          | 6x1, 3x2, 2x3, 1x6           | 6          |
| 960 960               | 129          | 4x1, 2x2, 1x4                | 4          |
| 960 960               | 129          | 3x1, 1x3                     | 3          |
| 960 960               | 129          | 1x2, 2x1                     | 2          |
| 960 544 or 544 960    | 129          | 6x1, 3x2, 2x3, 1x6           | 6          |
| 960 544 or 544 960    | 129          | 4x1, 2x2, 1x4                | 4          |
| 960 544 or 544 960    | 129          | 3x1, 1x3                     | 3          |
| 960 544 or 544 960    | 129          | 1x2, 2x1                     | 2          |
| 832 624 or 624 832    | 129          | 4x1, 2x2, 1x4                | 4          |
| 832 624 or 624 832    | 129          | 3x1, 1x3                     | 3          |
| 832 624 or 624 832    | 129          | 2x1, 1x2                     | 2          |
| 720 720               | 129          | 1x5                          | 5          |
| 720 720               | 129          | 3x1, 1x3                     | 3          |

**VAE 并行**：在多卡 YAML 中置 `use-vae-parallel: true` 即可启用。

**UAA（Ulysses Anything Attention）**：在 YAML 中置 `ulysses-anything: true` 可启用。开启后解除对视频规格 `H, W` 的整除约束，解除 `<head num> % <SP number> == 0` 的约束，支持 `<head num>` 大于 `<SP number>`（`<head num> = 24`）。**UAA 仅支持纯 Ulysses，不支持 Ulysses + Ring Attention 混合序列并行策略。**

## 附录：公共环境变量说明

以下环境变量由 `executor/scripts/mm_function.sh` 在启动时统一设置（作为默认值，可通过 YAML 的 `env_vars` 覆盖）：

- `PYTORCH_NPU_ALLOC_CONF='expandable_segments:True'`：PyTorch 针对昇腾 NPU 的内存分配配置，启用"可扩展内存段"减少 OOM 风险；
- `TASK_QUEUE_ENABLE=2`：开启 task_queue 算子下发队列 Level 2 优化；
- `CPU_AFFINITY_CONF=1`：开启粗粒度绑核；
- `TOKENIZERS_PARALLELISM=false`：禁用 tokenizers 并行化；
- 自动设置 HCCL 通信相关的 `HCCL_IF_IP / HCCL_IF_BASE_PORT / HCCL_CONNECT_TIMEOUT / HCCL_EXEC_TIMEOUT`。

指定参与推理的设备：`export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` 后再执行 `bash infer.sh`。

## CANNLab一站式开发平台的快速启动

本章节面向使用CANNLab一站式开发平台的用户，平台已预置完整的 CANN 环境和torch_npu环境，按以下步骤即可在单卡上完成 Hunyuan-Video 文生视频推理。

### 1. 安装 Miniconda 并创建 Python 虚拟环境 (可选)

CANNLab一站式开发平台的裸机Python环境中预装了torch和torch_npu，如果用户想要自行管理虚拟环境，可选执行此步骤。

若当前环境未预装 conda，在用户目录下安装 Miniconda（无需 root 权限）：

```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-aarch64.sh -O /tmp/miniconda.sh
bash /tmp/miniconda.sh -b -p $HOME/miniconda3
source $HOME/miniconda3/etc/profile.d/conda.sh
echo "source $HOME/miniconda3/etc/profile.d/conda.sh" >> ~/.bashrc   # 永久生效
```

说明：x86_64 机器将命令中的 `aarch64` 替换为 `x86_64`。

初次创建conda环境需要接受 Anaconda 频道的 Terms of Service：

```bash
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
```

创建并激活 Python 环境：

```bash
conda create -n hunyuan python=3.11 -y
conda activate hunyuan
```

### 2. 修改 `infer_platform.sh` 中的两处路径

打开 `infer_platform.sh`，按本机实际情况修改「User configuration」段的两个路径：

```bash
WEIGHTS_DIR="/mnt/workspace/gitCode/cann/models"                     # 权重与 HF cache 的存放目录
CANN_SET_ENV="/home/developer/Ascend/ascend-toolkit/set_env.sh"      # 平台 CANN 的 set_env.sh
```

### 3. 一键拉起推理

```bash
cd cann-recipes-infer/models/hunyuan-video
bash infer_platform.sh
```

前置条件：已完成 §1（可选：激活conda 环境）。脚本本身会依次完成：source CANN 环境脚本 → 安装 Python环境 → 合入上游 HunyuanVideo 源码 → 通过 hf-mirror 下载权重 → 生成指向本地权重的临时 YAML → 启动单卡推理。各步骤均幂等，已完成的环节会自动跳过。

说明：`infer_platform.sh` 会读取 `/models/hunyuan-video/config/single_platform.yaml` 作为平台模板，目前默认规格为 81 帧 360*640。脚本会校验 torch / torch_npu wheel 的 SHA256，并固定上游 HunyuanVideo 源码 commit。普通 `infer.sh` 与CANNLab一站式开发平台启动互不影响。

生成结果位于 `output/platform_results/*/*.mp4`。
