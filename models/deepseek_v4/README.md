# DeepSeek-V4 Inference on NPU
## 概述
DeepSeek团队发布了最新的模型DeepSeek-V4，本实践基于DeepSeek开源代码进行迁移，并在CANN平台上完成性能优化，支持在昇腾`Atlas A3 Pod`平台和`Ascend 950`平台部署。

- 本实践的优化特性和性能Benchmark可参见[NPU DeepSeek-V4推理优化实践](../../docs/models/deepseek_v4/deepseek_v4_inference_guide.md)。

---

## 硬件要求
产品型号：Atlas A3 Pod 系列、Ascend 950 系列

操作系统：Linux ARM（Atlas A3 Pod）、Linux x86（Ascend 950）、Linux ARM（Ascend 950 Docker 部署）

驱动版本：Ascend HDK 25.5.1
> npu-smi info 检查Ascend NPU固件和驱动是否正确安装。如果已安装，通过命令`npu-smi info`确认版本是否为`25.5.1`。如果未安装或者版本不是`25.5.1`，请先下载[固件和驱动包](https://www.hiascend.com/hardware/firmware-drivers/community?product=6&model=33&cann=9.0.0-beta.2&driver=Ascend+HDK+25.5.1)，并根据[指导](https://hiascend.com/document/redirect/CannCommunityInstSoftware)自行安装。

---

## CANNLab一站式开发平台指南

CANNLab一站式开发平台已预置部署运行环境，使用CANNLab一站式开发平台时请以本章节为准，无需重复执行标准流程中的软件包安装步骤。

- **模型支持**：CANNLab一站式开发平台环境为 Atlas A3 8卡环境，仅支持部署 DeepSeek-V4 Flash。
- **环境部署**：平台已搭建好运行环境，无需重复安装 CANN、PyTorch 和 torch_npu。
- **CANN 路径**：CANN 安装路径为 `/home/developer/Ascend/cann`，涉及 `cann_path` 的脚本（如权重转换前的 `source` 命令）均需使用此路径。
- **YAML 配置**：CANNLab一站式开发平台请使用 `ci_a3/deepseek_v4_flash_rank_16_16ep_w8a8_platform.yaml` 作为配置文件。由于CANNLab一站式开发平台和 A3 Pod 硬件核数差异，本实践不支持多流控核，yaml 配置中 `enable_limit_core` 需设置为 `False`。


> 以下环境准备和快速启动章节适用于非CANNLab一站式开发平台环境，CANNLab一站式开发平台用户请根据上述差异调整对应步骤。

---

## 环境准备

请选择 Docker 镜像部署或 Conda 安装中的一种方式。

### Docker 镜像部署

#### Atlas A3 Docker 部署

A3 使用预置 ARM 镜像，镜像中已包含本实践所需的 PyTorch、torch_npu、torchair 和 CANN 运行环境。从 [A3 ARM 镜像地址](https://cann-ai.obs.cn-north-4.myhuaweicloud.com/cann-quantization/DeepSeek/cann9.2.0.pt2.9.0_dsv4_aarch_a3_image_custom_20260827.tar) 下载 docker 镜像，上传到 A3 服务器的每个节点，并在每个节点执行：

```text
docker load -i cann9.2.0.pt2.9.0_dsv4_aarch_a3_image_custom_20260827.tar
```

##### 拉起 docker 容器

在各个节点上通过如下脚本拉起容器，默认容器名为 `cann_recipes_infer`。请将权重路径和源码路径挂载到容器中。

```text
docker run -u root -itd --name cann_recipes_infer --ulimit nproc=65535:65535 --ipc=host \
    --device=/dev/davinci0     --device=/dev/davinci1 \
    --device=/dev/davinci2     --device=/dev/davinci3 \
    --device=/dev/davinci4     --device=/dev/davinci5 \
    --device=/dev/davinci6     --device=/dev/davinci7 \
    --device=/dev/davinci8     --device=/dev/davinci9 \
    --device=/dev/davinci10    --device=/dev/davinci11 \
    --device=/dev/davinci12    --device=/dev/davinci13 \
    --device=/dev/davinci14    --device=/dev/davinci15 \
    --device=/dev/davinci_manager --device=/dev/devmm_svm \
    --device=/dev/hisi_hdc \
    -v /home/:/home \
    -v /data:/data \
    -v /etc/localtime:/etc/localtime \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /etc/ascend_install.info:/etc/ascend_install.info -v /var/log/npu/:/usr/slog \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi -v /sys/fs/cgroup:/sys/fs/cgroup:ro \
    -v /usr/local/dcmi:/usr/local/dcmi -v /usr/local/sbin:/usr/local/sbin \
    -v /etc/hccn.conf:/etc/hccn.conf -v /root/.pip:/root/.pip \
    -v /etc/hosts:/etc/hosts -v /usr/bin/hostname:/usr/bin/hostname \
    --net=host --shm-size=128g --privileged \
    cann9.2.0.pt2.9.0_dsv4_aarch_a3_image_custom_20260827:latest /bin/bash
```

进入容器后，将源码挂载或放置在 `/home/code/cann-recipes-infer`，并按“修改配置”和“拉起多卡推理”章节执行。容器名和镜像 tag 必须与上述命令保持一致。

#### Atlas A5 Docker 部署（Linux ARM）

##### 下载并导入镜像

在各个 Ascend 950 Linux ARM 节点上，从 [A5 ARM 镜像地址](https://cann-ai.obs.cn-north-4.myhuaweicloud.com/cann-quantization/DeepSeek/cann9.3.0.pt2.13.0_dsv4.1_aarch_a5_image_custom_20261130v2.tar) 下载镜像并导入。

```bash
docker load -i cann9.3.0.pt2.13.0_dsv4.1_aarch_a5_image_custom_20261130v2.tar
```

##### 启动并进入容器

将 DeepSeek-V4 源码放在宿主机的 `/home/code/cann-recipes-infer`，并将权重放在 `/data` 下。在各节点执行以下命令，容器会挂载宿主机的 `/home` 和 `/data`。

```bash
docker run -u root -itd --name cann_recipes_infer --ulimit nproc=65535:65535 --ipc=host \
    --device=/dev/davinci0 \
    --device=/dev/davinci1 \
    --device=/dev/davinci2 \
    --device=/dev/davinci3 \
    --device=/dev/davinci4 \
    --device=/dev/davinci5 \
    --device=/dev/davinci6 \
    --device=/dev/davinci7 \
    --device=/dev/davinci_manager --device=/dev/devmm_svm \
    --device=/dev/hisi_hdc \
    --device=/dev/ummu --device=/dev/uburma \
    -v /usr/local/sbin/urma_perftest:/usr/local/sbin/urma_perftest \
    -v /usr/bin/urma_admin:/usr/bin/urma_admin \
    -v /usr/lib64:/usr/lib64 -v /usr/lib:/usr/lib \
    -v /home/:/home -v /data:/data \
    -v /etc/localtime:/etc/localtime \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /etc/ascend_install.info:/etc/ascend_install.info -v /var/log/npu/:/usr/slog \
    -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi -v /sys/fs/cgroup:/sys/fs/cgroup:ro \
    -v /usr/local/dcmi:/usr/local/dcmi -v /usr/local/sbin:/usr/local/sbin \
    -v /etc/hccn.conf:/etc/hccn.conf -v /root/.pip:/root/.pip \
    -v /etc/hosts:/etc/hosts -v /usr/bin/hostname:/usr/bin/hostname \
    -v /etc/hixlep:/etc/hixlep -v /lib/route.conf:/lib/route.conf \
    -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json \
    --net=host --shm-size=128g --privileged \
    cann9.3.0.pt2.13.0_dsv4.1_aarch_a5_image_custom_20261130v2:latest /bin/bash
```

```bash
docker exec -it cann_recipes_infer bash
```

##### 配置运行环境

在容器内进入 `/home/code/cann-recipes-infer`，修改 `executor/scripts/set_env.sh` 中的节点 IP，将 `cann_path` 设为 `/usr/local/Ascend/cann`，然后按[快速启动](#快速启动)准备权重和运行推理。

### Conda 安装

#### Atlas A5 部署

以下步骤适用于 Linux x86。请先激活 Python 3.11 Conda 环境。

1. 安装 PyTorch 和 Ascend Extension for PyTorch（torch_npu）。

   `torch_npu` 为 PyTorch 在 NPU 上运行提供适配。执行：

   ```shell
   python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu

   mkdir -p /tmp/torch_npu_290_daily
   cd /tmp/torch_npu_290_daily
   wget -O pytorch_v2.9.0_py311.tar.gz \
     "https://pytorch-package.obs.cn-north-4.myhuaweicloud.com/pta/Daily/v2.9.0/20260903.1/pytorch_v2.9.0_py311.tar.gz"
   tar -xzf pytorch_v2.9.0_py311.tar.gz
   python -m pip install --no-deps \
     ./torch_npu-2.9.0.post7.dev20260903-cp311-cp311-manylinux_2_28_x86_64.whl
   ```

2. 下载项目源码并安装 Python 依赖。

   ```shell
   git clone https://gitcode.com/cann/cann-recipes-infer.git
   cd cann-recipes-infer
   python -m pip install -r ./models/deepseek_v4/requirements.txt
   ```

3. 安装 CANN 软件包。

   本实践依赖 CANN 开发套件包（toolkit）和与目标硬件匹配的二进制算子包（ops），支持 CANN 9.2.0。请从 [CANN 下载页面](https://www.hiascend.com/cann/download)选择对应架构的 weekly 版本。下载后，按以下命令依次安装 toolkit 和 ops 软件包：

   ```shell
   chmod +x Ascend-cann-toolkit_<version>_linux-<arch>.run
   ./Ascend-cann-toolkit_<version>_linux-<arch>.run --install
   chmod +x Ascend-cann-kernels-<product>_<version>_linux.run
   ./Ascend-cann-kernels-<product>_<version>_linux.run --install
   ```

   多节点部署时，各节点应使用相同的 CANN、驱动和固件版本。

   CANN 安装完成后，根据实际安装路径加载环境变量：

   ```shell
   cann_path=/usr/local/Ascend/cann
   source "${cann_path}/bin/setenv.bash"
   ```

   新建终端后，重新加载 CANN 环境脚本即可。

4. 配置样例运行环境。

   修改 `executor/scripts/set_env.sh` 中的节点 IP 和 CANN 安装路径。其中 `cann_path` 需与实际的 CANN 安装路径保持一致，例如 `/usr/local/Ascend/cann`。

---

## 快速启动

### 下载数据集
  从[链接](https://huggingface.co/datasets/xinrongzhang2022/InfiniteBench/blob/main/longbook_qa_eng.jsonl)中下载长序列输入数据集longbook_qa_eng，并上传到各个节点上新建的路径`dataset/InfiniteBench`下。
  ```shell
  mkdir -p dataset/InfiniteBench
  ```

### 下载权重

  下载[DeepSeek-V4-Flash原始Hybrid FP8-MXFP4权重](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)或[DeepSeek-V4-Pro原始Hybrid FP8-MXFP4权重](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro)，并上传到各节点的某个固定的路径下，比如`/data/models/deepseek_v4_hybrid_fp8_mxfp4`。

### 转换权重中的config.json
  使用原生`Hybrid FP8-MXFP4版本权重`执行推理时需要执行这一步骤，其他场景跳过该步骤。在各个节点上进入 `models/deepseek_v4` 目录，使用`utils/convert_config.py` 脚本完成权重路径下的config.json转换。

  **注意：** 该步骤不会对权重进行任何处理，仅将新生成的config.json覆盖原始config.json，如需保留原始config.json，请自行备份

  如果权重config.json转换的运行环境为NPU，需要先执行：

  ```shell
  cann_path=/usr/local/Ascend/cann  # cann包安装路径
  source ${cann_path}/bin/setenv.bash
  ```

  >入参介绍：`input_fp8_hf_path`：原始权重路径；`moe_activation_bits`：MoE路由专家激活量化位宽，默认`8`（W4A8），如需启用A4W4 MXFP4（仅支持Ascend 950系列）请设置为`4`；

  拉起示例：

  ```shell
  # 默认生成W4A8量化配置（适用于原生Hybrid FP8-MXFP4权重）
  python utils/convert_config.py --input_fp8_hf_path /data/models/deepseek_v4

  # 生成A4W4 MXFP4量化配置，适用于Ascend 950系列
  python utils/convert_config.py --input_fp8_hf_path /data/models/deepseek_v4 --moe_activation_bits 4
  ```

### 转换权重

 原生`Hybrid FP8-MXFP4权重`执行推理时可跳过这一步骤，若需要使用 INT8、Hybrid INT8-INT4、Hybrid MXFP8-MXFP4 或 Hybrid HiF8-MXFP8-MXFP4 权重执行推理，在各个节点上进入 `models/deepseek_v4` 目录，使用`utils/convert_model.py` 脚本完成 Hybrid FP8-MXFP4 到 INT8/Hybrid INT8-INT4 /Hybrid MXFP8-MXFP4 /Hybrid HiF8-MXFP8-MXFP4 权重转换。

  >入参介绍：`input_fp8_hf_path`：原始权重路径；`output_hf_path`：转换后输出的权重路径；`quant_type`：量化模式；`quant_param_path`：量化参数文件夹路径（仅适用于DeepSeek-V4-Pro的Hybrid INT8-INT4量化）

  如果权重转换的运行环境为NPU，需要先执行：

  ```shell
  cann_path=/usr/local/Ascend/cann  # cann包安装路径
  source ${cann_path}/bin/setenv.bash
  ```

  如果想要获取DeepSeek-V4-Pro的Hybrid INT8-INT4 量化权重，需要预先从[Hybrid INT8-INT4 量化参数](https://cann-ai.obs.cn-north-4.myhuaweicloud.com/cann-quantization/DeepSeek/dsv4_pro_moe_w4-int.tar.gz)中下载量化参数并解压缩。

  权重转换拉起示例：

  ```shell
  # 转换为W8A8-INT8权重，适用于Atlas A3 Pod系列
  python utils/convert_model.py --input_fp8_hf_path /data/models/deepseek_v4  --output_hf_path /data/models/deepseek_v4_int8_w8a8 --quant_type w8a8-int

  # 转换为Hybrid INT8-INT4权重，适用于Atlas A3 Pod系列，DeepSeek-V4-Pro模型
  python utils/convert_model.py --input_fp8_hf_path /data/models/deepseek_v4  --output_hf_path /data/models/deepseek_v4_int4_w4a8 --quant_type w4a8-int --quant_param_path /path/to/your_quant_param_folder

  # 转换为Hybrid MXFP8-MXFP4权重，适用于Ascend 950系列
  python utils/convert_model.py --input_fp8_hf_path /data/models/deepseek_v4  --output_hf_path /data/models/deepseek_v4_hybrid_mxfp8_mxfp4 --quant_type w4a8-mx

  # 转换为Hybrid MXFP4-MXFP4（A4W4）权重，适用于Ascend 950系列
  python utils/convert_model.py --input_fp8_hf_path /data/models/deepseek_v4  --output_hf_path /data/models/deepseek_v4_hybrid_mxfp4_a4w4 --quant_type w4a4-mx

  # 转换为Hybrid HiF8-MXFP8-MXFP4权重，适用于Ascend 950系列
  python utils/convert_model.py --input_fp8_hf_path /data/models/deepseek_v4  --output_hf_path /data/models/deepseek_v4_hybrid_hif8_mxfp8_mxfp4 --quant_type w4a8-mx-hif

  ```

### 修改配置
- 在各个节点上修改公共环境脚本 `cann-recipes-infer/executor/scripts/set_env.sh` 中的如下字段:
   - `IPs`：离线模式配置所有节点的IP，按照rank id排序，多个节点的ip通过空格分开，例如：`('xxx.xxx.xxx.xxx' 'xxx.xxx.xxx.xxx')`。
   - `PREFILL_IPS` / `DECODE_IPS`：在线 PD 模式分别配置 prefill 和 decode 节点 IP。
   - `cann_path`: CANN软件包安装路径，例如`/usr/local/Ascend/cann`。
- `executor/scripts/infer.sh` 会先加载公共环境脚本 `executor/scripts/set_env.sh`；然后再继续加载模型私有环境脚本 `models/deepseek_v4/set_env.sh`。
- 在Atlas A3 Pod各个节点上修改 `config/ci_a3` 路径下需要执行的yaml文件中的 `model_config.model_path` 真实路径；在Ascend 950各个节点上修改 `config/ci_950` 路径下需要执行的yaml文件中的 `model_config.model_path` 路径。通用 YAML 配置说明可参见[YAML参数描述](../../docs/common/inference_config_guide.md)。

- 在 yaml 配置中，默认采用 `npugraph_ex` 执行方式。这一后端是 NPU 平台全新推出的高性能图计算组件，其基于 CANN 的 AclGraph（对标 CUDAGraph）底层能力，深度融合了一系列 NPU 架构的亲和调度和图优化技术。从落地层面来看，`npugraph_ex` 具备以下显著优势：可快速接入 PyTorch 生态、能无缝集成到 SGLang、vLLM 等主流推理框架中，同时保障极致的运行性能。

- 除框架统一配置之外，DeepSeek-V4 还额外支持以下特性，放置在 YAML 文件 `model_config` 的 `custom_params` 字段下：

  | 参数名 | 类型 | 默认值 | 含义 |
  | --- | --- | --- | --- |
  | `enable_multi_streams` | bool | `false` | 启用模型内多流并行，主要用于 decode 阶段 MLA、Indexer、Compressor、MoE shared expert 等模块的并行调度；同一模型实例内顺序执行的层（含 DSpark proposal blocks）复用同步 Event，减少逐层分配开销，无需额外配置。 |
  | `enable_limit_core` | bool | `false` | 在 Atlas A3 上配合多流使用，对部分算子限制 AI Core 数以提升多流重叠效果；开启时要求 `enable_multi_streams=True`，且不支持 `enable_pypto=True`。 |
  | `enable_pypto` | bool | `false` | 启用 PyPTO 算子路径；当前与 `enable_limit_core` 互斥。 |
  | `moe_chunk_max_len` | int | `65536` | MoE token 分发的最大 chunk 长度，用于长序列 prefill 场景规避 OOM。 |
  | `low_latency_tp` | bool | `false` | 启用低时延推理模式，适用于单请求、小 batch size 的部署场景。 |
  | `enable_fused_mlaprolog` | bool | `false` | 在 Ascend 950 上为 DeepSeek-V4-Flash 的 MXFP8 Attention 投影启用 Decode MLA Prologue 融合算子。要求 `low_latency_tp: true`，依赖安装见[下节](#安装并启用融合-mla-prologue)。 |
  | `enable_prefill_skip` | bool | `false` | 跳过 dsv4 prefill 阶段的 decoder 计算，用于 decode 性能 profiling；开启后输出无语义，MTP/DSpark 使用占位 hidden states，仅用于测试。 |

  > **使用限制**：`enable_prefill_skip` 支持 DeepSeek-V4 离线推理的 DSpark 场景。开启后prefill会跳过计算阶段，模型输出不具备语义，不能用于真实文本生成、精度评测或在线 PD 场景；其他场景需完成验证后再开启。MTP/DSpark 仅保留接口占位数据，不代表投机推理结果正确。
  | `enable_prefetch` | bool | `false` | 启用权重预取，Decode 阶段通过独立预取流提前将访存受限算子的权重从 HBM 搬入 L2 Cache，使权重搬运与主流计算重叠；要求 `enable_multi_streams=True` 且 `exe_mode=npugraph_ex`，仅支持 Atlas A3 与 Ascend 950。各平台的预取点设计与预取大小详见[NPU Prefetch 原理](../../docs/cann/zh/prefetch_principles.md)的 DeepSeek-V4 章节。 |

  > CANNLab一站式开发平台 A3 场景请使用 `ci_a3/deepseek_v4_flash_rank_16_16ep_w8a8_platform.yaml`，详见[CANNLab一站式开发平台指南](#cannlab一站式开发平台指南)。

  > **Note**: 在A3环境下，INT8 W8A8场景支持 4~64卡部署。可分别在config下的yaml文件中修改 `parallel_config.world_size`（chips * 2）配置。

### Ascend 950 低时延 TP 配置

低时延 TP 通过 MLA / LI 分卡及 Attention、O-Projection 的 TP 切分降低推理时延，适用于低 batch size 的推理场景。该功能默认关闭，仅支持 Ascend 950 离线推理（`disaggregation_mode="NONE"`），不支持 `enable_pypto=True`。

启用时在 `model_config.custom_params` 中设置 `low_latency_tp: True`，并在 `parallel_config` 中显式设置 `attn_tp_size = o_proj_tp_size = moe_tp_size = embed_tp_size = lmhead_tp_size = world_size > 1`、`cp_size = 1`，卡数须为偶数。普通推理和 DSpark 的 4 卡示例见下方启动命令。

#### 安装并启用融合 MLA Prologue

在运行推理的 Linux AArch64 容器和 Python 环境中构建两个包：`.run` 包提供 Ascend 950 算子实现，wheel 提供 infer 调用的三返回值 PyTorch 接口。以下命令使用 CANN 9.3.0 环境和[算子 PR !15632](https://gitcode.com/cann/ops-transformer/pull/15632) 对应的源码版本。

**获取源码和依赖**

```bash
source /usr/local/Ascend/cann/bin/setenv.bash
git clone --depth 1 https://gitcode.com/cann/ops-transformer.git
cd ops-transformer
git fetch --depth 1 origin refs/merge-requests/15632/head
git checkout --detach c8d173a76f0dd8a34a98b64b987c6c0b5796aed9

mkdir -p third_party
git clone https://atomgit.com/cann/ops-tensor.git third_party/ops-tensor
git -C third_party/ops-tensor checkout fb30752ed5524744cee0cd21f26db5d52e54b6e4
git -C third_party/ops-tensor submodule update --init --recursive
```

**构建并安装两个包**

在上述 `ops-transformer` 根目录执行。`.run` 构建期间也会调用 pip 安装构建依赖，请提前配置可访问的 Python 包索引。若使用备有依赖 wheel 的离线环境，可先设置 `PIP_NO_INDEX=1` 和 `PIP_FIND_LINKS` 指向本地 wheel 目录。

```bash
# Ascend 950 算子包
bash build.sh --pkg --experimental --soc=ascend950 --ops=mla_prologue_mxfp8_tp4
sh build_out/cann-ops-transformer-custom_linux-aarch64.run \
  --quiet --install-path="${ASCEND_HOME_PATH}/opp"

# 单算子 wheel；vendor_name 决定 infer 导入的 Python 包名
python3 -m pip install build setuptools wheel
bash build.sh --torch_extension --experimental --ops=mla_prologue_mxfp8_tp4 --vendor_name=mla_mxfp8
python3 -m pip install --no-deps --force-reinstall build_out/cann_ops_transformer_mla_mxfp8-1.0.0-py3-none-any.whl
```

**加载算子环境**

显式指定安装目录后，`.run` 安装器会在该目录下生成 `vendors/custom_transformer/bin/set_env.bash`。在当前终端加载该脚本，设置 `ASCEND_CUSTOM_OPP_PATH` 和 `LD_LIBRARY_PATH`，再执行安装检查。

```bash
source "${ASCEND_HOME_PATH}/opp/vendors/custom_transformer/bin/set_env.bash"
```

使用 `executor/scripts/infer.sh` 启动推理时，将 [executor/scripts/set_env.sh](../../executor/scripts/set_env.sh) 中的 `cann_path` 设为构建时使用的 CANN 路径，例如 `/usr/local/Ascend/cann`。启动脚本随后会加载[模型环境脚本](set_env.sh)，其中已包含上述 `source` 命令。若使用其他绝对路径作为 `--install-path`，请将上述命令、模型环境脚本中对应的 `source` 命令和下方 `nm` 命令中的 `${ASCEND_HOME_PATH}/opp` 替换为该路径。

**检查安装**

```bash
nm -D --defined-only "${ASCEND_HOME_PATH}/opp/vendors/custom_transformer/op_api/lib/libcust_opapi.so" \
  | grep aclnnMlaPrologueMxfp8Tp4
python3 -c 'import torch, cann_ops_transformer, cann_ops_transformer_mla_mxfp8; print(torch.ops.cann_ops_transformer.mla_prologue_mxfp8_tp4.default._schema)'
```

第一条命令应列出 `aclnnMlaPrologueMxfp8Tp4` 和 `aclnnMlaPrologueMxfp8Tp4GetWorkspaceSize`。第二条命令打印的签名应以 `-> (Tensor, Tensor, Tensor)` 结尾。

**启用融合 Decode**

在单请求 Decode 场景下，启用融合 MLA Prologue 需要同时满足以下条件。

- **Token 数 `M`**：主模型本轮处理 1 个输入 token 和 `num_speculative_tokens` 个草稿 token，因此 `M = 1 + num_speculative_tokens`。算子支持 `M=4`（MTP3）和 `M=8`（MTP7）。
- **MLA 张量并行度 `MLA TP`**：在本文的低时延 TP 配置下，`MLA TP = world_size / 2`。算子支持 `MLA TP=4`（8 卡）和 `MLA TP=8`（16 卡）。上文的 4 卡示例对应 `MLA TP=2`，无法启用该算子。

满足以上条件后，在 `model_config.custom_params` 中启用以下两个开关。

```yaml
model_config:
  custom_params:
    low_latency_tp: true
    enable_fused_mlaprolog: true
```

### DSpark投机推理配置

DeepSeek-V4 Flash支持通过DSpark草稿模型一次生成多个Draft Token，再由主模型批量校验。DSpark支持Ascend 950系列，4卡离线推理示例为[deepseek_v4_flash_rank_4_4ep_dspark.yaml](config/ci_950/deepseek_v4_flash_rank_4_4ep_dspark.yaml)，实现说明见[DSpark方案](../../docs/models/deepseek_v4/deepseek_v4_inference_guide.md#dspark)。

**权重准备：**

- 将 `model_config.model_path` 设置为配套DSpark权重目录，包含主模型和 `mtp.*` 草稿权重。使用独立草稿目录时，设置 `speculative_config.draft_model_path`；草稿模型仍共享主模型的Embedding和LM Head，需使用配套权重及相同词表。
- 草稿配置需包含 `dspark_target_layer_ids`（主模型辅助输出层）和 `dspark_block_size`（每组候选数）。`n_mtp_layers` 表示草稿stage数，可由权重目录下的 `inference/config.json` 补充，无需在YAML中重复设置。

**参数配置：**

以下字段位于 `speculative_config`，其余配置沿用前文说明。

| 参数名 | 示例值 | 含义 |
| --- | --- | --- |
| `method` | `"dspark"` | 选择DSpark；原生MTP使用 `"mtp"`。 |
| `num_speculative_tokens` | `7` | 每轮最大候选Token数；`0` 关闭投机推理。启用DSpark时优先使用该值，并覆盖权重配置中的 `dspark_block_size`。 |
| `draft_model_path` | `""` | 草稿权重目录；空字符串复用 `model_config.model_path`。 |
| `confidence_threshold` | `0.0` | 候选置信度阈值，范围为 `[0, 1]`；`0` 关闭前缀截断。 |
| `draft_temperature` | 空值 | 草稿采样温度，非负；空值继承请求温度。主模型温度由 `data_config.temperature` 设置。 |

> DSpark提供Ascend 950系列和A3平台适配，要求 `parallel_config.cp_size=1`。A3融合注意力路径要求配套的SparseFlashMLA及Metadata算子支持SWA稀疏ori_kv场景，包括非空的 `ori_sparse_indices` 和 `ori_topk_length` 输入；接口约束见[算子说明](https://gitcode.com/cann/ops-transformer/blob/0181047ae574477fe974a6258d32b68a711f108c/attention/sparse_flash_mla/docs/aclnnSparseFlashMla.md)。仅支持空稀疏索引的算子版本不适用于该路径。置信度截断只调整有效候选前缀，主模型校验宽度仍为 `num_speculative_tokens + 1`。

> 原生MTP兼容 `model_config.next_n` 配置，DSpark示例使用 `speculative_config`。同时设置 `model_config.next_n` 和 `speculative_config.num_speculative_tokens` 时，两个参数的数值须保持一致。

**Online PD分离原理：**

DSpark复用现有PD调度与KV传输流程，将Prefill产生的草稿状态交给Decode继续执行：

1. Prefill端执行主模型预填充，生成首Token和辅助hidden states；草稿模型据此建立上下文KV，并生成首组候选Token。
2. 主模型和草稿模型的KV通过现有缓存传输通道交接，同时传输首Token、已计算长度、候选Token、有效候选长度和草稿采样概率。随机采样的拒绝校验需要使用生成候选时的实际概率，因此不能只传候选Token。
3. Decode端恢复请求状态后，直接由主模型校验首组候选，再由草稿模型生成下一组候选，继续投机推理，无需重新执行Prompt预填充。接收KV时先保持与Prefill一致的滑窗范围，后续由常规Decode调度扩展。

两端需使用配套的主模型与草稿权重，候选数、词表、缓存布局和采样配置保持一致；当前要求Attention TP相同且 `cp_size=1`。原有MTP元数据格式保持不变，DSpark额外传输FP32草稿概率，开销约为每请求 `4 × 候选数 × 词表大小` 字节。指定请求seed时，Decode使用独立、可复现的随机流，不保证与离线推理逐Token一致。

### 拉起多卡推理
以下命令在仓库根目录执行。统一入口脚本位于 `executor/scripts/infer.sh`，通过以下参数控制启动：

| 参数 | 含义 | 取值示例 |
| --- | --- | --- |
| `--model` | 模型目录名，对应 `models/` 下的子目录 | `deepseek_v4` |
| `--mode` | 推理模式 | `offline` / `online` |
| `--yaml` | 离线模式：yaml 文件名，路径相对 `models/deepseek_v4/config/` | `ci_a3/deepseek_v4_flash_rank_128_128ep_w8a8.yaml` |
| `--pd-role` | 在线 PD 模式部署角色 | `prefill` / `decode` |
| `--p-yaml-name` | 可选，在线模式 prefill yaml 文件名 | `ci_a3/deepseek_v4_pd/prefill.yaml` |
| `--d-yaml-name` | 可选，在线模式 decode yaml 文件名 | `ci_a3/deepseek_v4_pd/decode.yaml` |

> 在线模式 IP 等更多配置可参考 [executor 设计文档 §5.1 启动方式](../../docs/design/executor_design.md#51-启动方式)。

**使用方式一：命令行传参**
```shell
# offline 模式，A3 Flash
bash executor/scripts/infer.sh --model deepseek_v4 --yaml ci_a3/deepseek_v4_flash_rank_128_128ep_w8a8.yaml

# offline 模式，CANNLab A3
bash executor/scripts/infer.sh --model deepseek_v4 --yaml ci_a3/deepseek_v4_flash_rank_16_16ep_w8a8_platform.yaml

# offline 模式，Ascend 950
bash executor/scripts/infer.sh --model deepseek_v4 --yaml ci_950/deepseek_v4_flash_rank_16_16ep.yaml

# offline 模式，Ascend 950系列，DeepSeek-V4 Flash DSpark
bash executor/scripts/infer.sh --model deepseek_v4 --yaml ci_950/deepseek_v4_flash_rank_4_4ep_dspark.yaml

# offline 模式，Ascend 950系列，4卡低时延 TP
bash executor/scripts/infer.sh --model deepseek_v4 --yaml ci_950/deepseek_v4_flash_rank_4_1bs_low_latency_tp.yaml

# offline 模式，Ascend 950系列，4卡低时延 TP + DSpark
bash executor/scripts/infer.sh --model deepseek_v4 --yaml ci_950/deepseek_v4_flash_rank_4_1bs_low_latency_tp_dspark.yaml

# online PD 模式，A3配置示例
bash executor/scripts/infer.sh --model deepseek_v4 --mode online --pd-role prefill --p-yaml-name ci_a3/deepseek_v4_pd/prefill.yaml --d-yaml-name ci_a3/deepseek_v4_pd/decode.yaml
bash executor/scripts/infer.sh --model deepseek_v4 --mode online --pd-role decode --p-yaml-name ci_a3/deepseek_v4_pd/prefill.yaml --d-yaml-name ci_a3/deepseek_v4_pd/decode.yaml
```

如需查看参数说明，可执行 `bash executor/scripts/infer.sh --help`。

**使用方式二：直接修改脚本默认值后执行**
编辑 `executor/scripts/infer.sh`，按需修改 `MODEL` / `MODE` / `YAML_FILE` / `PD_ROLE` / `P_YAML_NAME` / `D_YAML_NAME` 等参数的默认值，例如：
```shell
MODEL=deepseek_v4
MODE=offline
YAML_FILE=ci_a3/deepseek_v4_flash_rank_128_128ep_w8a8.yaml
```
保存后直接执行：
```shell
bash executor/scripts/infer.sh
```

> 如果是多机环境，需要在每个节点上同步执行拉起命令。

> **Note：** 不同平台最小部署单元要求如下

| 平台  | 模型型号             |  推荐量化策略  | 最小部署单元（chips）|
|-------|---------------------|--------------|--------------|
| Ascend 950  | DeepSeek-V4 Flash    | Hybrid MXFP8-MXFP4 |4          |
| Ascend 950  | DeepSeek-V4 Flash    | Hybrid HiF8-MXFP8-MXFP4 |4          |
| Ascend 950  | DeepSeek-V4 Pro      | Hybrid MXFP8-MXFP4 |16         |
| Atlas A3  | DeepSeek-V4 Flash    | INT8 W8A8 |4          |
| Atlas A3  | DeepSeek-V4 Pro      | Hybrid INT8-INT4 |32         |
