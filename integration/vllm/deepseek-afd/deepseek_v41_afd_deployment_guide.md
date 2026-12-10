# DeepSeek-V4.1 Flash AFD 部署与启动指南

本文介绍 DeepSeek-V4.1 Flash Attention-FFN 分离（AFD）服务在昇腾 950 DT 平台上的部署配置和启动命令，涵盖同步和异步两种模式。同步模式使用 `P2pHcclAFDConnector`，异步模式使用 `WindowAFDConnector`。对应源码见 [vllm-project/afd-plugin#668](https://github.com/vllm-project/afd-plugin/pull/668)。

设计和实现细节见 [cann-recipes-docs《DeepSeek-V4.1 Attention-FFN 分离方案》](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4_1/zh/deepseek_v4.1_afd_guide.md)。

## 目录

- [1. 配置概览](#1-配置概览)
- [2. 版本、镜像和代码](#2-版本镜像和代码)
- [3. 同步 AFD 部署](#3-同步-afd-部署)
- [4. PD + AFD 同步部署](#4-pd--afd-同步部署)
- [5. 异步 AFD 部署](#5-异步-afd-部署)
- [6. PD + AFD 异步部署](#6-pd--afd-异步部署)
- [7. 启动参数说明](#7-启动参数说明)
- [8. 请求验证](#8-请求验证)
- [9. 相关链接](#9-相关链接)

## 1. 配置概览

以下部署示例使用昇腾 950 DT 平台，每个计算节点配置 8 卡。

| 方案 | 拓扑  | 执行配置 |
| --- | ---  | --- |
| 同步 AFD | 单节点，4A4F；Attention 使用 NPU 0–3，FFN 使用 NPU 4–7 | U2、`FULL_DECODE_ONLY`、DSpark |
| PD + AFD 同步 | 双节点，4P4A4F，使用完整权重 | Prefill 使用 eager，Decode 使用 U2、`FULL_DECODE_ONLY`，P/A 均启用 DSpark |
| 异步 AFD | 三节点，4A18F；Attention 使用 4 卡，FFN 使用 2+8+8 卡 | U2、`FULL_DECODE_ONLY`、DSpark |
| PD + AFD 异步 | 单节点，2P2A4F，使用 72 专家裁剪权重 | U2、`FULL_DECODE_ONLY`、DSpark |

## 2. 版本、镜像和代码

| 组件 | 同步基线 | 异步基线 |
| --- | --- | --- |
| vLLM | `0.30.0` | `0.30.0` |
| vLLM-Ascend | `rfc/vllm_cann`，`7e37e29a780` | `rfc/vllm_cann`，`7e37e29a780` |
| afd-plugin 代码来源 | [PR #668](https://github.com/vllm-project/afd-plugin/pull/668) | [PR #668](https://github.com/vllm-project/afd-plugin/pull/668) |

### 2.1 镜像

[DeepSeek-V4.1 AFD 参考镜像下载链接](https://cann-ai.obs.cn-north-4.myhuaweicloud.com:443/afd/vllm-ascend-afd-dsv41_afd_950_cann9.3.0_arrch_image_20261125.tar.gz)

若下载后保存的文件名与下例不同，请将 `docker load` 后的路径替换为实际镜像包文件名。

```bash
docker load -i vllm-ascend-afd-dsv41_afd_950_cann9.3.0_arrch_image_20261125.tar.gz
```

### 2.2 启动容器

宿主机路径和设备节点应按实际环境调整。

```bash
docker run --runtime=runc -u root -it -d \
  --name vllm-ascend-afd-dsv41-1125 --net=host --privileged=true --shm-size=512g \
  --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/ascend_manager \
  --device=/dev/hisi_hdc --device=/dev/ummu --device=/dev/uburma \
  --device=/dev/davinci0 --device=/dev/davinci1 \
  --device=/dev/davinci2 --device=/dev/davinci3 \
  --device=/dev/davinci4 --device=/dev/davinci5 \
  --device=/dev/davinci6 --device=/dev/davinci7 \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
  -v /root/host:/root/host \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
  -v /usr/local/sbin:/usr/local/sbin \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /var/log/npu:/usr/slog \
  -v /mnt:/mnt \
  -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json \
  -v /usr/lib64:/usr/lib64 \
  -v /usr/bin:/usr/bin \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /home:/home \
  -v /etc/hixlep:/etc/hixlep \
  vllm-ascend-afd-dsv41:1125 bash

docker exec -it vllm-ascend-afd-dsv41-1125 bash
```

### 2.3 编译安装环境

容器中已安装 CANN 软件包以及 vLLM、vLLM-Ascend 等依赖。以下命令从 afd-plugin PR #668 拉取分支当前的提交并安装插件。

```bash
git clone https://github.com/vllm-project/afd-plugin
cd afd-plugin
git fetch origin pull/668/head:pr-668
git checkout pr-668
AFD_BUILD_ASCEND_OPS=0 SOC_VERSION=ascend950dt \
  python -m pip install -v --no-build-isolation --no-deps -e .
```

## 3. 同步 AFD 部署

本节部署单节点 4A4F。两侧均为 TP1 / DP4 / EP4。Attention 使用 NPU 0–3，FFN 使用 NPU 4–7。执行模式为 HCCL P2P、`FULL_DECODE_ONLY`、U2 多流和 DSpark（5 tokens）。

### 3.1 公共环境变量

在同一容器的两个新终端分别执行。将 `MODEL_PATH` 和 `TRANSFORMER_VENDOR` 改为实际路径，vendor 目录须包含 `op_api/lib/libcust_opapi.so`。为 Engram 预留约 190 GiB 可用主机内存及足够的容器共享内存。

```bash
source /usr/local/Ascend/cann/set_env.sh

export MODEL_PATH=/home/models/DeepSeek-V4.1-Flash
export TRANSFORMER_VENDOR=/usr/local/Ascend/cann-9.3.0/opp/vendors/custom_transformer
export AFD_HOST=127.0.0.1
export AFD_PORT=29600

export ASCEND_CUSTOM_OPP_PATH="$TRANSFORMER_VENDOR${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$TRANSFORMER_VENDOR/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VLLM_PLUGINS=ascend,ascend_model,ascend_model_loader,ascend_kv_connector,ascend_service_profiling,afd
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=180
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-1600}"
export HCCL_CONNECT_TIMEOUT=1200
export HCCL_EXEC_TIMEOUT=2040
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_PROC_BIND=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-10}"
export PYTHONUNBUFFERED=1

export AFD_DSV41_FULL_QUALIFICATION=1

SPECULATIVE_CONFIG='{"method":"dspark","model":"'"$MODEL_PATH"'","num_speculative_tokens":5,"enforce_eager":true,"enable_adaptive_verification":false}'
```

### 3.2 启动 FFN

在 FFN 终端执行。

```bash
export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7
export VLLM_PORT=29800

python3 -B -m afd_plugin.entrypoints.npu_ffn --model "$MODEL_PATH" \
  --tensor-parallel-size 1 --data-parallel-size 4 --data-parallel-size-local 4 \
  --pipeline-parallel-size 1 --prefill-context-parallel-size 1 \
  --decode-context-parallel-size 1 --distributed-executor-backend mp \
  --enable-expert-parallel --all2all-backend flashinfer_all2allv \
  --language-model-only --dtype bfloat16 --quantization deepseek_v4_fp8 \
  --load-format safetensors --tokenizer-mode deepseek_v41 --trust-remote-code \
  --block-size 128 --max-model-len 1024 --max-num-seqs 2 \
  --max-num-batched-tokens 128 --gpu-memory-utilization 0.90 \
  --engram-config.cpu_offload true --engram-config.embedding_across_dp false \
  --engram-config.dp_shared_memory true --no-async-scheduling \
  --no-enable-prefix-caching --enable-chunked-prefill --generation-config vllm \
  --shutdown-timeout 180 --master-port 29511 --data-parallel-rpc-port 29560 \
  --enable-dbo --ubatch-size 2 \
  --dbo-decode-token-threshold 2 --dbo-prefill-token-threshold 2 \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[6,12],"pass_config":{"enable_sp":false}}' \
  --speculative-config "$SPECULATIVE_CONFIG" --per-request-spec-decode-metrics detailed \
  --additional-config '{
    "afd": {
      "role": "ffn",
      "connector": "P2pHcclAFDConnector",
      "host": "'"$AFD_HOST"'",
      "port": '"$AFD_PORT"',
      "num_attention_ranks": 4,
      "num_ffn_ranks": 4,
      "compute_gate_on_attention": false,
      "afd_process_group_timeout_s": 1200,
      "connector_extra_config": {"max_tokens": 1024, "graph_exchange_order": "cross_layer_v1"}
    },
    "enable_cpu_binding": false,
    "multistream_engram_overlap": true,
    "multistream_overlap_shared_expert": false,
    "multistream_dsv4_dsa_overlap": false,
    "combine_quant_mode": 4,
    "enable_flashcomm1": false,
    "enable_dsa_cp": false
  }'
```

### 3.3 启动 Attention

启动 FFN 后，在 Attention 终端执行。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export VLLM_PORT=29700

vllm serve "$MODEL_PATH" \
  --host 127.0.0.1 --port 18031 --served-model-name dsv41-afd \
  --tensor-parallel-size 1 --data-parallel-size 4 --data-parallel-size-local 4 \
  --pipeline-parallel-size 1 --prefill-context-parallel-size 1 \
  --decode-context-parallel-size 1 --distributed-executor-backend mp \
  --enable-expert-parallel --all2all-backend flashinfer_all2allv \
  --language-model-only --dtype bfloat16 --quantization deepseek_v4_fp8 \
  --load-format safetensors --tokenizer-mode deepseek_v41 --trust-remote-code \
  --block-size 128 --max-model-len 1024 --max-num-seqs 2 \
  --max-num-batched-tokens 128 --gpu-memory-utilization 0.90 \
  --engram-config.cpu_offload true --engram-config.embedding_across_dp false \
  --engram-config.dp_shared_memory true --no-async-scheduling \
  --no-enable-prefix-caching --enable-chunked-prefill --generation-config vllm \
  --shutdown-timeout 180 --master-port 29501 --data-parallel-rpc-port 29550 \
  --enable-dbo --ubatch-size 2 \
  --dbo-decode-token-threshold 2 --dbo-prefill-token-threshold 2 \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[6,12],"pass_config":{"enable_sp":false}}' \
  --speculative-config "$SPECULATIVE_CONFIG" --per-request-spec-decode-metrics detailed \
  --additional-config '{
    "afd": {
      "role": "attention",
      "connector": "P2pHcclAFDConnector",
      "host": "'"$AFD_HOST"'",
      "port": '"$AFD_PORT"',
      "num_attention_ranks": 4,
      "num_ffn_ranks": 4,
      "compute_gate_on_attention": false,
      "afd_process_group_timeout_s": 1200,
      "connector_extra_config": {"max_tokens": 1024, "graph_exchange_order": "cross_layer_v1"}
    },
    "enable_cpu_binding": false,
    "multistream_engram_overlap": true,
    "multistream_overlap_shared_expert": false,
    "multistream_dsv4_dsa_overlap": false,
    "combine_quant_mode": 4,
    "enable_flashcomm1": false,
    "enable_dsa_cp": false
  }'
```

## 4. PD + AFD 同步部署

双节点使用 4P4A4F 和完整权重。Prefill 节点使用 NPU 0–3，以 eager 模式运行原生 vLLM-Ascend 模型计算。Decode 节点的 NPU 0–3 运行 Decode Attention，NPU 4–7 运行 FFN，使用 HCCL P2P、U2 和 `FULL_DECODE_ONLY`。Prefill 和 Decode Attention 均启用 DSpark，通过 `MooncakeHybridConnector` 交接主模型和草稿模型的 KV Cache。

### 4.1 公共环境变量

在 Prefill、Decode Attention 和 FFN 的启动终端分别执行第 3.1 节的命令，再执行以下配置。将 `PREFILL_HOST` 和 `DECODE_HOST` 改为实际节点地址，并确保两节点的 Mooncake 握手端口和传输端点互通。两节点使用相同的权重，包含 DSpark 草稿权重。安装的 afd-plugin 版本须包含 `DSV41NativeEPDSparkPDProducerWorker`。

```bash
export PREFILL_HOST=192.0.2.10
export DECODE_HOST=192.0.2.20

PD_ENGINE_ARGS=(
  --tensor-parallel-size 1 --data-parallel-size 4 --data-parallel-size-local 4
  --pipeline-parallel-size 1 --prefill-context-parallel-size 1
  --decode-context-parallel-size 1 --distributed-executor-backend mp
  --enable-expert-parallel --all2all-backend flashinfer_all2allv
  --language-model-only --dtype bfloat16 --quantization deepseek_v4_fp8
  --load-format safetensors --tokenizer-mode deepseek_v41 --trust-remote-code
  --block-size 128 --max-model-len 1024 --max-num-seqs 2
  --max-num-batched-tokens 128
  --engram-config.cpu_offload true --engram-config.embedding_across_dp false
  --engram-config.dp_shared_memory true --no-async-scheduling
  --no-enable-prefix-caching --enable-chunked-prefill --generation-config vllm
  --shutdown-timeout 180
  --speculative-config "$SPECULATIVE_CONFIG" --per-request-spec-decode-metrics detailed
)

PD_ASCEND_CONFIG='{
  "enable_cpu_binding": false,
  "multistream_engram_overlap": false,
  "multistream_overlap_shared_expert": false,
  "multistream_dsv4_dsa_overlap": false,
  "combine_quant_mode": 4,
  "enable_flashcomm1": false,
  "enable_dsa_cp": false
}'
```

### 4.2 Prefill（4P）

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export VLLM_HOST_IP="$PREFILL_HOST"
export VLLM_PORT=29700

AFD_DSV41_FULL_QUALIFICATION=0 vllm serve "$MODEL_PATH" \
  --host "$PREFILL_HOST" --port 18031 --served-model-name dsv41-afd \
  --worker-cls afd_plugin.v1.worker.npu.dsv41_native_worker.DSV41NativeEPDSparkPDProducerWorker \
  "${PD_ENGINE_ARGS[@]}" \
  --gpu-memory-utilization 0.95 \
  --master-port 29501 --data-parallel-rpc-port 29550 \
  --no-enable-dbo --ubatch-size 0 --enforce-eager \
  --compilation-config '{"mode":0,"cudagraph_mode":"NONE","pass_config":{"enable_sp":false}}' \
  --additional-config "$PD_ASCEND_CONFIG" \
  --kv-transfer-config '{
    "kv_connector": "MooncakeHybridConnector",
    "kv_connector_module_path": "afd_plugin.compat.npu.kv_layout_connector",
    "kv_role": "kv_producer",
    "engine_id": "dsv41-producer",
    "kv_buffer_device": "npu",
    "kv_ip": "'"$PREFILL_HOST"'",
    "kv_port": 14579,
    "kv_connector_extra_config": {
      "prefill": {"tp_size": 1, "dp_size": 4, "pp_size": 1},
      "decode": {"tp_size": 1, "dp_size": 4, "pp_size": 1}
    }
  }'
```

### 4.3 Decode Attention（4A）和 FFN（4F）

在 Decode 节点的两个启动终端分别执行以下配置。

```bash
DECODE_GRAPH_ARGS=(
  --enable-dbo --ubatch-size 2
  --dbo-decode-token-threshold 2 --dbo-prefill-token-threshold 2
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[6,12],"pass_config":{"enable_sp":false}}'
)

DECODE_KV_CONFIG='{
  "kv_connector": "MooncakeHybridConnector",
  "kv_connector_module_path": "afd_plugin.compat.npu.kv_layout_connector",
  "kv_role": "kv_consumer",
  "engine_id": "dsv41-consumer",
  "kv_buffer_device": "npu",
  "kv_ip": "'"$DECODE_HOST"'",
  "kv_port": 15579,
  "kv_connector_extra_config": {
    "prefill": {"tp_size": 1, "dp_size": 4, "pp_size": 1},
    "decode": {"tp_size": 1, "dp_size": 4, "pp_size": 1}
  }
}'

DECODE_AFD_CONFIG='{
  "afd": {
    "role": "@ROLE@",
    "connector": "P2pHcclAFDConnector",
    "host": "127.0.0.1",
    "port": 30600,
    "num_attention_ranks": 4,
    "num_ffn_ranks": 4,
    "compute_gate_on_attention": false,
    "afd_process_group_timeout_s": 1200,
    "connector_extra_config": {"max_tokens": 1024, "graph_exchange_order": "cross_layer_v1"}
  },
  "enable_cpu_binding": false,
  "multistream_engram_overlap": true,
  "multistream_overlap_shared_expert": false,
  "multistream_dsv4_dsa_overlap": false,
  "combine_quant_mode": 4,
  "enable_flashcomm1": false,
  "enable_dsa_cp": false
}'
```

先启动 FFN。

```bash
export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7
export VLLM_PORT=30800

python3 -B -m afd_plugin.entrypoints.npu_ffn --model "$MODEL_PATH" \
  "${PD_ENGINE_ARGS[@]}" \
  "${DECODE_GRAPH_ARGS[@]}" \
  --gpu-memory-utilization 0.90 \
  --master-port 30511 --data-parallel-rpc-port 30560 \
  --additional-config "${DECODE_AFD_CONFIG/@ROLE@/ffn}" \
  --kv-transfer-config "$DECODE_KV_CONFIG"
```

紧接着启动 Decode Attention。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export VLLM_HOST_IP="$DECODE_HOST"
export VLLM_PORT=30700

vllm serve "$MODEL_PATH" \
  --host "$DECODE_HOST" --port 19031 --served-model-name dsv41-afd \
  "${PD_ENGINE_ARGS[@]}" \
  "${DECODE_GRAPH_ARGS[@]}" \
  --gpu-memory-utilization 0.90 \
  --master-port 30501 --data-parallel-rpc-port 30550 \
  --additional-config "${DECODE_AFD_CONFIG/@ROLE@/attention}" \
  --kv-transfer-config "$DECODE_KV_CONFIG"
```

### 4.4 Proxy

Prefill 和 Decode Attention 的 `/health` 均就绪后，在 Prefill 节点的 afd-plugin 根目录启动 Proxy。使用公共环境变量中的节点地址。

```bash
python3 -B tools/proxy_server.py --host 127.0.0.1 --port 18030 \
  --prefiller-hosts "$PREFILL_HOST" --prefiller-ports 18031 \
  --decoder-hosts "$DECODE_HOST" --decoder-ports 19031
```

## 5. 异步 AFD 部署

下面采用三节点 **4A18F** 配置。Node 0 承载 4 个 Attention rank 和 2 个 FFN rank，Node 1、Node 2 各承载 8 个 FFN rank。Attention 与 FFN 使用 `WindowAFDConnector`，配合 U2、`FULL_DECODE_ONLY` 和 DSpark。

Window FFN 把每个「层 × 本地专家」组合打包为一个 grouped matmul（GMM）group，每个 FFN rank 最多支持 1024 个 group。DeepSeek-V4.1 Flash 有 40 层，因此一个 routed FFN rank 每层最多承载 `⌊1024 / 40⌋ = 25` 个路由专家。每层的 384 个路由专家至少需要 `⌈384 / 25⌉ = 16` 个 routed rank，另需 1 个 shared rank 承载共享专家。加上 Attention 使用的 4 张卡，至少需要 21 张卡，因此需要 3 个计算节点。本示例使用 17 个 routed rank 和 1 个 shared rank，每个 routed rank 每层承载 22 或 23 个路由专家。

| 节点 | IP | 角色与 NPU | 本地 DP / 全局 DP | DP 起始 rank | HTTP 端口 |
| --- | --- | --- | --- | --- | --- |
| Node 0 | `<NODE0_IP>` | Attention：`0,1,2,3` | 4 / 4 | 0 | `18032` |
| Node 0 | `<NODE0_IP>` | FFN：`6,7` | 2 / 18 | 0 | `18033` |
| Node 1 | `<NODE1_IP>` | FFN：`0,1,2,3,4,5,6,7` | 8 / 18 | 2 | `18033` |
| Node 2 | `<NODE2_IP>` | FFN：`0,1,2,3,4,5,6,7` | 8 / 18 | 10 | `18033` |

本配置中 Node 0 的 NPU 4、5 未分配。三个 FFN 进程组成同一个 DP18 服务，DP rank 分别覆盖 0–1、2–9、10–17；TP 均为 1。AFD 控制面地址为 `<NODE0_IP>:29601`，FFN 的 DP 控制地址为 `<NODE0_IP>:29561`。

### 5.1 公共环境变量

在三个节点的每个启动终端中，先加载下面的公共配置。将 `<NODE0_IP>`、`<NODE1_IP>`、`<NODE2_IP>` 替换为对应节点的实际 IP。三个节点使用相同的 IP 对应关系与权重路径；权重目录须在各节点可读且内容一致。网卡名 `enp34s0f1` 按各节点实际环境调整。

```bash
# 节点与路径变量配置
export NODE0_IP="<NODE0_IP>"
export NODE1_IP="<NODE1_IP>"
export NODE2_IP="<NODE2_IP>"
export MODEL_PATH="/home/models/DeepSeek-V4.1-Flash"
export AFD_HOST="$NODE0_IP"
export NIC_NAME=enp34s0f1
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"

# 昇腾 CANN 环境初始化
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/cann-9.3.0/opp/vendors/customize/bin/set_env.bash
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-9.3.0/opp/vendors/custom_transformer/op_api/lib/:/usr/local/Ascend/cann-9.3.0/opp/vendors/customize/op_api/lib/:/usr/local/Ascend/cann-9.3.0/opp/vendors/custom_transformer/vendors/customize/op_api/lib/:${LD_LIBRARY_PATH:-}

# vLLM 与 HCCL 环境变量
export VLLM_VERSION=0.30.0
export HCCL_CONNECT_TIMEOUT=1200
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_BUFFSIZE=1024
export VLLM_PLUGINS=ascend,ascend_model,ascend_model_loader,ascend_kv_connector,afd
```

各角色的 `VLLM_HOST_IP` 和 `HCCL_IF_IP` 使用所在节点的 IP；`afd.host` 与所有 FFN 进程的 `--data-parallel-address` 指向 Node 0。后续 JSON 中的 `'"$AFD_HOST"'` 用于展开 Bash 变量，同时保留 JSON 字符串的双引号。

### 5.2 Node 0：Attention（4A）

在 Node 0 的独立终端执行。Attention 使用 NPU 0–3、DP4/TP1，服务名为 `dsv41`，HTTP 端口为 `18032`。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export VLLM_HOST_IP="$NODE0_IP"
export HCCL_IF_IP="$NODE0_IP"
export HCCL_IF_BASE_PORT=51000

vllm serve "$MODEL_PATH" \
  --served-model-name dsv41 \
  --host 0.0.0.0 --port 18032 --api-server-count 1 \
  --data-parallel-size 4 \
  --data-parallel-address "$NODE0_IP" \
  --data-parallel-rpc-port 29551 \
  --tensor-parallel-size 1 \
  --enable-expert-parallel --enable-ep-weight-filter --seed 1024 \
  --max-model-len 2048 --max-num-batched-tokens 512 --max-num-seqs 16 \
  --block-size 128 --no-enable-prefix-caching --language-model-only \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --safetensors-load-strategy lazy --trust-remote-code \
  --hf-overrides '{"engram_layer_ids":[]}' \
  --tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41 \
  --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
  --gpu-memory-utilization 0.95 \
  --quantization deepseek_v4_fp8 \
  --async-scheduling \
  --enable-dbo \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":false,"enable_adaptive_verification":false}' \
  --per-request-spec-decode-metrics summary \
  --additional-config '{
    "enable_cpu_binding": true,
    "multistream_overlap_shared_expert": true,
    "multistream_dsv4_dsa_overlap": true,
    "enable_fused_mc2": 0,
    "enable_force_eplb": false,
    "afd": {
      "role": "attention",
      "connector": "WindowAFDConnector",
      "host": "'"$AFD_HOST"'",
      "port": 29601,
      "num_attention_ranks": 4,
      "num_ffn_ranks": 18,
      "compute_gate_on_attention": true,
      "async": true,
      "afd_process_group_timeout_s": 600,
      "connector_extra_config": {
        "micro_batch_num": 2
      }
    }
  }'
```

### 5.3 Node 0：FFN（2F）

在 Node 0 的另一个终端执行。该进程使用 NPU 6、7，承载 FFN 全局 DP rank 0–1；FFN 的 DP RPC 端口 `29561` 与 Attention 的 `29551` 分开。

```bash
export ASCEND_RT_VISIBLE_DEVICES=6,7
export VLLM_HOST_IP="$NODE0_IP"
export HCCL_IF_IP="$NODE0_IP"
export HCCL_IF_BASE_PORT=52000

exec vllm serve "$MODEL_PATH" \
  --served-model-name dsv41-afd-ffn \
  --host 0.0.0.0 --port 18033 --api-server-count 1 \
  --data-parallel-size 18 \
  --data-parallel-size-local 2 \
  --data-parallel-start-rank 0 \
  --data-parallel-address "$NODE0_IP" \
  --data-parallel-rpc-port 29561 \
  --tensor-parallel-size 1 \
  --enable-expert-parallel --enable-ep-weight-filter --seed 1024 \
  --max-model-len 2048 --max-num-batched-tokens 512 --max-num-seqs 16 \
  --block-size 128 --no-enable-prefix-caching --language-model-only \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --safetensors-load-strategy lazy --trust-remote-code \
  --hf-overrides '{"engram_layer_ids":[]}' \
  --tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41 \
  --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
  --gpu-memory-utilization 0.90 \
  --quantization deepseek_v4_fp8 \
  --async-scheduling \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{
    "enable_cpu_binding": true,
    "multistream_overlap_shared_expert": true,
    "multistream_dsv4_dsa_overlap": true,
    "enable_fused_mc2": 0,
    "enable_force_eplb": false,
    "afd": {
      "role": "ffn",
      "connector": "WindowAFDConnector",
      "host": "'"$AFD_HOST"'",
      "port": 29601,
      "num_attention_ranks": 4,
      "num_ffn_ranks": 18,
      "compute_gate_on_attention": true,
      "async": true,
      "afd_process_group_timeout_s": 600,
      "connector_extra_config": {
        "micro_batch_num": 2
      }
    }
  }'
```

### 5.4 Node 1：FFN（8F）

在 Node 1 执行，使用本机全部 8 张卡，承载 FFN 全局 DP rank 2–9。`--data-parallel-address` 仍指向 Node 0。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_HOST_IP="$NODE1_IP"
export HCCL_IF_IP="$NODE1_IP"
export HCCL_IF_BASE_PORT=52000

exec vllm serve "$MODEL_PATH" \
  --served-model-name dsv41-afd-ffn \
  --host 0.0.0.0 --port 18033 --api-server-count 1 \
  --data-parallel-size 18 \
  --data-parallel-size-local 8 \
  --data-parallel-start-rank 2 \
  --data-parallel-address "$NODE0_IP" \
  --data-parallel-rpc-port 29561 \
  --tensor-parallel-size 1 \
  --enable-expert-parallel --enable-ep-weight-filter --seed 1024 \
  --max-model-len 2048 --max-num-batched-tokens 512 --max-num-seqs 16 \
  --block-size 128 --no-enable-prefix-caching --language-model-only \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --safetensors-load-strategy lazy --trust-remote-code \
  --hf-overrides '{"engram_layer_ids":[]}' \
  --tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41 \
  --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
  --gpu-memory-utilization 0.90 \
  --quantization deepseek_v4_fp8 \
  --async-scheduling \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{
    "enable_cpu_binding": true,
    "multistream_overlap_shared_expert": true,
    "multistream_dsv4_dsa_overlap": true,
    "enable_fused_mc2": 0,
    "enable_force_eplb": false,
    "afd": {
      "role": "ffn",
      "connector": "WindowAFDConnector",
      "host": "'"$AFD_HOST"'",
      "port": 29601,
      "num_attention_ranks": 4,
      "num_ffn_ranks": 18,
      "compute_gate_on_attention": true,
      "async": true,
      "afd_process_group_timeout_s": 600,
      "connector_extra_config": {
        "micro_batch_num": 2
      }
    }
  }'
```

### 5.5 Node 2：FFN（8F）

在 Node 2 执行，使用本机全部 8 张卡，承载 FFN 全局 DP rank 10–17。与 Node 1 相比，本机 IP 和 `--data-parallel-start-rank` 分别改为 `$NODE2_IP` 和 `10`。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_HOST_IP="$NODE2_IP"
export HCCL_IF_IP="$NODE2_IP"
export HCCL_IF_BASE_PORT=52000

exec vllm serve "$MODEL_PATH" \
  --served-model-name dsv41-afd-ffn \
  --host 0.0.0.0 --port 18033 --api-server-count 1 \
  --data-parallel-size 18 \
  --data-parallel-size-local 8 \
  --data-parallel-start-rank 10 \
  --data-parallel-address "$NODE0_IP" \
  --data-parallel-rpc-port 29561 \
  --tensor-parallel-size 1 \
  --enable-expert-parallel --enable-ep-weight-filter --seed 1024 \
  --max-model-len 2048 --max-num-batched-tokens 512 --max-num-seqs 16 \
  --block-size 128 --no-enable-prefix-caching --language-model-only \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --safetensors-load-strategy lazy --trust-remote-code \
  --hf-overrides '{"engram_layer_ids":[]}' \
  --tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41 \
  --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
  --gpu-memory-utilization 0.90 \
  --quantization deepseek_v4_fp8 \
  --async-scheduling \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{
    "enable_cpu_binding": true,
    "multistream_overlap_shared_expert": true,
    "multistream_dsv4_dsa_overlap": true,
    "enable_fused_mc2": 0,
    "enable_force_eplb": false,
    "afd": {
      "role": "ffn",
      "connector": "WindowAFDConnector",
      "host": "'"$AFD_HOST"'",
      "port": 29601,
      "num_attention_ranks": 4,
      "num_ffn_ranks": 18,
      "compute_gate_on_attention": true,
      "async": true,
      "afd_process_group_timeout_s": 600,
      "connector_extra_config": {
        "micro_batch_num": 2
      }
    }
  }'
```

### 5.6 启动顺序

在各节点的独立终端中加载 4.1 的公共环境，并按以下顺序启动：

1. 启动 4.3 的 Node 0 FFN，再启动 4.4、4.5 的 Node 1、Node 2 FFN，使 FFN 的 DP rank 0–17 加入同一个 DP18 服务。
2. 及时启动 4.2 的 Node 0 Attention。FFN 可能等待其他 rank 或 Attention 加入，不能等所有 FFN 完成初始化后才启动 Attention；四组命令应保持同时运行。

四组命令中的 `num_attention_ranks=4`、`num_ffn_ranks=18`、`afd.host/port`、`afd_process_group_timeout_s=600`、`micro_batch_num=2`、`max-num-batched-tokens=512` 和 Graph 模式须一致。各角色均关闭 Engram；仅 Attention 开启 DBO 和 DSpark，FFN 不配置 `--enable-dbo` 或 `--speculative-config`。DSpark 固定为 5 tokens，关闭 adaptive verification。Window `quant_mode` 按所给配置省略，使用当前插件默认值；各节点须使用同一插件版本。

## 6. PD + AFD 异步部署

部署 DeepSeek-V4.1 Flash 完整权重时，Window FFN 至少需要 17 张卡，计算方法见第 5 节。若按 PD 基线的 4P4D 配置为 Prefill 和 Decode Attention 各分配 4 张卡，PD + AFD 合计至少需要 25 张卡，超过三个计算节点可提供的 24 张卡。因此，本示例使用裁剪权重，在一个 8 卡节点上以 2P2A4F 配置验证 PD + AFD 链路。

Prefill 使用 NPU 0–1，Decode Attention 使用 NPU 2–3，FFN 使用 NPU 4–7。Prefill 和 Decode Attention 均启用 DSpark，通过 MooncakeHybridConnector 交接 KV Cache。Decode Attention 和 FFN 通过 Window AFD 通信，使用 U2 和 `FULL_DECODE_ONLY`。

本次 PD 验证保留全部 40 层以覆盖 Encoder、Decoder 两段 CSA2 及跨层 KV 复用，只将每层路由专家裁剪为 72 个。4 个 FFN rank 中，1 个承载共享专家，其余 3 个各承载 24 个路由专家，对应每个 routed rank 960 个 GMM groups。裁剪路由专家后，生成结果与完整权重的输出存在差异属于预期现象。启动前准备裁剪后的权重目录，Prefill、Decode Attention 和 FFN 共用该目录。

### 6.1 公共环境变量

将以下内容保存为 `env_pd.sh`，在该文件所在目录执行第 6.2 至 6.4 节的命令。按实际环境修改 `NODE_IP`、`NIC_NAME` 和 `MODEL_PATH`。`NODE_IP` 使用宿主机网卡地址，Window AFD 的控制地址使用 `127.0.0.1`。容器按第 2.2 节挂载 `/etc/hixlep`。

```bash
source /usr/local/Ascend/cann/set_env.sh

export NODE_IP="本机的 IP 地址"
export NIC_NAME="本机的网卡名"
export MODEL_PATH=/home/models/DeepSeek-V4.1-Flash-72E

export VLLM_HOST_IP="$NODE_IP"
export HCCL_IF_IP="$NODE_IP"
export HCCL_BUFFSIZE=1600
export VLLM_RPC_TIMEOUT=3600000
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export HCCL_CONNECT_TIMEOUT=1200
export HCCL_DETERMINISTIC=true
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

export LD_LIBRARY_PATH=/usr/local/Ascend/cann-9.3.0/opp/vendors/custom_transformer/op_api/lib/:/usr/local/Ascend/cann-9.3.0/opp/vendors/customize/op_api/lib/:${LD_LIBRARY_PATH:-}
export VLLM_USE_V2_MODEL_RUNNER=1
```

### 6.2 Decode Attention（2A）

```bash
source ./env_pd.sh

export ASCEND_RT_VISIBLE_DEVICES=2,3
export VLLM_PLUGINS=ascend,ascend_model,ascend_model_loader,ascend_kv_connector,afd

exec vllm serve "$MODEL_PATH" \
  --served-model-name dsv41 \
  --host 0.0.0.0 --port 1999 --api-server-count 1 \
  --data-parallel-size 2 --data-parallel-rpc-port 16966 --tensor-parallel-size 1 \
  --enable-expert-parallel --enable-ep-weight-filter --seed 1024 \
  --max-model-len 131072 --max-num-batched-tokens 512 --max-num-seqs 16 \
  --block-size 128 --no-enable-prefix-caching --language-model-only \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --safetensors-load-strategy lazy --trust-remote-code \
  --hf-overrides '{"engram_layer_ids":[]}' \
  --tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41 \
  --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
  --gpu-memory-utilization 0.95 --quantization deepseek_v4_fp8 --async-scheduling \
  --enable-dbo \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":false}' \
  --per-request-spec-decode-metrics summary \
  --kv-transfer-config '{
    "kv_connector": "MooncakeHybridConnector",
    "kv_role": "kv_consumer",
    "kv_port": 31860,
    "engine_id": "dsv41-p2a2f4-a2",
    "kv_connector_extra_config": {
      "prefill": {"dp_size": 2, "tp_size": 1},
      "decode": {"dp_size": 2, "tp_size": 1},
      "ascend_local_comm_res_path": "/etc/hixlep"
    }
  }' \
  --additional-config '{
    "multistream_engram_overlap": false,
    "enable_cpu_binding": true,
    "multistream_overlap_shared_expert": true,
    "multistream_dsv4_dsa_overlap": true,
    "enable_fused_mc2": 0,
    "enable_force_eplb": false,
    "afd": {
      "role": "attention",
      "connector": "WindowAFDConnector",
      "host": "127.0.0.1",
      "port": 29761,
      "num_attention_ranks": 2,
      "num_ffn_ranks": 4,
      "compute_gate_on_attention": true,
      "async": true,
      "connector_extra_config": {
        "micro_batch_num": 2
      }
    }
  }'
```

### 6.3 FFN（4F）

```bash
source ./env_pd.sh

export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7
export VLLM_PLUGINS=ascend,ascend_model,ascend_model_loader,ascend_kv_connector,afd

exec vllm serve "$MODEL_PATH" \
  --served-model-name dsv41-afd-ffn --host 0.0.0.0 --port 2000 --api-server-count 1 \
  --data-parallel-size 4 --data-parallel-rpc-port 16967 --tensor-parallel-size 1 \
  --enable-expert-parallel --enable-ep-weight-filter --seed 1024 \
  --max-model-len 131072 --max-num-batched-tokens 512 --max-num-seqs 16 \
  --block-size 128 --no-enable-prefix-caching --language-model-only \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --safetensors-load-strategy lazy --trust-remote-code \
  --hf-overrides '{"engram_layer_ids":[]}' \
  --tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41 \
  --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
  --gpu-memory-utilization 0.90 --quantization deepseek_v4_fp8 --async-scheduling \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{
    "multistream_engram_overlap": false,
    "enable_cpu_binding": true,
    "multistream_overlap_shared_expert": true,
    "multistream_dsv4_dsa_overlap": true,
    "enable_fused_mc2": 0,
    "enable_force_eplb": false,
    "afd": {
      "role": "ffn",
      "connector": "WindowAFDConnector",
      "host": "127.0.0.1",
      "port": 29761,
      "num_attention_ranks": 2,
      "num_ffn_ranks": 4,
      "compute_gate_on_attention": true,
      "async": true,
      "connector_extra_config": {
        "micro_batch_num": 2
      }
    }
  }'
```

### 6.4 Prefill（2P）

```bash
source ./env_pd.sh

export ASCEND_RT_VISIBLE_DEVICES=0,1
export VLLM_PLUGINS=ascend,ascend_model,ascend_model_loader,ascend_kv_connector

exec vllm serve "$MODEL_PATH" \
  --served-model-name dsv41 --host 0.0.0.0 --port 8367 --api-server-count 1 \
  --data-parallel-size 2 --data-parallel-rpc-port 16971 --tensor-parallel-size 1 \
  --enable-expert-parallel --enable-ep-weight-filter --seed 1024 \
  --max-model-len 131072 --enable-chunked-prefill --max-num-batched-tokens 2048 --max-num-seqs 16 \
  --block-size 128 --enable-prefix-caching \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --trust-remote-code \
  --hf-overrides '{"engram_layer_ids":[]}' \
  --tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41 \
  --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
  --gpu-memory-utilization 0.95 --quantization deepseek_v4_fp8 --async-scheduling \
  --enforce-eager \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true}' \
  --kv-transfer-config '{
    "kv_connector": "MooncakeHybridConnector",
    "kv_role": "kv_producer",
    "kv_port": 21860,
    "engine_id": "dsv41-p2a2f4-p",
    "kv_connector_extra_config": {
      "prefill": {"dp_size": 2, "tp_size": 1},
      "decode": {"dp_size": 2, "tp_size": 1},
      "ascend_local_comm_res_path": "/etc/hixlep"
    }
  }' \
  --additional-config '{
    "multistream_engram_overlap": false,
    "enable_cpu_binding": true,
    "multistream_overlap_shared_expert": true,
    "multistream_dsv4_dsa_overlap": true,
    "enable_fused_mc2": 0,
    "enable_force_eplb": false
  }'
```

### 6.5 Proxy

在安装 afd-plugin 时使用的源码根目录执行。

```bash
export P_NODE_IP=127.0.0.1
export D_NODE_IP=127.0.0.1

python tools/proxy_server.py \
  --host "${P_NODE_IP}" \
  --port 8000 \
  --workers 1 \
  --prefiller-hosts "${P_NODE_IP}" \
  --prefiller-ports 8367 \
  --decoder-hosts "${D_NODE_IP}" \
  --decoder-ports 1999
```

在不同终端先启动 FFN，再启动 Decode Attention，随后启动 Prefill。等待 Prefill 和 Decode Attention 就绪后启动 Proxy。客户端通过容器内的 `127.0.0.1:8000` 访问服务。

## 7. 启动参数说明

下表对应第 3 节和第 5 节的 AFD-only 命令。PD + AFD 同步和异步方案的参数分别见第 4 节和第 6 节。

| 参数 | 同步方案 | 异步方案 | 作用 |
| --- | --- | --- | --- |
| 启动入口 | A：`vllm serve`；F：`afd_plugin.entrypoints.npu_ffn` | A/F 均使用 `vllm serve` | 分别启动 Attention 和 FFN。 |
| `MODEL_PATH` | `/home/models/DeepSeek-V4.1-Flash` | 三节点使用相同模型权重路径 | 指定模型权重目录；各节点的权重内容须一致。 |
| 设备和并行 | 单节点 4A4F，TP1，A/F 各 DP4 | 三节点 4A18F，TP1，FFN 本地 DP 为 2/8/8，起始 rank 为 0/2/10 | 多节点 FFN 的 `--data-parallel-size` 填全局 rank 数，`--data-parallel-size-local` 和 `--data-parallel-start-rank` 分别指定当前节点的 rank 数和起始 rank。 |
| `--served-model-name` | Attention：`dsv41-afd` | Attention：`dsv41` | 客户端请求中的模型名。 |
| Attention API | `127.0.0.1:18031` | `<NODE0_IP>:18032` | 客户端只向 Attention 发送请求。 |
| `--max-model-len` | 1024 | 2048 | 输入与生成 token 总长度上限。 |
| `--max-num-batched-tokens` / `--max-num-seqs` | 128 / 2 | 512 / 16 | 单次调度 token 数和序列数上限。 |
| `--block-size` | 128 | 128 | KV Cache block 大小。 |
| `--tokenizer-mode` / `--quantization` | `deepseek_v41` / `deepseek_v4_fp8` | `deepseek_v41` / `deepseek_v4_fp8` | 选择模型 tokenizer 和量化方式。 |
| Engram | Attention 启用 CPU offload 和 DP 共享内存 | `engram_layer_ids=[]`，关闭 Engram | 同步 FFN 构建模型时会移除 Engram 配置。 |
| `--compilation-config` | `FULL_DECODE_ONLY`，capture sizes 为 `[6,12]` | `FULL_DECODE_ONLY` | A/F 使用相同的主模型解码图模式。 |
| `--enable-dbo` | A/F 均启用，`--ubatch-size 2` | 仅 Attention 启用 | 将计算拆成两个 microbatch。异步 FFN 按 Window 槽位处理收到的 microbatch。 |
| `--speculative-config` | Attention 启用 DSpark，FFN 传入相同配置。`num_speculative_tokens=5`，`enforce_eager=true` | 仅 Attention 配置，`num_speculative_tokens=5`，`enforce_eager=false` | 同步 FFN 用 `1 + num_speculative_tokens` 对齐主模型的解码图形状。草稿模型由 Attention 加载并运行。Window 要求 `num_speculative_tokens` 与权重的 `dspark_block_size` 一致。 |
| `connector` | `P2pHcclAFDConnector` | `WindowAFDConnector` | 选择 A/F 通信方式。 |
| `afd.host` / `afd.port` | `127.0.0.1:29600` | `<NODE0_IP>:29601` | A/F 通信的 rendezvous 地址。 |
| `--data-parallel-address` / `--data-parallel-rpc-port` | 本机，A=`29550`，F=`29560` | `<NODE0_IP>`，A=`29551`，F=`29561` | A/F 各自使用独立的 DP 控制端口。异步 FFN 的三个节点共用 `<NODE0_IP>:29561`。 |
| `num_attention_ranks` / `num_ffn_ranks` | 4 / 4 | 4 / 18 | Attention 和 FFN 的全局 rank 数。 |
| `compute_gate_on_attention` / `async` | `false` / 未配置 | `true` / `true` | 同步方案由 FFN 执行 Gate，异步方案由 Attention 执行 Gate 并启用 Window 异步通信。 |
| `connector_extra_config.micro_batch_num` | 未配置 | A/F 均为 `2` | Window 的传输槽位数，与 Attention 的 microbatch 数一致。 |
| `connector_extra_config.quant_mode` | 未配置 | A/F 均使用默认值 `4` | A2F 使用 MXFP8 传输激活，格式为 FP8 E4M3FN，每 32 个元素共用一个 E8M0 缩放因子。 |
| 调度方式 | `--no-async-scheduling` | `--async-scheduling` | 控制 vLLM 的请求调度。Window 的 A/F 异步通信由 `afd.async` 控制。 |

异步方案中，各节点须使用一致的权重、插件版本和 Window 配置；启动前确认上述端口未被占用，并在各节点的防火墙策略中放行所需端口。同步方案保留 Engram，异步方案关闭 Engram，比较输出时应使用各自相同 Engram 设置的对照。

## 8. 请求验证

AFD-only 方案向 Attention 的 `/v1/completions` 发送请求。PD + AFD 同步和异步方案分别通过 Proxy 的 `/v1/completions` 和 `/v1/chat/completions` 发送请求。

**同步方案**：在部署容器内或同一宿主机执行：

```bash
curl -fsS http://127.0.0.1:18031/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dsv41-afd","prompt":"请用三句话介绍深圳。","temperature":0,"max_tokens":32}'
```

**双节点 PD + AFD 同步方案**在 Proxy 所在容器内执行以下命令。

```bash
curl -fsS http://127.0.0.1:18030/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dsv41-afd","prompt":"请用三句话介绍深圳。","temperature":0,"max_tokens":32}'
```

**三节点异步方案**在能访问 Node 0 的终端执行以下命令，并将 `<NODE0_IP>` 替换为 Node 0 的实际 IP。

```bash
curl -fsS 'http://<NODE0_IP>:18032/v1/completions' \
  -H 'Content-Type: application/json' \
  -d '{"model":"dsv41","prompt":"请用三句话介绍深圳。","temperature":0,"max_tokens":32}'
```

**单节点 PD + AFD 异步方案**在部署容器内执行以下命令。

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dsv41","messages":[{"role":"user","content":"请用三句话介绍深圳。"}],"temperature":0,"max_tokens":256}'
```

首次请求成功返回生成文本后，至少再发送一次相同请求和一次不同长度的请求，确认服务能够持续处理请求。

## 9. 相关链接

- [DeepSeek-V4.1 Attention-FFN 分离方案](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4_1/zh/deepseek_v4.1_afd_guide.md)
- [afd-plugin 仓库](https://github.com/vllm-project/afd-plugin)
- [DeepSeek-V4.1 HCCL P2P 与 Window AFD 实现（afd-plugin#668）](https://github.com/vllm-project/afd-plugin/pull/668)
- [vLLM](https://github.com/vllm-project/vllm)
- [vLLM-Ascend](https://github.com/vllm-project/vllm-ascend)
