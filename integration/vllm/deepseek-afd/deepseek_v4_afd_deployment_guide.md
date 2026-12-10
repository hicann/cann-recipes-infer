# DeepSeek-V4 AFD 部署与启动指南

本文介绍 DeepSeek-V4 Attention-FFN 分离（AFD）服务在昇腾 950 DT 平台上的部署配置和启动命令，涵盖同步和异步两种模式。同步模式使用 `P2pHcclAFDConnector`，异步模式使用 `WindowAFDConnector`。对应源码见 vLLM 社区 afd-plugin 插件 [npu/decode_async 分支](https://github.com/vllm-project/afd-plugin/tree/npu/decode_async)。

设计和实现细节见 [cann-recipes-docs《DeepSeek-V4 Attention-FFN 分离方案》](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4/zh/deepseek_v4_afd_guide.md)。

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
| 同步 AFD | 单节点，4A2F；Attention 使用 NPU 0–3，FFN 使用 NPU 4–5 | U2、`FULL_DECODE_ONLY`、DSpark |
| PD + AFD 同步 | 单节点，2P4A2F | Prefill 使用 eager，Decode 使用 U2、`FULL_DECODE_ONLY` 和 DSpark |
| 异步 AFD | 双节点，2A14F；FFN 使用 6+8 卡 | U2、`FULL_DECODE_ONLY`、DSpark |
| PD + AFD 异步 | 三节点，4P4A14F；FFN 使用 4+8+2 卡 | PD 分离、U2、`FULL_DECODE_ONLY`、DSpark |

## 2. 版本、镜像和代码

| 组件 | 同步基线 | 异步基线 |
| --- | --- | --- |
| vLLM | `0.23.0` | `0.23.0` |
| vLLM-Ascend | `rfc/vllm_cann`, `11ee45653b1` | `rfc/vllm_cann`, `11ee45653b1` |
| afd-plugin | `npu/decode_async`, `5deff8d6d` | `npu/decode_async`, `5deff8d6d` |

### 2.1 镜像

本指南中的部署命令已在以下 2026-11-25 构建的 CANN 9.3.0 镜像中完成验证。

[vllm-ascend-afd-dsv4_afd_950_cann9.3.0_arrch_image_20261125.tar.gz 镜像下载链接](https://cann-ai.obs.cn-north-4.myhuaweicloud.com:443/afd/vllm-ascend-afd-dsv4_afd_950_cann9.3.0_arrch_image_20261125.tar.gz)


```bash
docker load -i vllm-ascend-afd-dsv4_afd_950_cann9.3.0_arrch_image_20261125.tar.gz
```

### 2.2 启动容器

宿主机路径和设备节点应按实际环境调整。

```bash
docker run --runtime=runc -u root -it -d --name vllm-ascend-afd-dsv4-1125 --net=host --privileged=true --shm-size=2g \
--device=/dev/davinci_manager --device=/dev/hisi_hdc --device=/dev/ummu --device=/dev/uburma \
--device=/dev/davinci0 \
--device=/dev/davinci1 \
--device=/dev/davinci2 \
--device=/dev/davinci3 \
--device=/dev/davinci4 \
--device=/dev/davinci5 \
--device=/dev/davinci6 \
--device=/dev/davinci7 \
-v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
-v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
-v /root/host:/root/host  \
-v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
-v /usr/local/sbin:/usr/local/sbin \
-v /usr/local/dcmi:/usr/local/dcmi \
-v /var/log/npu/:/usr/slog \
-v /mnt:/mnt \
-v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json  \
-v /usr/lib64:/usr/lib64   \
-v /usr/bin:/usr/bin \
-v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
-v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
-v /home/:/home/ \
-v /etc/hixlep:/etc/hixlep \
vllm-ascend-afd-dsv4:1125 bash

docker exec -it vllm-ascend-afd-dsv4-1125 bash
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/custom_transformer/bin/set_env.bash
```

### 2.3 编译安装环境

容器中已经安装了对应cann包，以及vllm和vllm-ascend等相关依赖包，需要手动编译安装afd-plugin插件。

```bash
git clone https://github.com/vllm-project/afd-plugin
cd afd-plugin
git checkout 5deff8d6d8246ba200cc2eff7062a969f15639b3
AFD_BUILD_ASCEND_OPS=0 SOC_VERSION=ascend950dt \
  python -m pip install -v --no-build-isolation --no-deps -e .
```

## 3. 同步 AFD 部署

同步方案的 Attention 和 FFN 按相同的 layer/microbatch 顺序推进。本节的示例直接访问 Attention 的 `8910` 端口。

下面的 A4F2 命令按 `P2pHcclAFDConnector` recipe 脚本和当前 DeepSeek-V4 功能校验整理，组合了 U2、`FULL_DECODE_ONLY` 和 DSpark；如果使用的插件提交早于该组合支持，请先切换到版本表中的同步基线。

### 3.1 公共环境变量

```bash
export MODEL_PATH=/home/models/DeepSeek-V4-Flash-DSpark
export AFD_HOST=127.0.0.1
export AFD_PORT=29761
export MAX_MODEL_LEN=4096
export MAX_NUM_SEQS=8
export VLLM_PLUGINS=ascend,ascend_model,ascend_model_loader,ascend_kv_connector,afd
```

同步方案为单节点部署，AFD 控制面使用 `127.0.0.1`。

### 3.2 Attention 启动命令

```bash
HCCL_BUFFSIZE=1024 \
VLLM_PLUGINS="$VLLM_PLUGINS" \
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
HCCL_IF_BASE_PORT=51000 \
python -m vllm.entrypoints.openai.api_server \
--model "$MODEL_PATH" --port 8910 --served-model-name dsv4-afd \
--max-model-len "$MAX_MODEL_LEN" --max-num-batched-tokens 4096 \
--max-num-seqs "$MAX_NUM_SEQS" --data-parallel-size 4 \
--tensor-parallel-size 1 --enable-expert-parallel \
--tokenizer-mode deepseek_v4 --safetensors-load-strategy lazy \
--block-size 128 --no-enable-prefix-caching \
--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,32]}' \
--enable-dbo --dbo-decode-token-threshold 2 --dbo-prefill-token-threshold 12 \
--speculative-config '{"num_speculative_tokens":5,"method":"mtp","enforce_eager":false}' \
--additional-config "{\"afd\":{\"role\":\"attention\",\"connector\":\"P2pHcclAFDConnector\",\"host\":\"${AFD_HOST}\",\"port\":${AFD_PORT},\"num_attention_ranks\":4,\"num_ffn_ranks\":2}}"
```

### 3.3 FFN 启动命令

```bash
HCCL_BUFFSIZE=2048 \
VLLM_PLUGINS="$VLLM_PLUGINS" \
ASCEND_RT_VISIBLE_DEVICES=4,5 \
HCCL_IF_BASE_PORT=52000 \
python -m vllm.entrypoints.openai.api_server \
--model "$MODEL_PATH" --port 8911 --served-model-name dsv4-afd-ffn \
--max-model-len "$MAX_MODEL_LEN" --max-num-batched-tokens 8192 \
--max-num-seqs "$MAX_NUM_SEQS" --data-parallel-size 2 \
--tensor-parallel-size 1 --enable-expert-parallel \
--tokenizer-mode deepseek_v4 --safetensors-load-strategy lazy \
--block-size 128 --no-enable-prefix-caching \
--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,32]}' \
--enable-dbo --dbo-decode-token-threshold 2 --dbo-prefill-token-threshold 12 \
--additional-config "{\"afd\":{\"role\":\"ffn\",\"connector\":\"P2pHcclAFDConnector\",\"host\":\"${AFD_HOST}\",\"port\":${AFD_PORT},\"num_attention_ranks\":4,\"num_ffn_ranks\":2}}"
```

先启动 FFN，再启动 Attention。两侧都使用 `--enable-dbo`，因此运行时采用两个 ubatch；`FULL_DECODE_ONLY` 表示只对 decode 形状进行 ACLGraph capture/replay。DSpark 的 draft/proposer 只在 Attention 服务中启用，FFN 命令不能添加 `--speculative-config`。

## 4. PD + AFD 同步部署

单节点使用 2P4A2F。Prefill 使用 NPU 0–1，Decode Attention 使用 NPU 2–5，FFN 使用 NPU 6–7。Prefill 通过 `MooncakeHybridConnector` 向 Decode Attention 传输 KV Cache。Decode Attention 和 FFN 使用 `P2pHcclAFDConnector`、U2 和 `FULL_DECODE_ONLY`。Decode Attention 启用 DSpark，权重的 `dspark_block_size` 为 `5`。

### 4.1 公共环境变量

在各启动终端执行以下命令，按实际环境设置 `MODEL_PATH`、`VLLM_HOST_IP` 和 `NIC_NAME`。容器内 `/etc/hixlep` 应包含 NPU 0–5 对应的 `ub_endpoint_npu_<设备号>.json` 文件。

```bash
export MODEL_PATH=/home/models/DeepSeek-V4-Flash-DSpark
export VLLM_HOST_IP=192.0.2.10
export NIC_NAME=enp34s0f1
export HCCL_IF_IP="$VLLM_HOST_IP"
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"
export HCCL_EXEC_TIMEOUT=0
export VLLM_USE_V1=1
export VLLM_PLUGINS=ascend,ascend_model,ascend_model_loader,ascend_kv_connector,afd

export AFD_HOST="$VLLM_HOST_IP"
export AFD_PORT=29761
export KV_EXTRA_CONFIG='{"prefill":{"dp_size":2,"tp_size":1},"decode":{"dp_size":4,"tp_size":1},"ascend_local_comm_res_path":"/etc/hixlep"}'

export AFD_HCCL_EAGER_U2_STREAM_OVERLAP=0
```

### 4.2 Prefill（2P）

Prefill 使用原生 vLLM-Ascend Worker，并加载 `afd` 以启用 DSpark PD 的 KV Cache 布局兼容补丁。

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 HCCL_IF_BASE_PORT=50000 \
vllm serve "$MODEL_PATH" --host 0.0.0.0 --port 8100 \
  --api-server-count 1 --served-model-name dsv4-afd \
  --max-model-len 4096 --max-num-batched-tokens 4096 --max-num-seqs 8 \
  --data-parallel-size 2 --tensor-parallel-size 1 --enable-expert-parallel \
  --all2all-backend flashinfer_all2allv --seed 1024 --gpu-memory-utilization 0.91 \
  --tokenizer-mode deepseek_v4 --safetensors-load-strategy prefetch \
  --block-size 32 --no-enable-prefix-caching --enforce-eager \
  --kv-transfer-config "{\"kv_connector\":\"MooncakeHybridConnector\",\"kv_role\":\"kv_producer\",\"engine_id\":\"dsv4-prefill\",\"kv_port\":30000,\"kv_parallel_size\":1,\"kv_connector_extra_config\":${KV_EXTRA_CONFIG}}"
```

### 4.3 FFN（2F）

Prefill 的 `8100/health` 就绪后，启动 FFN 并紧接着启动 Decode Attention。两侧在启动期间建立 AFD 连接。

```bash
ASCEND_RT_VISIBLE_DEVICES=6,7 HCCL_IF_BASE_PORT=52000 HCCL_BUFFSIZE=2048 \
PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
vllm serve "$MODEL_PATH" --host 127.0.0.1 --port 8911 \
  --api-server-count 1 --served-model-name dsv4-afd-ffn \
  --max-model-len 4096 --max-num-batched-tokens 8192 --max-num-seqs 8 \
  --data-parallel-size 2 --tensor-parallel-size 1 --enable-expert-parallel \
  --all2all-backend flashinfer_all2allv --seed 1024 --gpu-memory-utilization 0.91 \
  --shutdown-timeout 20 --tokenizer-mode deepseek_v4 --safetensors-load-strategy prefetch \
  --block-size 32 --kv-cache-dtype auto --no-enable-prefix-caching \
  --no-async-scheduling --enable-dbo --dbo-decode-token-threshold 2 --dbo-prefill-token-threshold 12 \
  --max-cudagraph-capture-size 8 --cudagraph-capture-sizes 1 2 4 8 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config "{\"afd\":{\"role\":\"ffn\",\"connector\":\"P2pHcclAFDConnector\",\"host\":\"${AFD_HOST}\",\"port\":${AFD_PORT},\"num_attention_ranks\":4,\"num_ffn_ranks\":2}}"
```

### 4.4 Decode Attention（4A）

```bash
ASCEND_RT_VISIBLE_DEVICES=2,3,4,5 HCCL_IF_BASE_PORT=51000 HCCL_BUFFSIZE=1024 \
PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
vllm serve "$MODEL_PATH" --host 0.0.0.0 --port 8910 \
  --api-server-count 1 --served-model-name dsv4-afd \
  --max-model-len 4096 --max-num-batched-tokens 4096 --max-num-seqs 8 \
  --data-parallel-size 4 --tensor-parallel-size 1 --enable-expert-parallel \
  --all2all-backend flashinfer_all2allv --seed 1024 --gpu-memory-utilization 0.91 \
  --shutdown-timeout 20 --tokenizer-mode deepseek_v4 --safetensors-load-strategy prefetch \
  --block-size 32 --kv-cache-dtype auto --no-enable-prefix-caching \
  --no-async-scheduling --enable-dbo --dbo-decode-token-threshold 2 --dbo-prefill-token-threshold 12 \
  --max-cudagraph-capture-size 48 --cudagraph-capture-sizes 6 12 24 48 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":5,"draft_sample_method":"greedy","enforce_eager":true}' \
  --kv-transfer-config "{\"kv_connector\":\"MooncakeHybridConnector\",\"kv_role\":\"kv_consumer\",\"engine_id\":\"dsv4-decode\",\"kv_port\":31000,\"kv_parallel_size\":1,\"kv_connector_extra_config\":${KV_EXTRA_CONFIG}}" \
  --additional-config "{\"afd\":{\"role\":\"attention\",\"connector\":\"P2pHcclAFDConnector\",\"host\":\"${AFD_HOST}\",\"port\":${AFD_PORT},\"num_attention_ranks\":4,\"num_ffn_ranks\":2}}"
```

### 4.5 Proxy

Prefill 和 Decode Attention 的 `/health` 均就绪后，在 `afd-plugin` 源码根目录启动 Proxy。

```bash
python tools/proxy_server.py --host 0.0.0.0 --port 9000 --workers 1 \
  --prefiller-hosts "$VLLM_HOST_IP" --prefiller-ports 8100 \
  --decoder-hosts "$VLLM_HOST_IP" --decoder-ports 8910
```

## 5. 异步 AFD 部署

下面是双节点 2A14F 配置。第一个节点运行 2 个 Attention rank 和 6 个 FFN rank，第二个节点运行 8 个 FFN rank。第二个节点使用 `--headless`，不提供用户请求入口。

Window FFN 把每个「层 × 本地专家」组合打包为一个 grouped matmul（GMM）group，每个 FFN rank 最多支持 1024 个 group。DeepSeek-V4 Flash 有 43 层，因此一个 routed FFN rank 每层最多承载 `⌊1024 / 43⌋ = 23` 个路由专家。每层的 256 个路由专家至少需要 `⌈256 / 23⌉ = 12` 个 routed rank，另需 1 个 shared rank 承载共享专家。本示例使用 13 个 routed rank 和 1 个 shared rank，每个 routed rank 每层承载 19 或 20 个路由专家。

### 5.1 公共环境变量

在每个启动终端中先设置以下变量，两台节点使用相同的对应关系：`NODE1_IP` 为第一节点（2A+6F）的可达 IP，`NODE2_IP` 为第二节点（8F）的可达 IP。下方引号内为占位内容，执行前必须替换为实际 IP。命令中的 `VLLM_HOST_IP` 和 `HCCL_IF_IP` 使用各自节点的 IP；`afd.host` 和 FFN 的 `--data-parallel-address` 均指向 `NODE1_IP`。网卡名 `enp34s0f1` 按当前节点的实际网卡修改。

```bash
export NODE1_IP="节点1的IP地址"
export NODE2_IP="节点2的IP地址"
```

以下 JSON 中的 `'"$NODE1_IP"'` 用于让 Bash 展开变量，同时保留 JSON 字符串所需的双引号。

### 5.2 第一节点：Attention（2A）

```bash
# 2A
HCCL_BUFFSIZE=1024 VLLM_HOST_IP="$NODE1_IP" HCCL_IF_IP="$NODE1_IP" GLOO_SOCKET_IFNAME="enp34s0f1" HCCL_SOCKET_IFNAME="enp34s0f1" TP_SOCKET_IFNAME="enp34s0f1" VLLM_PLUGINS=ascend,ascend_model,ascend_model_loader,ascend_kv_connector,afd ASCEND_RT_VISIBLE_DEVICES=0,1 HCCL_IF_BASE_PORT=51000 python -m vllm.entrypoints.openai.api_server \
  --model /home/models/DeepSeek-V4-Flash-DSpark \
  --port 8900 \
  --served-model-name dsv4-afd \
  --max-model-len 2048 \
  --max-num-batched-tokens 192 \
  --max-num-seqs 32 \
  --data-parallel-size 2 \
  --enable-expert-parallel \
  --tokenizer-mode deepseek_v4 \
  --safetensors-load-strategy lazy \
  --block-size 128 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,32]}' \
  --enable-dbo \
  --speculative-config '{"num_speculative_tokens":5,"method":"mtp","enforce_eager":false}' \
  --additional-config '{
    "afd": {
      "role": "attention",
      "connector": "WindowAFDConnector",
      "host": "'"$NODE1_IP"'",
      "port": 29761,
      "num_attention_ranks": 2,
      "num_ffn_ranks": 14,
      "compute_gate_on_attention": true,
      "async": true,
      "connector_extra_config": {
        "micro_batch_num": 2,
        "quant_mode": 4
      }
    }
  }'
```

### 5.3 第一节点：FFN（6F）

```bash
# 6F
HCCL_BUFFSIZE=1024 VLLM_HOST_IP="$NODE1_IP" HCCL_IF_IP="$NODE1_IP" GLOO_SOCKET_IFNAME="enp34s0f1" HCCL_SOCKET_IFNAME="enp34s0f1" TP_SOCKET_IFNAME="enp34s0f1" VLLM_PLUGINS=ascend,ascend_model,ascend_model_loader,ascend_kv_connector,afd ASCEND_RT_VISIBLE_DEVICES=2,3,4,5,6,7 HCCL_IF_BASE_PORT=52000 python -m vllm.entrypoints.openai.api_server \
  --model /home/models/DeepSeek-V4-Flash-DSpark \
  --port 8911 \
  --served-model-name dsv4-afd-ffn \
  --max-model-len 2048 \
  --max-num-batched-tokens 192 \
  --max-num-seqs 32 \
  --data-parallel-size 14 \
  --data-parallel-size-local 6 \
  --data-parallel-address "$NODE1_IP" \
  --data-parallel-rpc-port 13345 \
  --enable-expert-parallel \
  --tokenizer-mode deepseek_v4 \
  --safetensors-load-strategy lazy \
  --block-size 128 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,32]}' \
  --enable-dbo \
  --additional-config '{
    "afd": {
      "role": "ffn",
      "connector": "WindowAFDConnector",
      "host": "'"$NODE1_IP"'",
      "port": 29761,
      "num_attention_ranks": 2,
      "num_ffn_ranks": 14,
      "compute_gate_on_attention": true,
      "async": true,
      "connector_extra_config": {
        "micro_batch_num": 2,
        "quant_mode": 4
      }
    }
  }'
```

### 5.4 第二节点：FFN（8F）

```bash
# 8F
HCCL_BUFFSIZE=1024 VLLM_HOST_IP="$NODE2_IP" HCCL_IF_IP="$NODE2_IP" GLOO_SOCKET_IFNAME="enp34s0f1" HCCL_SOCKET_IFNAME="enp34s0f1" TP_SOCKET_IFNAME="enp34s0f1" VLLM_PLUGINS=ascend,ascend_model,ascend_model_loader,ascend_kv_connector,afd ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HCCL_IF_BASE_PORT=52000 vllm serve /home/models/DeepSeek-V4-Flash-DSpark \
  --served-model-name dsv4-afd-ffn \
  --max-model-len 2048 \
  --max-num-batched-tokens 192 \
  --max-num-seqs 32 \
  --data-parallel-size 14 \
  --data-parallel-size-local 8 \
  --data-parallel-start-rank 6 \
  --data-parallel-address "$NODE1_IP" \
  --data-parallel-rpc-port 13345 \
  --headless \
  --enable-expert-parallel \
  --tokenizer-mode deepseek_v4 \
  --safetensors-load-strategy lazy \
  --block-size 128 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,32]}' \
  --enable-dbo \
  --additional-config '{
    "afd": {
      "role": "ffn",
      "connector": "WindowAFDConnector",
      "host": "'"$NODE1_IP"'",
      "port": 29761,
      "num_attention_ranks": 2,
      "num_ffn_ranks": 14,
      "compute_gate_on_attention": true,
      "async": true,
      "connector_extra_config": {
        "micro_batch_num": 2,
        "quant_mode": 4
      }
    }
  }'
```

异步方案先启动两个 FFN 服务，再启动 Attention 服务。三个进程中的 `num_attention_ranks`、`num_ffn_ranks`、Window 端口、`micro_batch_num`、`quant_mode` 和 Graph 模式必须一致；请求只发送到 Attention 的 `8900` 端口。

## 6. PD + AFD 异步部署

部署 DeepSeek-V4 Flash 完整权重时，按第 5 节的计算，Window FFN 至少需要 13 张卡。Prefill 和 Decode Attention 各使用 4 张卡时，PD + AFD 合计至少需要 21 张卡，超过两个计算节点可提供的 16 张卡。本示例使用完整权重，在三个计算节点上以 4P4A14F 配置部署。

第一节点部署 4 个 Decode Attention rank 和 4 个 FFN rank，第二节点部署 8 个 FFN rank，第三节点部署 4 个 Prefill rank 和 2 个 FFN rank。客户端通过 Proxy 访问服务。Prefill 使用原生 vLLM-Ascend，通过 `MooncakeHybridConnector` 向 Decode Attention 传输 KV Cache。Decode Attention 和 FFN 使用 Window AFD。

### 6.1 公共环境变量

在每个启动终端中先设置相同的公共变量。`NODE1_IP` 为 4A+4F 节点，`NODE2_IP` 为 8F 节点，`P_NODE_IP` 为 4P+2F 节点。下方引号内为占位内容，执行前必须替换为实际 IP。`afd.host` 和 FFN 的 `--data-parallel-address` 均指向 `NODE1_IP`；网卡名按实际环境修改。

```bash
export NODE1_IP="节点1的IP地址"
export NODE2_IP="节点2的IP地址"
export P_NODE_IP="节点3的IP地址"
export NIC_NAME=enp34s0f1

export GLOO_SOCKET_IFNAME="$NIC_NAME"
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"

export HCCL_BUFFSIZE=2560
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=204
export HCCL_CONNECT_TIMEOUT=1200
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE=AIV
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export MODEL_PATH=/home/models/DeepSeek-V4-Flash-DSpark

export MAX_MODEL_LEN=80000
export MAX_NUM_SEQS=48
export MAX_NUM_BATCHED_TOKENS=480
export MAX_NUM_BATCHED_TOKENS_PREFILL=8192

export GRAPH_CONFIG='{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[6,48,96,144,192,288]}'
export AFD_FFN_CONFIG="{\"afd\":{\"role\":\"ffn\",\"connector\":\"WindowAFDConnector\",\"host\":\"${NODE1_IP}\",\"port\":29761,\"num_attention_ranks\":4,\"num_ffn_ranks\":14,\"compute_gate_on_attention\":true,\"async\":true,\"connector_extra_config\":{\"micro_batch_num\":2}}}"
export AFD_ATTENTION_CONFIG="{\"afd\":{\"role\":\"attention\",\"connector\":\"WindowAFDConnector\",\"host\":\"${NODE1_IP}\",\"port\":29761,\"num_attention_ranks\":4,\"num_ffn_ranks\":14,\"compute_gate_on_attention\":true,\"async\":true,\"connector_extra_config\":{\"micro_batch_num\":2}}}"
export SPECULATIVE_CONFIG='{"num_speculative_tokens":5,"method":"mtp","enforce_eager":false}'
```

### 6.2 第一节点：Decode Attention（4A）

```bash
export HCCL_IF_IP="$NODE1_IP"
export VLLM_HOST_IP="$NODE1_IP"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export HCCL_IF_BASE_PORT=51000
export VLLM_PLUGINS=ascend,ascend_model,ascend_model_loader,ascend_kv_connector,afd
export KV_CONSUMER_CONFIG='{"kv_connector":"MooncakeHybridConnector","kv_role":"kv_consumer","kv_port":30100,"engine_id":"1","kv_connector_extra_config":{"prefill":{"dp_size":4,"tp_size":1},"decode":{"dp_size":4,"tp_size":1},"ascend_local_comm_res_path":"/etc/hixlep"}}'
vllm serve "$MODEL_PATH" --host 0.0.0.0 --port 8901 \
  --served-model-name dsv4 \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --data-parallel-size 4 \
  --data-parallel-rpc-port 13400 \
  --tensor-parallel-size 1 \
  --enable-expert-parallel \
  --tokenizer-mode deepseek_v4 \
  --safetensors-load-strategy lazy \
  --block-size 128 \
  --gpu-memory-utilization 0.98 \
  --kv-transfer-config "$KV_CONSUMER_CONFIG" \
  --additional-config "$AFD_ATTENTION_CONFIG" \
  --compilation-config "$GRAPH_CONFIG" \
  --enable-dbo \
  --no-enable-prefix-caching \
  --speculative-config "$SPECULATIVE_CONFIG"
```

### 6.3 第一节点：FFN（4F）

```bash
export HCCL_IF_IP="$NODE1_IP"
export VLLM_HOST_IP="$NODE1_IP"
export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7
export HCCL_IF_BASE_PORT=52000
export VLLM_PLUGINS=ascend,ascend_model,ascend_model_loader,ascend_kv_connector,afd
vllm serve "$MODEL_PATH" --host 0.0.0.0 --port 8911 \
  --served-model-name dsv4-afd-ffn \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --data-parallel-size 14 \
  --data-parallel-size-local 4 \
  --data-parallel-start-rank 0 \
  --data-parallel-address "$NODE1_IP" \
  --data-parallel-rpc-port 13346 \
  --tensor-parallel-size 1 \
  --enable-expert-parallel \
  --tokenizer-mode deepseek_v4 \
  --safetensors-load-strategy lazy \
  --block-size 128 \
  --gpu-memory-utilization 0.98 \
  --additional-config "$AFD_FFN_CONFIG" \
  --compilation-config "$GRAPH_CONFIG" \
  --enable-dbo
```

### 6.4 第二节点：FFN（8F）

```bash
export HCCL_IF_IP="$NODE2_IP"
export VLLM_HOST_IP="$NODE2_IP"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HCCL_IF_BASE_PORT=52000
export VLLM_PLUGINS=ascend,ascend_model,ascend_model_loader,ascend_kv_connector,afd
vllm serve "$MODEL_PATH" \
  --served-model-name dsv4-afd-ffn \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --data-parallel-size 14 \
  --data-parallel-size-local 8 \
  --data-parallel-start-rank 4 \
  --data-parallel-address "$NODE1_IP" \
  --data-parallel-rpc-port 13346 \
  --headless \
  --tensor-parallel-size 1 \
  --enable-expert-parallel \
  --tokenizer-mode deepseek_v4 \
  --safetensors-load-strategy lazy \
  --block-size 128 \
  --gpu-memory-utilization 0.98 \
  --additional-config "$AFD_FFN_CONFIG" \
  --compilation-config "$GRAPH_CONFIG" \
  --enable-dbo
```

### 6.5 第三节点：FFN（2F）

```bash
export HCCL_IF_IP="$P_NODE_IP"
export VLLM_HOST_IP="$P_NODE_IP"
export ASCEND_RT_VISIBLE_DEVICES=6,7
export HCCL_IF_BASE_PORT=52000
export VLLM_PLUGINS=ascend,ascend_model,ascend_model_loader,ascend_kv_connector,afd
vllm serve "$MODEL_PATH" \
  --served-model-name dsv4-afd-ffn \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --data-parallel-size 14 \
  --data-parallel-size-local 2 \
  --data-parallel-start-rank 12 \
  --data-parallel-address "$NODE1_IP" \
  --data-parallel-rpc-port 13346 \
  --headless \
  --tensor-parallel-size 1 \
  --enable-expert-parallel \
  --tokenizer-mode deepseek_v4 \
  --safetensors-load-strategy lazy \
  --block-size 128 \
  --gpu-memory-utilization 0.98 \
  --additional-config "$AFD_FFN_CONFIG" \
  --compilation-config "$GRAPH_CONFIG" \
  --enable-dbo
```

### 6.6 第三节点：Prefill（4P）

Prefill 使用原生 vLLM-Ascend，不加载 `afd` 插件。

```bash
export HCCL_IF_IP="$P_NODE_IP"
export VLLM_HOST_IP="$P_NODE_IP"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export HCCL_IF_BASE_PORT=40000
export VLLM_PLUGINS=ascend,ascend_model,ascend_model_loader,ascend_kv_connector
export KV_PRODUCER_CONFIG='{"kv_connector":"MooncakeHybridConnector","kv_role":"kv_producer","kv_port":30000,"engine_id":"0","kv_connector_extra_config":{"prefill":{"dp_size":4,"tp_size":1},"decode":{"dp_size":4,"tp_size":1},"ascend_local_comm_res_path":"/etc/hixlep"}}'
vllm serve "$MODEL_PATH" --host 0.0.0.0 --port 8900 \
  --served-model-name dsv4 \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS_PREFILL" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --data-parallel-size 4 \
  --data-parallel-rpc-port 13500 \
  --tensor-parallel-size 1 \
  --enable-expert-parallel \
  --seed 1024 \
  --no-disable-hybrid-kv-cache-manager \
  --model-loader-extra-config '{"enable_multithread_load":"true","num_threads":128}' \
  --enable-prefix-caching --safetensors-load-strategy prefetch \
  --trust-remote-code \
  --tokenizer-mode deepseek_v4 \
  --tool-call-parser deepseek_v4 \
  --enable-auto-tool-choice \
  --reasoning-parser deepseek_v4 \
  --gpu-memory-utilization 0.98 \
  --enforce-eager \
  --block-size 128 \
  --speculative-config "$SPECULATIVE_CONFIG" \
  --additional-config '{"ascend_compilation_config":{"enable_npugraph_ex":false,"enable_static_kernel":false},"enable_cpu_binding":true,"enable_shared_expert_dp":true,"enable_dsa_cp":false}' \
  --kv-transfer-config "$KV_PRODUCER_CONFIG"
```

### 6.7 第三节点：Proxy

以下命令需要在版本表对应的 vLLM-Ascend 源码根目录执行；如果环境中只安装了 vLLM-Ascend Python 包，需要先获取对应版本的源码。

```bash
python examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
  --host 0.0.0.0 \
  --port 8001 \
  --prefiller-hosts "$P_NODE_IP" \
  --prefiller-ports 8900 \
  --decoder-hosts "$NODE1_IP" \
  --decoder-ports 8901
```

推荐启动顺序为：第一节点 FFN leader、第二和第三节点 headless FFN、第一节点 Decode Attention、第三节点 Prefill，最后启动 Proxy。所有 A/F 进程中的 A/F rank 数、Window 地址、`micro_batch_num`、`quant_mode` 和 Graph 配置必须一致。端到端请求只发送到 Proxy 的 `8001` 端口。

## 7. 启动参数说明

下表说明各部署示例的关键参数。具体取值以对应章节中已经验证的命令为准。

| 参数 | 适用范围 | 说明 |
| --- | --- | --- |
| `MODEL_PATH` / `--model` | 所有模型服务 | DeepSeek-V4 DSpark 权重路径，各角色必须能够访问同一版本的权重。 |
| `--port` / Proxy `--port` | API 服务 | 直接访问 Attention 时，同步使用 `8910`，异步使用 `8900`。PD + AFD 通过 Proxy 接收请求，同步使用 `9000`，异步使用 `8001`。 |
| `ASCEND_RT_VISIBLE_DEVICES` | 所有模型服务 | 指定当前进程可见的 NPU，必须与该节点承担的 P/A/F rank 数一致。 |
| `VLLM_HOST_IP`、`HCCL_IF_IP` | 同步 PD、异步方案 | 使用当前节点的可达 IP。多节点 Window 部署的 `afd.host` 和 FFN DP 地址指向 FFN leader 所在节点。 |
| `GLOO_SOCKET_IFNAME`、`HCCL_SOCKET_IFNAME`、`TP_SOCKET_IFNAME` | 同步 PD、异步方案 | 指定控制面和集合通信使用的网卡，按各节点实际网卡名修改。 |
| `VLLM_PLUGINS` | 所有模型服务 | A/F 加载 `afd`。同步 PD 的 Prefill 也加载 `afd`，以启用 DSpark PD 的 KV Cache 布局兼容补丁。异步 PD 的 Prefill 使用 vLLM-Ascend 和 KV Connector。 |
| `--max-model-len` | P/A/F | 最大上下文长度，需要同时满足模型配置、KV Cache 和显存容量。 |
| `--max-num-batched-tokens`、`--max-num-seqs` | P/A/F | 控制单轮 token 和请求容量。Window A/F 按验证命令保持一致；PD Prefill 可根据 Prefill 吞吐和显存独立配置。 |
| `--data-parallel-size` | P/A/F | 当前角色的全局 DP rank 数；多节点 FFN 填写 FFN 全局 rank 总数。 |
| `--data-parallel-size-local`、`--data-parallel-start-rank` | 多节点 FFN | 分别指定当前节点承载的 FFN rank 数及其全局起始 rank，各节点区间不能重叠。 |
| `--data-parallel-address`、`--data-parallel-rpc-port` | 多节点 FFN | FFN DP worker 的发现和控制地址，所有 FFN 节点必须使用同一组地址和端口。 |
| `--tensor-parallel-size` | P/A/F | 单个 DP rank 内的 TP 规模；本指南均使用 TP1。 |
| `--enable-expert-parallel` | P/A/F | 启用 MoE Expert Parallel。 |
| `--block-size` | P/A/F | KV Cache block 大小。同步 PD 使用 `32`，其余示例使用 `128`。 |
| `--tokenizer-mode deepseek_v4` | P/A/F | 启用 DeepSeek-V4 tokenizer 和模型适配。 |
| `--safetensors-load-strategy` | P/A/F | 控制权重加载策略；不同角色按已验证命令使用 `lazy` 或 `prefetch`。 |
| Prefix Caching 参数 | P/A | 同步 PD 的 Prefill 和 Decode Attention 均关闭 Prefix Caching。异步 PD 在 Prefill 开启，在 Decode Attention 关闭。 |
| `--compilation-config`、`--cudagraph-capture-sizes` | A/F | A/F 均使用 `FULL_DECODE_ONLY`。各角色沿用对应启动命令的 capture sizes，同步 PD 的 Decode Attention 和 FFN 分别对应各自的图捕获形状。 |
| `--enable-dbo` | A/F | 启用两个 ubatch 的运行时调度，与 Window 的 `micro_batch_num=2` 配套。 |
| `--speculative-config` | P/A | AFD-only 和同步 PD 仅在 Attention 配置 DSpark。异步 PD 在 Prefill 和 Decode Attention 传入相同的 DSpark 配置。 |
| `--kv-transfer-config` | PD 的 P/A | Prefill 使用 `kv_producer`，Decode Attention 使用 `kv_consumer`；两侧 P/D 的 DP、TP 和 Mooncake 配置必须匹配。 |
| `connector`、`afd.role` | A/F | 选择 `P2pHcclAFDConnector` 或 `WindowAFDConnector`，并声明当前进程为 `attention` 或 `ffn`。 |
| `afd.host`、`afd.port` | A/F | AFD 控制面地址；同一拓扑中的所有 A/F 进程必须一致且可达。 |
| `num_attention_ranks`、`num_ffn_ranks` | A/F | AFD 全局 A/F rank 数，必须与实际拓扑一致。 |
| `compute_gate_on_attention`、`async` | Window A/F | Window 异步方案的 A/F 均设为 `true`，由 Attention 生成路由信息并启用异步协议。 |
| `connector_extra_config.micro_batch_num` | Window A/F | Window 槽位数，本指南设为 `2`，并与运行时 ubatch 数一致。 |
| `connector_extra_config.quant_mode` | Window A/F | A2F 通信量化模式；当前默认值和验证值均为 `4`，使用 FP8 E4M3FN hidden 和 E8M0 scale。 |
| `HCCL_BUFFSIZE`、`HCCL_IF_BASE_PORT` | P/A/F | 分别控制 HCCL buffer 和角色通信端口范围，使用对应验证命令中的取值。 |
| `--headless` | 非 leader FFN 节点 | 作为远端 DP worker 加入 FFN 服务，不创建 API 服务。 |

## 8. 请求验证

服务就绪后，AFD-only 方案在 Attention 节点发送请求，PD + AFD 方案在 Proxy 所在容器内发送请求。

```bash
curl -fsS http://127.0.0.1:8910/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dsv4-afd","messages":[{"role":"user","content":"请用三句话介绍杭州。"}],"temperature":0,"max_tokens":64}'

# 同步 PD + AFD
curl -fsS http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dsv4-afd","messages":[{"role":"user","content":"请用三句话介绍杭州。"}],"temperature":0,"max_tokens":64}'

curl http://127.0.0.1:8900/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages":[{"role":"user","content":"你好，介绍人工智能"}],
    "max_tokens":64,
    "temperature":0
  }'

curl http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages":[{"role":"user","content":"你好，介绍人工智能"}],
    "max_tokens":64,
    "temperature":0
  }'
```

首次请求成功后，至少再发送一次相同请求和一次不同长度的请求，确认服务能够持续处理请求。Graph replay、U2 两个 stage 和 Window/P2P 状态是否按预期复用，需要结合运行日志或 profiling 进一步确认。

## 9. 相关链接

- [DeepSeek-V4 Attention-FFN 分离方案](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4/zh/deepseek_v4_afd_guide.md)
- [afd-plugin npu/decode_async 分支](https://github.com/vllm-project/afd-plugin/tree/npu/decode_async)
- [vLLM](https://github.com/vllm-project/vllm)
- [vLLM-Ascend](https://github.com/vllm-project/vllm-ascend)
