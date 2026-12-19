
openPangu团队开放了针对 openPangu V2 代际 Pro 模型 + Ascend 950 优化 TTFT（首token时延）和 TPOT (增量token时延)的优化技术。在 Agent 多轮数据集上，openPangu 实现 Prefix Cache 命中率达到 93.74%，平均 TTFT 达到 341.56 ms。单请求生成 TPOT ~= 2.03 ms，每秒生成约 493 个 token。多请求生成 TPOT ~= 4.38 ms，约 2740 token/s/卡 的生成速度。更多可以参考[开源代码](https://gitcode.com/openpangu/openPangu-inference-system/tree/openPangu_2.1_Pro_A5)、[openPangu 基于昇腾 950 推理优化实践](https://atomgit.com/cann/cann-recipes-docs/blob/master/infer/llm/openPangu/zh/openpangu_ascend950_inference_tech_report.md) 。

# 部署环境说明

以Ascend950DT (A5) 为例，openPangu-2.1-Pro的W4A4权重版本可通过**PD混部**的配置拉起服务。

## 模型与配置说明

<table>
  <thead>
    <tr>
      <th>模型规格</th>
      <th>模型名称</th>
      <th>部署脚本</th>
      <th>典型部署</th>
      <th>应用场景</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="2">505B</td>
      <td rowspan="2">openPangu-2.1-Pro</td>
      <td><code>tools/deploy/hybrid/run_505_a5_multinode_dp32_mxfp4.sh</code></td>
      <td>tp1dp32（4机A5）</td>
      <td>低时延高吞吐场景</td>
    </tr>
    <tr>
      <td><code>tools/deploy/hybrid/run_505_a5_ultra_low_tp8_mxfp4.sh</code></td>
      <td>tp8dp1（1机A5）</td>
      <td>极低时延场景</td>
    </tr>
  </tbody>
</table>

## 镜像

拉取机器对应镜像

```bash
docker pull swr.cn-east-4.myhuaweicloud.com/omni-ci/omniinfer-a5-arm:release_openPangu2.1-Infer-1.0-202612111727-vllm
```

## 推理代码依赖的packages

适配推理代码的部分 packages 及版本（镜像内已预装）：

* `omni_infer`, Version `0.5.0`
* `vllm`, Version `0.25.1+empty`
* `tiktoken`, Version `0.14.0`
* `tokenizers`, Version `0.23.3`
* `torch`, Version `2.12.0`
* `torch-npu`, Version `2.12.0.post3.dev20261112`
* `transformers`, Version `5.27.0`
* `Python`, Version `3.11.12`

# PD混部拉起推理服务

> **注意**：启动推理服务前，请确保所有参与部署的服务器上，编号为 0～7 的 8 张 NPU 均处于空闲状态，无其他进程占用。可通过 `npu-smi info` 命令检查 NPU 占用情况。

## 基于开源权重

### 推理服务拉起

#### 低时延高吞吐场景（tp1dp32）

仅需在控制节点（NODES[0]）的宿主机上执行以下命令，脚本将自动在各部署节点上创建或复用容器，并启动推理服务。

```bash
# 启动脚本在代码仓中的相对路径为 tools/deploy/hybrid/run_505_a5_multinode_dp32_mxfp4.sh。
# 根据实际部署环境，修改或补充脚本中 ensure_containers() 函数内 docker run 的 -v 参数，配置容器挂载路径。
# 在 NODES 中填写各部署节点的实际 IP，控制节点 NODES[0] 需配置到其余节点的 SSH 免密登录，默认使用 root 用户。
# 建议使用共享存储，确保各节点容器均可通过相同的绝对路径访问相同版本的启动脚本和模型文件。
# NETWORK_IFACE 指定通信网卡名称，如 enp39s0f3 或 bond0，可通过 ip -o -4 addr show 查询，各节点的通信网卡名称需保持一致。
# MODEL_PATH 指定完整的开源模型权重目录，IMAGE 指定容器镜像，CONTAINER 指定容器名称。
# 默认开启 Decode 对齐机制，所有 DP Rank 的待解码请求数均达到阈值后才开始解码。阈值默认为 CONCUR（默认值为 12），四机 32 卡场景下需满足每卡 12 并发，共 384 并发。
export NODES="127.0.0.1,127.0.0.2,127.0.0.3,127.0.0.4"
export NETWORK_IFACE="enp39s0f3"
export MODEL_PATH="/home/user/model_path"
export LOAD_FORMAT="auto"
export IMAGE="image_path"
export CONTAINER="container_name"
# 启动推理服务
bash /home/user/omniinfer/tools/deploy/hybrid/run_505_a5_multinode_dp32_mxfp4.sh

# 查询各节点推理服务进程状态（可选）
bash /home/user/omniinfer/tools/deploy/hybrid/run_505_a5_multinode_dp32_mxfp4.sh status

# 等待推理服务就绪，每隔 10 秒检查一次服务健康状态，默认超时时间为30分钟（可选）
bash /home/user/omniinfer/tools/deploy/hybrid/run_505_a5_multinode_dp32_mxfp4.sh wait
```

可在部署的机器上通过日志追踪服务拉起的进度。

```bash
# LOG_ROOT 为日志根目录，默认为 <脚本所在目录>/server_505_<DP_SIZE>_<CONTAINER>。
# RUN_ID 为每次启动服务时自动生成的时间戳，可通过 cat <LOG_ROOT>/latest_run 获取最近一次启动的 RUN_ID。
# NODE_IP 为 NODES 中需要查看日志的节点 IP。
tail -f <LOG_ROOT>/<RUN_ID>/node_<NODE_IP>.log
```

在控制节点（NODES[0]）的宿主机上执行以下命令，停止所有部署节点上的推理服务。

```bash
# 请使用启动推理服务时相同路径下的脚本，并保持 NODES 和 CONTAINER 的配置一致。
export NODES="127.0.0.1,127.0.0.2,127.0.0.3,127.0.0.4"
export CONTAINER="container_name"
bash /home/user/omniinfer/tools/deploy/hybrid/run_505_a5_multinode_dp32_mxfp4.sh stop
```

> **注意**：
>
> - 上述命令仅停止各节点上的推理服务进程，不会停止或删除容器。
> - 重启或删除容器前，请先通过上述 `stop` 命令停止推理服务，避免残留的 PID 文件导致再次启动时误判服务已运行。
> - 如因异常退出导致 PID 文件残留，请在确认各节点推理服务进程均已退出后，删除对应的 PID 文件（`<LOG_ROOT>/node_<NODE_IP>.pid`），或更换容器名称后重新启动服务。
> - 如需修改容器挂载路径，请在修改启动脚本中的挂载配置后，将 `CONTAINER` 设置为新的容器名称，或删除各部署节点上的原容器，再重新启动推理服务。

#### 极低时延场景（tp8dp1）

基于镜像创建容器

```bash
#!/bin/bash
set -e

# ---修改如下三行--- #
IMAGE="docker-image-path"
CONTAINER_NAME="container-name"
HOME_DIR_NAME="home-dir-name"
# ----------------- #

# 修改或补充 docker run 的 -v 参数，添加实际使用的路径映射。
docker run -itd \
    --name "$CONTAINER_NAME" \
    --network host \
    --ipc host \
    --user root \
    --privileged \
    --entrypoint /bin/bash \
    -v /etc/localtime:/etc/localtime:ro \
    -v /usr/lib64/liburma.so.0:/usr/lib64/liburma.so.0 \
    -v /usr/lib64/liburma_common.so.0:/usr/lib64/liburma_common.so.0 \
    -v /usr/lib64/libummu.so.1:/usr/lib64/libummu.so.1 \
    -v /usr/lib64/urma:/usr/lib64/urma \
    -v /usr/lib64/libnl-3.so.200:/usr/lib64/libnl-3.so.200 \
    -v /usr/lib64/libnl-genl-3.so.200:/usr/lib64/libnl-genl-3.so.200 \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
    -v /usr/local/dcmi:/usr/local/dcmi \
    -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json \
    -v /etc/cloud/topo:/etc/cloud/topo \
    -v /var/log/hinic:/var/log/hinic \
    -v /mnt:/mnt \
    -v /home/"$HOME_DIR_NAME":/home/"$HOME_DIR_NAME" \
    "$IMAGE"

echo "The container has started, execute the following command to enter:"
echo -e "\033[31mdocker exec -it $CONTAINER_NAME bash\033[0m"
```

进入容器，使用bash执行以下命令启动服务：

```bash
# 启动服务的脚本在代码仓的路径为：tools/deploy/hybrid/run_505_a5_ultra_low_tp8_mxfp4.sh，在实际工作目录中执行此脚本。
# MODEL_PATH传入开源模型路径。
export MODEL_PATH="/home/user/model_path"
export LOAD_FORMAT="auto"
bash /home/user/omniinfer/tools/deploy/hybrid/run_505_a5_ultra_low_tp8_mxfp4.sh
```

可在部署的机器上通过日志追踪服务拉起的进程。

```bash
tail -f <拉起脚本所在目录>/server.log
```

### 发请求测试

服务启动后，向服务端口（脚本默认为8888）发送测试请求：

> **注意**：请求 body 中的 `model` 为 `openPangu-2.1-Pro`（与脚本中 `--served-model-name` 一致）。

```bash
# 单机部署时，在部署节点执行以下命令；多机部署时，在 NODES[0] 节点执行以下命令；端口对应 PORT，默认为 8888。
curl -X POST http://127.0.0.1:8888/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "openPangu-2.1-Pro",
        "messages": [
            {
                "role": "user",
                "content": "Who are you?"
            }
        ],
        "max_tokens": 512,
        "temperature": 1,
        "top_p": 1.0,
        "top_k": -1,
        "stream": false
    }'
```

## 基于dummy权重

基于dummy权重拉起服务时，需要模型对应的config.json、configuration_openpangu_v2.py、tokenization_openpangu_v2.py、tokenizer.json、tokenizer_config.json等文件。

其中configuration_openpangu_v2.py、tokenization_openpangu_v2.py、tokenizer.json、tokenizer_config.json这4个文件可以复用[openpangu2.0开源权重](https://www.modelscope.cn/models/openpangu/openPangu-2.0-Pro-Int8/files)

config.json可以直接复制下面内容。

<details>
<summary>展开查看完整config.json</summary>

```json
{
  "architectures": ["OpenPanguV2ForCausalLM"],
  "attention_dropout": 0.0,
  "auto_map": {"AutoConfig": "configuration_openpangu_v2.OpenPanguV2Config"},
  "bos_token_id": 148899,
  "dsa_layers": [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 49],
  "eos_token_id": 148902,
  "first_k_dense_replace": 3,
  "hidden_act": "silu",
  "hidden_size": 5120,
  "index_head_dim": 128,
  "index_n_heads": 32,
  "index_topk": 2048,
  "intermediate_size": 16128,
  "max_position_embeddings": 524288,
  "kv_lora_rank": 512,
  "model_type": "openpangu_v2",
  "moe_intermediate_size": 1792,
  "n_routed_experts": 384,
  "n_shared_experts": 1,
  "norm_topk_prob": true,
  "num_attention_heads": 64,
  "num_experts_per_tok": 8,
  "num_hidden_layers": 50,
  "num_nextn_predict_layers": 1,
  "param_sink_number": 128,
  "param_sink_with_value": true,
  "q_lora_rank": 1536,
  "qk_nope_head_dim": 128,
  "qk_rope_head_dim": 64,
  "rms_norm_eps": 1e-05,
  "rope_theta": 6400000,
  "rope_interleaved": false,
  "routed_scaling_factor": 2.5,
  "router_enable_expert_bias": true,
  "sandwich_norm": true,
  "sliding_window_list": [512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 2048],
  "swa_layers": [1, 2, 4, 5, 7, 8, 10, 11, 13, 14, 16, 17, 19, 20, 22, 23, 25, 26, 28, 29, 31, 32, 34, 35, 37, 38, 40, 41, 43, 44, 46, 47, 50],
  "tie_word_embeddings": false,
  "dtype": "bfloat16",
  "transformers_version": "4.48.2",
  "use_cache": true,
  "v_head_dim": 128,
  "vocab_size": 151552,
  "use_mhc": true,
  "mhc_use_gamma": true,
  "mhc_recur_norm": 20,
  "mhc_num_stream": 4,
  "use_mome": true,
  "router_sliding_window": 3,
  "block_post_layernorm_idx": [0, 4, 9, 14, 19, 24, 29, 34, 39, 44],
  "indexer_types": ["full", "swa", "swa", "shared", "swa", "swa", "full", "swa", "swa", "shared", "swa", "swa", "full", "swa", "swa", "shared", "swa", "swa", "full", "swa", "swa", "shared", "swa", "swa", "full", "swa", "swa", "shared", "swa", "swa", "full", "swa", "swa", "shared", "swa", "swa", "full", "swa", "swa", "shared", "swa", "swa", "full", "swa", "swa", "shared", "swa", "swa", "full", "shared", "swa"],
  "quantization_config": {"quant_method": "w4a4_mxfp", "group_size": 32, "non_moe_quant_method": "mxfp8", "weight_dtype": "float4_e2m1fn_x2", "activation_dtype": "float4_e2m1fn_x2", "scale_dtype": "float8_e8m0fnu", "scale_storage_dtype": "uint8", "scale_producer": "torch_npu.npu_dynamic_mx_quant", "scale_alg": 0, "round_mode": "rint", "ignore": ["lm_head", "model.embed_tokens", "re:.*\\.bias$", "re:.*layernorm.*", "re:.*norm_gamma.*", "re:.*norm\\.weight$", "re:.*mhc_module.*", "re:.*self_attn\\.param_sink.*", "re:.*mlp\\.e_score_correction_bias.*", "re:.*attn_mhc_module\\.phi$", "re:.*mlp_mhc_module\\.phi$", "re:.*merge_mhc_module\\.phi$", "re:.*self_attn\\.o_conv$", "re:.*self_attn\\.qa_conv$", "re:.*self_attn\\.compresskv_conv$", "re:.*self_attn\\.q_a_proj$", "re:.*self_attn\\.kv_a_proj_with_mqa$", "re:.*self_attn\\.kv_b_proj$", "re:.*self_attn\\.indexer\\.wk$", "re:.*self_attn\\.indexer\\.weights_proj$", "re:.*mlp\\.gate$", "re:.*embed_tokens$", "re:.*shared_head\\.head$", "re:.*eh_proj$"], "routed_expert_rotation": {"type": "hadamard", "block_size": 32, "matrix_dtype": "bfloat16", "weight_normalization": "inverse_gram", "target": ["gate_proj", "up_proj", "down_proj"]}}
}
```

</details>

### 低时延高吞吐场景（tp1dp32）

仅需在控制节点（NODES[0]）的宿主机上执行以下命令，脚本将自动在各部署节点上创建或复用容器，并启动推理服务。

```bash
# 启动脚本在代码仓中的相对路径为 tools/deploy/hybrid/run_505_a5_multinode_dp32_mxfp4.sh。
# 根据实际部署环境，修改或补充脚本中 ensure_containers() 函数内 docker run 的 -v 参数，配置容器挂载路径。
# 在 NODES 中填写各部署节点的实际 IP，控制节点 NODES[0] 需配置到其余节点的 SSH 免密登录，默认使用 root 用户。
# 建议使用共享存储，确保各节点容器均可通过相同的绝对路径访问相同版本的启动脚本和模型文件。
# NETWORK_IFACE 指定通信网卡名称，如 enp39s0f3 或 bond0，可通过 ip -o -4 addr show 查询，各节点的通信网卡名称需保持一致。
# MODEL_PATH 指定包含上述 5 个文件的目录，IMAGE 指定容器镜像，CONTAINER 指定容器名称。
# 默认开启 Decode 对齐机制，所有 DP Rank 的待解码请求数均达到阈值后才开始解码。阈值默认为 CONCUR（默认值为 12），四机 32 卡场景下需满足每卡 12 并发，共 384 并发。
export NODES="127.0.0.1,127.0.0.2,127.0.0.3,127.0.0.4"
export NETWORK_IFACE="enp39s0f3"
export MODEL_PATH="/home/user/dummy_model_path"
export LOAD_FORMAT="dummy"
export IMAGE="image_path"
export CONTAINER="container_name"
# 启动推理服务
bash /home/user/omniinfer/tools/deploy/hybrid/run_505_a5_multinode_dp32_mxfp4.sh

# 查询各节点推理服务进程状态（可选）
bash /home/user/omniinfer/tools/deploy/hybrid/run_505_a5_multinode_dp32_mxfp4.sh status

# 等待推理服务就绪，每隔 10 秒检查一次服务健康状态，默认超时时间为30分钟（可选）
bash /home/user/omniinfer/tools/deploy/hybrid/run_505_a5_multinode_dp32_mxfp4.sh wait
```

可在部署的机器上通过日志追踪服务拉起的进度。

```bash
# LOG_ROOT 为日志根目录，默认为 <脚本所在目录>/server_505_<DP_SIZE>_<CONTAINER>。
# RUN_ID 为每次启动服务时自动生成的时间戳，可通过 cat <LOG_ROOT>/latest_run 获取最近一次启动的 RUN_ID。
# NODE_IP 为 NODES 中需要查看日志的节点 IP。
tail -f <LOG_ROOT>/<RUN_ID>/node_<NODE_IP>.log
```

在控制节点（NODES[0]）的宿主机上执行以下命令，停止所有部署节点上的推理服务。

```bash
# 请使用启动推理服务时相同路径下的脚本，并保持 NODES 和 CONTAINER 的配置一致。
export NODES="127.0.0.1,127.0.0.2,127.0.0.3,127.0.0.4"
export CONTAINER="container_name"
bash /home/user/omniinfer/tools/deploy/hybrid/run_505_a5_multinode_dp32_mxfp4.sh stop
```

> **注意**：
>
> - 上述命令仅停止各节点上的推理服务进程，不会停止或删除容器。
> - 重启或删除容器前，请先通过上述 `stop` 命令停止推理服务，避免残留的 PID 文件导致再次启动时误判服务已运行。
> - 如因异常退出导致 PID 文件残留，请在确认各节点推理服务进程均已退出后，删除对应的 PID 文件（`<LOG_ROOT>/node_<NODE_IP>.pid`），或更换容器名称后重新启动服务。
> - 如需修改容器挂载路径，请在修改启动脚本中的挂载配置后，将 `CONTAINER` 设置为新的容器名称，或删除各部署节点上的原容器，再重新启动推理服务。

### 极低时延场景（tp8dp1）

参照基于开源权重章节中创建容器的方式，在容器内使用bash执行以下命令启动推理服务：

```bash
# 启动服务的脚本在代码仓的路径为：tools/deploy/hybrid/run_505_a5_ultra_low_tp8_mxfp4.sh，在实际工作目录中执行此脚本。
# MODEL_PATH传入包含上述5个文件的路径。
export MODEL_PATH="/home/user/dummy_model_path"
export LOAD_FORMAT="dummy"
bash /home/user/omniinfer/tools/deploy/hybrid/run_505_a5_ultra_low_tp8_mxfp4.sh
```

可在部署的机器上通过日志追踪服务拉起的进度。

```bash
tail -f <拉起脚本所在目录>/server.log
```
