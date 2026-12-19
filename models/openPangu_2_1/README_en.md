The openPangu team has released inference optimizations for the openPangu V2 Pro model on Ascend 950, targeting time to first token (TTFT) and time per output token (TPOT). On a multi-turn agent dataset, openPangu achieved a prefix cache hit rate of 93.74% and an average TTFT of 341.56 ms. For a single request, TPOT was approximately 2.03 ms, or about 493 tokens/s. With multiple requests, TPOT was approximately 4.38 ms, with generation throughput of about 2,740 tokens/s per NPU. For details, see the [source code](https://gitcode.com/openpangu/openPangu-inference-system/tree/openPangu_2.1_Pro_A5) and [openPangu Inference Optimization on Ascend 950](https://atomgit.com/cann/cann-recipes-docs/blob/master/infer/llm/openPangu/zh/openpangu_ascend950_inference_tech_report.md).

# Deployment Environment

On Ascend950DT (A5), openPangu-2.1-Pro with W4A4 weights can run in a **hybrid deployment with colocated prefill and decode (PD)**.

## Model and Deployment Configurations

<table>
  <thead>
    <tr>
      <th>Model Size</th>
      <th>Model Name</th>
      <th>Deployment Script</th>
      <th>Typical Configuration</th>
      <th>Use Case</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="2">505B</td>
      <td rowspan="2">openPangu-2.1-Pro</td>
      <td><code>tools/deploy/hybrid/run_505_a5_multinode_dp32_mxfp4.sh</code></td>
      <td>TP1/DP32 (four A5 nodes)</td>
      <td>Low latency and high throughput</td>
    </tr>
    <tr>
      <td><code>tools/deploy/hybrid/run_505_a5_ultra_low_tp8_mxfp4.sh</code></td>
      <td>TP8/DP1 (one A5 node)</td>
      <td>Ultra-low latency</td>
    </tr>
  </tbody>
</table>

## Container Image

Pull the corresponding image for your machine.

```bash
docker pull swr.cn-east-4.myhuaweicloud.com/omni-ci/omniinfer-a5-arm:release_openPangu2.1-Infer-1.0-202612111727-vllm
```

## Inference Dependencies

The container image comes with the following dependencies preinstalled.

* `omni_infer`, Version `0.5.0`
* `vllm`, Version `0.25.1+empty`
* `tiktoken`, Version `0.14.0`
* `tokenizers`, Version `0.23.3`
* `torch`, Version `2.12.0`
* `torch-npu`, Version `2.12.0.post3.dev20261112`
* `transformers`, Version `5.27.0`
* `Python`, Version `3.11.12`

# Launching the Inference Service in Hybrid Mode

> **Note**: Before starting the inference service, ensure that all eight NPUs (IDs 0–7) on each participating server are idle and have no running processes. Use `npu-smi info` to check NPU usage.

## Using Open-Source Weights

### Starting the Inference Service

#### Low Latency and High Throughput (TP1/DP32)

Run the following commands once in the host shell on the head node (`NODES[0]`). The script creates or reuses a container on each deployment node and starts the inference service.

```bash
# The launch script is at tools/deploy/hybrid/run_505_a5_multinode_dp32_mxfp4.sh relative to the repository root.
# In ensure_containers(), add or update the docker run -v options to mount the paths required for your deployment.
# Replace the example addresses in NODES with the IP addresses of your deployment nodes.
# Configure passwordless SSH from the head node (NODES[0]) to all other nodes. The default SSH user is root.
# We recommend shared storage. Each container must be able to access the same versions of the launch script and model files at the same absolute paths.
# Set NETWORK_IFACE to the same network interface name on every node, such as enp39s0f3 or bond0.
# Run ip -o -4 addr show on each node to check the interface names.
# Set MODEL_PATH to the directory containing the complete open-source model weights, IMAGE to the container image, and CONTAINER to the container name.
# By default, decoding starts only when every DP rank has enough requests ready to decode.
# The threshold defaults to CONCUR (12). With 32 NPUs across four nodes, this requires 12 ready requests per NPU, or 384 in total.
export NODES="127.0.0.1,127.0.0.2,127.0.0.3,127.0.0.4"
export NETWORK_IFACE="enp39s0f3"
export MODEL_PATH="/home/user/model_path"
export LOAD_FORMAT="auto"
export IMAGE="image_path"
export CONTAINER="container_name"
# Start the inference service in the background.
bash /home/user/omniinfer/tools/deploy/hybrid/run_505_a5_multinode_dp32_mxfp4.sh

# Check the status of the inference service process on each node (optional).
bash /home/user/omniinfer/tools/deploy/hybrid/run_505_a5_multinode_dp32_mxfp4.sh status

# Wait for the service to become ready (optional).
# The script checks /health on the head node about every 10 seconds. The default timeout is 30 minutes.
bash /home/user/omniinfer/tools/deploy/hybrid/run_505_a5_multinode_dp32_mxfp4.sh wait
```

On a deployment node, follow the log to monitor service startup.

```bash
# LOG_ROOT is the root directory for logs. It defaults to <script-dir>/server_505_<DP_SIZE>_<CONTAINER>.
# RUN_ID is a timestamp generated automatically each time the service starts. Run cat <LOG_ROOT>/latest_run to get the latest RUN_ID.
# NODE_IP is the IP address of the node in NODES whose log you want to view.
tail -f <LOG_ROOT>/<RUN_ID>/node_<NODE_IP>.log
```

To stop the inference service on all deployment nodes, run the following commands in the host shell on the head node (`NODES[0]`).

```bash
# Use the same script path, NODES, and CONTAINER you used to start the service.
export NODES="127.0.0.1,127.0.0.2,127.0.0.3,127.0.0.4"
export CONTAINER="container_name"
bash /home/user/omniinfer/tools/deploy/hybrid/run_505_a5_multinode_dp32_mxfp4.sh stop
```

> **Note**
>
> - The `stop` command stops the inference service processes on all nodes. It leaves the containers running.
> - Run `stop` before restarting or removing containers. If a stale PID file remains and the system reuses that PID, the script may incorrectly report that the service is already running.
> - If the service exits unexpectedly and leaves PID files behind, first confirm that all inference service processes have exited on every node. Then delete the stale PID files (`<LOG_ROOT>/node_<NODE_IP>.pid`) or set `CONTAINER` to a new name before restarting the service.
> - To change the container mounts, update the mount options in the launch script. Then set `CONTAINER` to a new name or remove the original container from each deployment node before restarting the inference service.

#### Ultra-Low Latency (TP8/DP1)

Create a container from the image.

```bash
#!/bin/bash
set -e

# --- Update the following three variables --- #
IMAGE="docker-image-path"
CONTAINER_NAME="container-name"
HOME_DIR_NAME="home-dir-name"
# ----------------- #

# Update or add docker run -v options for your host-to-container mounts.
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

Enter the container and run the following command in Bash to start the inference service.

```bash
# The launch script is located at tools/deploy/hybrid/run_505_a5_ultra_low_tp8_mxfp4.sh in the source repository. Run it from your working directory.
# Set MODEL_PATH to the open-source model directory.
export MODEL_PATH="/home/user/model_path"
export LOAD_FORMAT="auto"
bash /home/user/omniinfer/tools/deploy/hybrid/run_505_a5_ultra_low_tp8_mxfp4.sh
```

On a deployment node, follow the log to monitor service startup.

```bash
tail -f <script-dir>/server.log
```

### Sending a Test Request

After the service starts, send a test request to its port. The scripts default to port `8888`.

> **Note**
> Set `model` in the request body to `openPangu-2.1-Pro`, matching the script's `--served-model-name` value.

```bash
# For a single-node deployment, run this command on the deployment node.
# For a multi-node deployment, run it on the head node (NODES[0]).
# Use the port specified by PORT (default: 8888).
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

## Using Dummy Weights

For dummy-weight deployment, place `config.json`, `configuration_openpangu_v2.py`, `tokenization_openpangu_v2.py`, `tokenizer.json`, and `tokenizer_config.json` in the model directory.

You can reuse the four files other than `config.json` from [openPangu-2.0-Pro-Int8 on ModelScope](https://www.modelscope.cn/models/openpangu/openPangu-2.0-Pro-Int8/files).

Copy the following configuration into `config.json`.

<details>
<summary>Expand to view the full config.json</summary>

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

### Low Latency and High Throughput (TP1/DP32)

Run the following commands once in the host shell on the head node (`NODES[0]`). The script creates or reuses a container on each deployment node and starts the inference service.

```bash
# The launch script is at tools/deploy/hybrid/run_505_a5_multinode_dp32_mxfp4.sh relative to the repository root.
# In ensure_containers(), add or update the docker run -v options to mount the paths required for your deployment.
# Replace the example addresses in NODES with the IP addresses of your deployment nodes.
# Configure passwordless SSH from the head node (NODES[0]) to all other nodes. The default SSH user is root.
# We recommend shared storage. Each container must be able to access the same versions of the launch script and model files at the same absolute paths.
# Set NETWORK_IFACE to the same network interface name on every node, such as enp39s0f3 or bond0.
# Run ip -o -4 addr show on each node to check the interface names.
# Set MODEL_PATH to the directory containing the five files listed above, IMAGE to the container image, and CONTAINER to the container name.
# By default, decoding starts only when every DP rank has enough requests ready to decode.
# The threshold defaults to CONCUR (12). With 32 NPUs across four nodes, this requires 12 ready requests per NPU, or 384 in total.
export NODES="127.0.0.1,127.0.0.2,127.0.0.3,127.0.0.4"
export NETWORK_IFACE="enp39s0f3"
export MODEL_PATH="/home/user/dummy_model_path"
export LOAD_FORMAT="dummy"
export IMAGE="image_path"
export CONTAINER="container_name"
# Start the inference service in the background.
bash /home/user/omniinfer/tools/deploy/hybrid/run_505_a5_multinode_dp32_mxfp4.sh

# Check the status of the inference service process on each node (optional).
bash /home/user/omniinfer/tools/deploy/hybrid/run_505_a5_multinode_dp32_mxfp4.sh status

# Wait for the service to become ready (optional).
# The script checks /health on the head node about every 10 seconds. The default timeout is 30 minutes.
bash /home/user/omniinfer/tools/deploy/hybrid/run_505_a5_multinode_dp32_mxfp4.sh wait
```

On a deployment node, follow the log to monitor service startup.

```bash
# LOG_ROOT is the root directory for logs. It defaults to <script-dir>/server_505_<DP_SIZE>_<CONTAINER>.
# RUN_ID is a timestamp generated automatically each time the service starts. Run cat <LOG_ROOT>/latest_run to get the latest RUN_ID.
# NODE_IP is the IP address of the node in NODES whose log you want to view.
tail -f <LOG_ROOT>/<RUN_ID>/node_<NODE_IP>.log
```

To stop the inference service on all deployment nodes, run the following commands in the host shell on the head node (`NODES[0]`).

```bash
# Use the same script path, NODES, and CONTAINER you used to start the service.
export NODES="127.0.0.1,127.0.0.2,127.0.0.3,127.0.0.4"
export CONTAINER="container_name"
bash /home/user/omniinfer/tools/deploy/hybrid/run_505_a5_multinode_dp32_mxfp4.sh stop
```

> **Note**
>
> - The `stop` command stops the inference service processes on all nodes. It leaves the containers running.
> - Run `stop` before restarting or removing containers. If a stale PID file remains and the system reuses that PID, the script may incorrectly report that the service is already running.
> - If the service exits unexpectedly and leaves PID files behind, first confirm that all inference service processes have exited on every node. Then delete the stale PID files (`<LOG_ROOT>/node_<NODE_IP>.pid`) or set `CONTAINER` to a new name before restarting the service.
> - To change the container mounts, update the mount options in the launch script. Then set `CONTAINER` to a new name or remove the original container from each deployment node before restarting the inference service.

### Ultra-Low Latency (TP8/DP1)

Create the container as described in Using Open-Source Weights. Then run the following command in Bash inside the container to start the inference service.

```bash
# The launch script is located at tools/deploy/hybrid/run_505_a5_ultra_low_tp8_mxfp4.sh in the source repository. Run it from your working directory.
# Set MODEL_PATH to the directory containing the five files above.
export MODEL_PATH="/home/user/dummy_model_path"
export LOAD_FORMAT="dummy"
bash /home/user/omniinfer/tools/deploy/hybrid/run_505_a5_ultra_low_tp8_mxfp4.sh
```

On the deployment node, follow the log to track service startup progress.

```bash
tail -f <script-dir>/server.log
```
