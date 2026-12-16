# Atomic Features

[简体中文](atomic_features.md) | English

The atomic features of cann-recipes-infer cover parallelism, execution optimization, quantization, cache management, speculative inference, and multimodal acceleration. This reference groups features by technical category and links to the corresponding model practices and design documents.

Refer to the linked technical documents and model deployment guides for supported models, hardware requirements, and configuration constraints.

## Categories

- [Parallelism and Partitioning](#category-1)
- [Execution and Pipeline Optimization](#category-2)
- [Quantization](#category-3)
- [Caches, Inputs, and Scheduling](#category-4)
- [Speculative Inference](#category-5)
- [Disaggregated Deployment and Communication](#category-6)
- [Memory and Offload](#category-7)
- [Attention, MoE, and Fused Operators](#category-8)
- [Multimodal and Generation Optimization](#category-9)

<a id="category-1"></a>

## 1. Parallelism and Partitioning

| Feature | Description | Technical documentation |
| --- | --- | --- |
| Attention TP | Tensor partitioning of Q/K/V and output projections in Qwen Dense | [Qwen Dense: Attention TP](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/qwen/en/qwen_dense_optimization.md#attention-tp-optimization) |
| MLP TP | Row and column partitioning of gate/up/down projections | [Qwen Dense: MLP TP](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/qwen/en/qwen_dense_optimization.md#mlp-tp-optimization) |
| MoE TP | Partitioning expert matrices in HunyuanImage | [HunyuanImage-3.0: MoE TP](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/hunyuan_image_3/en/hunyuan_image_3_optimization.md#moe-tp-optimization) |
| Embedding TP | Partitioning HSTU embedding tables and combining TP with DP | [HSTU: Embedding TP](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/recommendation/hstu/en/hstu_optimization.md#distributed-inference) |
| Partial TP for o_proj | Partitioning the K dimension of the Attention output projection | [LongCat-Flash: Partial TP for o_proj](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/longcat_flash/en/longcat_flash_optimization.md#o_proj-tensor-parallelism-k-axis-splitting) |
| LM Head TP | Partitioning the output head and integrating it with CP | [DeepSeek-V3.2-Exp: LM Head TP](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v3_2_exp/en/deepseek_v3.2_exp_inference_guide.md#prefill-parallel-strategy) |
| Data parallelism (DP) | Attention DP strategy and trade-offs for DeepSeek-R1 Prefill | [DeepSeek-R1: Data parallelism (DP)](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_r1/en/deepseek_r1_prefill_optimization.md#dp-data-parallelism-partitioning-strategy) |
| Expert parallelism (EP) | Distributing routed experts across devices, with communication and fused operators | [DeepSeek-R1: Expert parallelism (EP)](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_r1/en/deepseek_r1_decode_optimization.md#implementing-expert-parallel-ep-and-enabling-fused-operators-for-the-moe-module) |
| Context parallelism (CP) | Partitioning long-sequence Attention, exchanging KV data, and balancing workloads | [DeepSeek-V3.2-Exp: Context parallelism (CP)](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v3_2_exp/en/deepseek_v3.2_exp_inference_guide.md#prefill-parallel-strategy) |
| Hybrid SP-TP-SP partitioning | Converting between token partitioning and Attention head partitioning | [DeepSeek-R1: Hybrid SP-TP-SP partitioning](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_r1/en/deepseek_r1_prefill_optimization.md#sp-tp-sp-hybrid-partitioning-strategy) |
| Multi-request and multi-batch CP | Data layout, ownership, and execution handoff for multi-request CP | [DeepSeek-V4: Multi-request and multi-batch CP](../models/deepseek_v4/deepseek_v4_cp_multibatch_guide.md#cp-%E5%A4%9A%E8%AF%B7%E6%B1%82%E6%95%B4%E4%BD%93%E6%B5%81%E7%A8%8B) |
| Zigzag load balancing | Balancing causal Attention workloads through symmetric head-tail partitioning | [DeepSeek-V4: Prefill parallel strategy](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4/en/deepseek_v4_inference_guide.md#prefill-parallel-strategy) |
| Ulysses sequence parallelism | Converting between sequence and head dimensions in video Attention | [HunyuanVideo: Ulysses sequence parallelism](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/hunyuan_video/en/hunyuan_video_optimization.md#ulysses-sequence-parallelism-sp) |
| Ring Attention sequence parallelism | Sequence parallelism with blockwise KV exchange | [HunyuanVideo: Ring Attention sequence parallelism](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/hunyuan_video/en/hunyuan_video_optimization.md#ring-attention-sequence-parallelism-sp) |
| Ulysses Anything Attention | An extended unified sequence parallelism scheme for video models | [HunyuanVideo: Ulysses Anything Attention](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/hunyuan_video/en/hunyuan_video_optimization.md#ulysses-anything-attention) |
| CFG parallelism | Executing conditional and unconditional generation branches in parallel | [HunyuanImage-3.0: CFG parallelism](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/hunyuan_image_3/en/hunyuan_image_3_optimization.md#cfg-parallel-optimization) |
| VAE parallelism | Parallel optimization of image decoding | [HunyuanImage-3.0: VAE parallelism](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/hunyuan_image_3/en/hunyuan_image_3_optimization.md#vae-parallel-optimization) |

<a id="category-2"></a>

## 2. Execution and Pipeline Optimization

| Feature | Description | Technical documentation |
| --- | --- | --- |
| Graph mode | Enabling graph mode for LongCat-Flash | [LongCat-Flash: Graph mode](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/longcat_flash/en/longcat_flash_optimization.md#enabling-graph-mode) |
| npugraph_ex | Graph capture and execution in Kimi K3 | [Kimi K3: npugraph_ex](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/kimi_k3/en/kimi_k3_inference_guide.md#npugraph_ex-graph-mode) |
| Graph compilation cache | Reusing compilation results to reduce repeated compilation overhead | [LongCat-Flash: Graph compilation cache](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/longcat_flash/en/longcat_flash_optimization.md#enabling-graph-compilation-cache) |
| Multistream execution and core allocation | Concurrent scheduling and allocation of compute-core resources | [LongCat-Flash: Multistream execution and core allocation](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/longcat_flash/en/longcat_flash_optimization.md#multi-stream-parallelism-and-core-control) |
| Weight prefetching | Moving weights in advance during available execution windows | [LongCat-Flash: Weight prefetching](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/longcat_flash/en/longcat_flash_optimization.md#weight-prefetching) |
| SuperKernel | Optimizing the joint scheduling of multiple kernels within a model | [LongCat-Flash: SuperKernel](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/longcat_flash/en/longcat_flash_optimization.md#enabling-superkernel) |
| Microbatch compute-communication overlap | Splitting Prefill batches to pipeline computation and communication | [DeepSeek-R1: Microbatch compute-communication overlap](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_r1/en/deepseek_r1_prefill_optimization.md#micro-batch-optimization) |
| Multistream shared and routed MoE experts | Overlapping shared-expert computation with the routed branch | [DeepSeek-V4: Multistream shared and routed MoE experts](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4/en/deepseek_v4_inference_guide.md#moe-shared-routing-multi-stream-parallelism) |
| Multistream Attention | Overlapping independent computation paths within Attention | [DeepSeek-V4: Multistream Attention](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4/en/deepseek_v4_inference_guide.md#attention-multi-stream-parallelism) |
| Multistream Indexer input preparation | Preparing and scheduling Indexer inputs in Kimi K3.1 | [Kimi K3: Multistream Indexer input preparation](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/kimi_k3/en/kimi_k31_inference_guide.md#indexer-input-preparation-and-multi-stream-scheduling) |
| Ring Attention communication overlap | Overlapping Ring Attention communication in Wan2.2 | [Wan2.2-I2V: Ring Attention communication overlap](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/wan2_2_i2v/en/wan2.2-i2v_optimization.md#ring-attention-overlap) |
| weightNZ format | NPU-friendly weight layouts for matrix multiplication | [DeepSeek-R1: weightNZ format](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_r1/en/deepseek_r1_prefill_optimization.md#enabling-the-weightnz-format-for-matmul-operators) |
| Redundant computation elimination | Removing unnecessary operations such as casts and scaling | [HunyuanImage-3.0: Redundant computation elimination](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/hunyuan_image_3/en/hunyuan_image_3_optimization.md#eliminating-redundant-computation) |

<a id="category-3"></a>

## 3. Quantization

| Feature | Description | Technical documentation |
| --- | --- | --- |
| W8A8 INT8 | Weight and activation quantization in Qwen Dense | [Qwen Dense: W8A8 INT8](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/qwen/en/qwen_dense_optimization.md#w8a8-int8-quantization) |
| W8A8C8 / W4A8C8 | Precision choices for linear layers, MoE, and caches in DeepSeek-V3.2 | [DeepSeek-V3.2-Exp: W8A8C8 / W4A8C8](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v3_2_exp/en/deepseek_v3.2_exp_inference_guide.md#quantization-strategy) |
| W4A16 MoE | Low-bit expert computation in Kimi-K2-Thinking | [Kimi-K2-Thinking: W4A16 MoE](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/kimi_k2_thinking/en/kimi_k2_thinking_inference_guide.md#fused-kernels) |
| Hybrid INT8-INT4 quantization | Low-bit routed experts in DeepSeek-V4-Pro | [DeepSeek-V4: Hybrid INT8-INT4 quantization](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4/en/deepseek_v4_inference_guide.md#hybrid-int8-int4-recommended-for-the-deepseekv4-pro-model) |
| Hybrid FP8 / MXFP8 / MXFP4 quantization | Mixed-precision schemes for DeepSeek-V4 on Ascend 950 | [DeepSeek-V4: Hybrid FP8 / MXFP8 / MXFP4 quantization](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4/en/deepseek_v4_inference_guide.md#hybrid-mxfp8-mxfp4-recommended-for-the-deepseekv4-flashpro-models) |
| Hybrid HiF8 quantization | Combining HiF8, MXFP8, and MXFP4 in DeepSeek-V4 | [DeepSeek-V4: Hybrid HiF8 quantization](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4/en/deepseek_v4_inference_guide.md#hybrid-hif8-mxfp8-mxfp4-recommended-for-the-deepseekv4-flashpro-models) |
| MXFP8 Attention | Attention activation quantization and constraints in video models | [HunyuanVideo: MXFP8 Attention](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/hunyuan_video/en/hunyuan_video_optimization.md#mxfp8-quantized-attention) |
| MXFP8 A8W8 matrix quantization | Low-precision computation for video model linear layers | [HunyuanVideo: MXFP8 A8W8 matrix quantization](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/hunyuan_video/en/hunyuan_video_optimization.md#mxfp8-matrix-quantization-a8w8) |
| KV Cache / Indexer Cache quantization | C8 storage and computation boundaries in DeepSeek-V3.2 | [DeepSeek-V3.2-Exp: KV Cache / Indexer Cache quantization](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v3_2_exp/en/deepseek_v3.2_exp_inference_guide.md#quantization-strategy) |
| Mixed FP8 / FP4 KV Cache | Precision choices for compressed, index, and sliding-window caches in DeepSeek-V4.1 | [DeepSeek-V4.1: Mixed FP8 / FP4 KV Cache](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4_1/en/deepseek_v4.1_flash_cann_tech_report.md#compression-and-storage-structure) |

<a id="category-4"></a>

## 4. Caches, Inputs, and Scheduling

| Feature | Description | Technical documentation |
| --- | --- | --- |
| Fixed-size KV Cache | Static cache optimization in GPT-OSS | [GPT-OSS: Fixed-size KV Cache](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/gpt_oss/en/gpt_oss_optimization.md#fix-the-kv-cache-size) |
| Paged KV Cache management | Framework block pools, allocation, reclamation, and page tables | [Framework design: Paged KV Cache management](../design/kv_cache_design.md#2-%E4%B8%89%E5%B1%82%E7%BB%93%E6%9E%84%E8%AE%BE%E8%AE%A1) |
| Sliding-window cache | The framework's SlidingWindowManager mechanism | [Framework design: Sliding-window cache](../design/kv_cache_design.md#232-slidingwindowmanager) |
| Mamba state cache | The framework's MambaManager mechanism | [Framework design: Mamba state cache](../design/kv_cache_design.md#233-mambamanager) |
| Ring Cache | The framework's RingCacheManager mechanism | [Framework design: Ring Cache](../design/kv_cache_design.md#234-ringcachemanager) |
| Cross-layer KV / Index reuse | Model-specific sharing mechanisms in DeepSeek-V4.1 | [DeepSeek-V4.1: Cross-layer KV / Index reuse](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4_1/en/deepseek_v4.1_flash_cann_tech_report.md#hierarchical-structure-and-kv-cache-reuse) |
| Prefix Cache hit handling | Prefix reuse and sliding-window recomputation in DeepSeek-V4.1 deployments | [DeepSeek-V4.1: Prefix Cache hit handling](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4_1/en/deepseek_v4.1_flash_cann_tech_report.md#prefix-cache-hit) |
| Packed Sequence | Framework conventions for packing variable-length requests and handling inputs and outputs | [Framework design: Packed Sequence](../design/packed_sequence_design.md#1-%E4%B8%A4%E7%A7%8D%E8%BE%93%E5%85%A5%E5%B8%83%E5%B1%80) |
| TND / NTD layouts | Optimized layouts for variable-length inputs in DeepSeek-R1 | [DeepSeek-R1: TND / NTD layouts](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_r1/en/deepseek_r1_prefill_optimization.md#tnd-format-support) |
| Request and batch scheduling | Framework request queues, Prefill/Decode batches, and completion handling | [Framework design: Request and batch scheduling](../design/executor_design.md#35-scheduler) |
| Admission control and request retraction | Resource admission and retraction in the online PD scheduler | [Framework design: Admission control and request retraction](../design/online_inference_design.md#64-%E5%85%A5%E5%9C%BA%E6%8E%A7%E5%88%B6%E4%B8%8E-retraction) |
| Online weight partitioning | Integration points for partitioning weights during model loading | [User guide: Online weight partitioning](online_split_weight_guide.md#%E6%9D%83%E9%87%8D%E5%9C%A8%E7%BA%BF%E5%88%87%E5%88%86%E6%B5%81%E7%A8%8B%E6%80%BB%E8%A7%88) |

<a id="category-5"></a>

## 5. Speculative Inference

| Feature | Description | Technical documentation |
| --- | --- | --- |
| MTP | Using Multi-Token Prediction in DeepSeek-R1 | [DeepSeek-R1: MTP](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_r1/en/deepseek_r1_decode_optimization.md#supporting-multi-token-prediction-mtp) |
| DSpark blockwise speculative decoding | Draft block generation, batch verification, and rejection sampling in DeepSeek-V4 | [DeepSeek-V4: DSpark blockwise speculative decoding](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4/en/deepseek_v4_inference_guide.md#dspark) |
| ReplaySSM | Committing and rolling back recurrent states during speculative verification in Kimi K3 | [Kimi K3: ReplaySSM](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/kimi_k3/en/kimi_k3_inference_guide.md#decode-megakda-replayssm-and-snapshot-fallback) |
| Acceptance rate and length statistics | Definitions and calculation methods for framework MTP metrics | [Framework design: Acceptance rate and length statistics](../design/mtp_design.md#3-mtp-%E6%8C%87%E6%A0%87%E4%BB%8B%E7%BB%8D) |

<a id="category-6"></a>

## 6. Disaggregated Deployment and Communication

| Feature | Description | Technical documentation |
| --- | --- | --- |
| PD disaggregation | Framework Prefill/Decode disaggregation and request flow | [Framework design: PD disaggregation](../design/online_inference_design.md#27-%E7%AB%AF%E5%88%B0%E7%AB%AF%E8%AF%B7%E6%B1%82%E6%B5%81) |
| Cross-node KV Cache transfer | The framework's KVTransferManager data plane | [Framework design: Cross-node KV Cache transfer](../design/online_inference_design.md#5-%E6%95%B0%E6%8D%AE%E9%9D%A2kvtransfermanager) |
| Synchronous/asynchronous AFD | Attention/FFN disaggregation integrated with vLLM | [DeepSeek-V4: Synchronous and asynchronous AFD](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4/en/deepseek_v4_afd_guide.md#3-af-disaggregation-implementation) |
| Three-stage EPD disaggregation | Vision encoding, Prefill, and Decode deployment in DeepSeek-V4.1 | [DeepSeek-V4.1: Three-stage EPD disaggregation](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4_1/en/deepseek_v4.1_flash_cann_tech_report.md#three-stage-epd-separation) |
| AIV-based collective communication | Optimizing collective communication execution in DeepSeek-R1 | [DeepSeek-R1: AIV-based collective communication](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_r1/en/deepseek_r1_decode_optimization.md#enabling-aiv-expansion-for-collective-communication) |
| CCU AllReduce | Communication execution for ultra-low-latency TP in DeepSeek-V4.1 | [DeepSeek-V4.1: CCU AllReduce](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4_1/en/deepseek_v4.1_low_latency_tp_guide.md#ccu-expanded-allreduce) |
| Matmul-AllReduce fusion | Fusing matrix multiplication with communication in Qwen3.5 | [Qwen3.5: Matmul-AllReduce fusion](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/qwen3_5/en/qwen3_5_moe_optimization.md#fused-matmul-allreduce) |
| AllGather-MM / MM-ReduceScatter | Fusing communication with matrix computation in HunyuanImage | [HunyuanImage-3.0: AllGather-MM / MM-ReduceScatter](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/hunyuan_image_3/en/hunyuan_image_3_optimization.md#compute-communication-fusion) |
| Double-Routing | Token dispatch and restoration for DeepSeek-R1 EP | [DeepSeek-R1: Double-Routing](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_r1/en/deepseek_r1_prefill_optimization.md#moe-mixture-of-experts-deployment-strategy-optimization) |
| SHMEM / HIXL one-sided communication | Integrating SHMEM with HIXL and Mooncake | [DeepSeek-V4: SHMEM / HIXL one-sided communication](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4/en/deepseek_v4_shmem_guide.md#implementing-hixl-one-sided-communication-with-shmem-and-integrating-it-into-the-mooncake-community) |
| SHMEM Dispatch/Combine | SHMEM-based MoE communication | [DeepSeek-V4: SHMEM Dispatch/Combine](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4/en/deepseek_v4_shmem_guide.md#implementing-dispatchcombine-with-shmem-and-integrating-it-into-deepep) |

<a id="category-7"></a>

## 7. Memory and Offload

| Feature | Description | Technical documentation |
| --- | --- | --- |
| KV Cache Offload | Offloading the full KV cache to host memory in DeepSeek-V3.2 | [DeepSeek-V3.2-Exp: KV Cache Offload](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v3_2_exp/en/deepseek_v3.2_exp_inference_guide.md#kvcache-offload) |
| Shared Indexer Offload | Cross-layer planning reuse and cache management | [GLM-5.2: Shared Indexer Offload](../models/glm_5_2/glm_5_2_offload_guide.md#glm-52-%E5%85%B1%E4%BA%AB-indexer%E4%BB%8E%E9%80%90%E5%B1%82%E8%A7%84%E5%88%92%E5%88%B0%E9%80%90%E7%BB%84%E5%A4%8D%E7%94%A8) |
| AVSG Offload | Sparse KV Cache offload and device-side cache management | [GLM-5.2: AVSG Offload](../../models/glm_5_2/README.md#avsg-方案); [Performance evaluation: AVSG Offload](../models/glm_5_2/glm_5_2_avsg_offload_guide.md#双机-atlas-a3-评测) |
| KV offload and computation overlap | Asynchronous per-layer offload and pipelined execution in HSTU | [HSTU: KV offload and computation overlap](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/recommendation/hstu/en/hstu_optimization.md#kv-offload-parallelism) |
| CPU/NPU expert offload | Single-card integration of vLLM-Ascend and KTransformers | [DeepSeek-V4.1: CPU/NPU expert offload](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4_1/en/dsv41-flash-950-single-card.md#cpu-offloading-of-moe-experts) |
| Engram Host Offload | Keeping Engram tables in host memory for single-card deployment | [DeepSeek-V4.1: Engram Host Offload](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4_1/en/dsv41-flash-950-single-card.md#ddr-offload-of-the-engram) |
| CPU/NPU side-stream overlap | Pipelining data transfer and computation for single-card expert offload | [DeepSeek-V4.1: CPU/NPU side-stream overlap](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4_1/en/dsv41-flash-950-single-card.md#cpunpu-overlap-with-a-side-stream) |
| Dynamic hot experts | Select experts to keep on the NPU based on their activation frequency during prefill | [GLM-5.3-Flash single-card inference: Dynamic hot experts](../integration/sglang/glm53-flash-single-npu-moe-offload/glm53_flash_single_card_design.md#51-%E5%8A%A8%E6%80%81%E7%83%AD%E4%B8%93%E5%AE%B6--%E4%BD%9C%E7%94%A8%E4%BA%8E-1--h)<br>[DeepSeek-V4.1: Hot-expert calibrated swapping](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4_1/en/dsv41-flash-950-single-card.md#hot-expert-calibrated-swapping) |
| Streaming Prefill | Chunked Prefill processing in DeepSeek-V4.1 single-card offload | [DeepSeek-V4.1: Streaming Prefill](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4_1/en/dsv41-flash-950-single-card.md#streaming-prefill) |

<a id="category-8"></a>

## 8. Attention, MoE, and Fused Operators

| Feature | Description | Technical documentation |
| --- | --- | --- |
| MLA low-rank compression | Cache compression and fused implementations in DeepSeek-R1 | [DeepSeek-R1: MLA low-rank compression](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_r1/en/deepseek_r1_decode_optimization.md#mla-multi-head-latent-attention-low-rank-compression-optimization) |
| FlashAttention / FIA | Fused Attention optimization in Qwen Dense | [Qwen Dense: FlashAttention / FIA](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/qwen/en/qwen_dense_optimization.md#flashattention-fused-operator-optimization) |
| Sparse Attention and Lightning Indexer | Fused indexing and sparse computation in DeepSeek-V3.2 | [DeepSeek-V3.2-Exp: Sparse Attention and Lightning Indexer](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v3_2_exp/en/deepseek_v3.2_exp_inference_guide.md#fused-kernels) |
| Compressor / compressed Attention | Sparse and compressed Attention structures in DeepSeek-V4 | [DeepSeek-V4: Compressor / compressed Attention](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4/en/deepseek_v4_inference_guide.md#attention-sparsification-and-compression) |
| RMSNorm / AddRMSNorm | Fusing residual addition and normalization | [Qwen Dense: RMSNorm / AddRMSNorm](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/qwen/en/qwen_dense_optimization.md#residual-fusion-optimization) |
| RoPE fusion | Fused NPU implementation of rotary positional embeddings | [Qwen Dense: RoPE fusion](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/qwen/en/qwen_dense_optimization.md#rope-operator-optimization) |
| QKV / Gate-Up projection merging | Combining linear computations to reduce operator launches | [Qwen Dense: QKV / Gate-Up projection merging](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/qwen/en/qwen_dense_optimization.md#tensor-parallel-tp-optimization) |
| MoE GMM and Routing | Batched expert computation and routing optimization in GPT-OSS | [GPT-OSS: MoE GMM and Routing](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/gpt_oss/en/gpt_oss_optimization.md#enable-gmm-and-optimize-routing) |
| MegaMoE | Fusing MoE computation and communication in DeepSeek-V4.1 | [DeepSeek-V4.1: MegaMoE](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4_1/en/deepseek_v4.1_flash_cann_tech_report.md#megamoe-fused-operators) |
| ChunkGDR / Gated DeltaNet | Fused linear Attention optimization in Qwen3.5 | [Qwen3.5: ChunkGDR / Gated DeltaNet](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/qwen3_5/en/qwen3_5_moe_optimization.md#fused-chunk-gated-deltanet-operator) |
| FlashKDA / MegaKDA | Phase-specific fused KDA implementations in Kimi K3 | [Kimi K3: FlashKDA / MegaKDA](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/kimi_k3/en/kimi_k3_inference_guide.md#kda-fused-operators) |
| FlashKDA CP | KDA context parallelism in Kimi K3.1 | [Kimi K3: FlashKDA CP](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/kimi_k3/en/kimi_k31_inference_guide.md#flashkda-cp) |
| mHC fusion | HcPre/HcPost implementations in DeepSeek-V4 | [DeepSeek-V4: mHC fusion](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4/en/deepseek_v4_mHC_guide.md#hcpre-fused-operator-implementation) |
| Two-stage AttnRes fusion | Attention Residuals optimization in Kimi K3 | [Kimi K3: Two-stage AttnRes fusion](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/kimi_k3/en/kimi_k3_inference_guide.md#current-fused-implementation) |
| HSTU Paged Attention | The hstu_paged fused operator for recommendation models | [HSTU: HSTU Paged Attention](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/recommendation/hstu/en/hstu_optimization.md#npu-hstu-fused-operator) |
| Jagged data concatenation | Variable-length data concatenation in HSTU | [HSTU: Jagged data concatenation](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/recommendation/hstu/en/hstu_optimization.md#npu-concat_nd_jagged-operator) |

<a id="category-9"></a>

## 9. Multimodal and Generation Optimization

| Feature | Description | Technical documentation |
| --- | --- | --- |
| Multimodal encoding scheduling | Framework media encoding, request queues, and Prefill backfill | [Framework design: Multimodal encoding scheduling](../design/mm_encode_design.md#2-%E8%AF%B7%E6%B1%82%E5%A4%84%E7%90%86%E4%B8%8E%E8%B0%83%E5%BA%A6) |
| TeaCache | Reusing intermediate computation during diffusion | [HunyuanVideo: TeaCache](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/hunyuan_video/en/hunyuan_video_optimization.md#teacache) |
| FBCache | First Block Cache in video models | [HunyuanVideo: FBCache](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/hunyuan_video/en/hunyuan_video_optimization.md#fbcache) |
| TaylorSeer | Predict features from previous denoising steps to reduce repeated computation | [Wan2.2-I2V: TaylorSeer](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/wan2_2_i2v/en/wan2.2-i2v_optimization.md#taylorseer)<br>[HunyuanVideo: DiT cache configuration](../../models/hunyuan-video/README.md#dit-cache-说明) |
| TopK block-sparse Attention | Block-sparse computation in HunyuanVideo | [HunyuanVideo: TopK block-sparse Attention](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/hunyuan_video/en/hunyuan_video_optimization.md#topk) |
| SVG block-sparse Attention | The SVG sparsity scheme in HunyuanVideo | [HunyuanVideo: SVG block-sparse Attention](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/hunyuan_video/en/hunyuan_video_optimization.md#svg) |
| Block sparsity with sequence parallelism | Combining TopK/SVG with Ulysses/Ring | [HunyuanVideo: Block sparsity with sequence parallelism](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/hunyuan_video/en/hunyuan_video_optimization.md#topksvg--sequence-parallelism-joint-optimization) |
| 1×1 Conv2d optimization | Optimizing convolution computation in SANA-Video | [SANA-Video: 1×1 Conv2d optimization](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/sana_video/en/SANA-Video_optimization.md#11-conv2d-optimization) |
| Temporal Conv2d layout optimization | Reordering the H/W dimensions in SANA-Video | [SANA-Video: Temporal Conv2d layout optimization](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/sana_video/en/SANA-Video_optimization.md#temporal-conv2d-hw-axis-swap-optimization) |
