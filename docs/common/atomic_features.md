# 原子特性

简体中文 | [English](atomic_features_en.md)

cann-recipes-infer 的原子特性涵盖并行切分、执行优化、量化、缓存管理、投机推理及多模态加速。本文按技术类别列出特性说明及对应的模型实践和设计文档。

各特性的适用模型、硬件要求和配置约束见对应技术文档及模型部署说明。

## 分类导航

- [并行与切分](#category-1)
- [执行与流水优化](#category-2)
- [量化](#category-3)
- [缓存、输入与调度](#category-4)
- [投机推理](#category-5)
- [分离部署与通信](#category-6)
- [内存与卸载](#category-7)
- [Attention、MoE 与融合算子](#category-8)
- [多模态与生成优化](#category-9)

<a id="category-1"></a>

## 1. 并行与切分

| 特性 | 功能说明 | 技术文档 |
| --- | --- | --- |
| Attention TP 切分 | Qwen Dense 的 Q/K/V 与输出投影张量切分 | [Qwen Dense · Attention TP优化](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/qwen/zh/qwen_dense_optimization.md#attention-tp%E4%BC%98%E5%8C%96) |
| MLP TP 切分 | gate/up/down 投影的行列切分 | [Qwen Dense · MLP TP优化](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/qwen/zh/qwen_dense_optimization.md#mlp-tp%E4%BC%98%E5%8C%96) |
| MoE TP 切分 | HunyuanImage 的专家内部矩阵切分 | [HunyuanImage-3.0 · MoE TP优化](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/hunyuan_image_3/zh/hunyuan_image_3_optimization.md#moe-tp%E4%BC%98%E5%8C%96) |
| Embedding TP | HSTU 的 Embedding 表切分及 DP 组合 | [HSTU · 分布式推理](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/recommendation/hstu/zh/hstu_optimization.md#%E5%88%86%E5%B8%83%E5%BC%8F%E6%8E%A8%E7%90%86) |
| o_proj 局部 TP | Attention 输出投影 K 轴切分 | [LongCat-Flash · o_proj Tensor Parallelism K轴切分](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/longcat_flash/zh/longcat_flash_optimization.md#o_proj-tensor-parallelism-k%E8%BD%B4%E5%88%87%E5%88%86) |
| LM Head TP | 输出头切分及与 CP 的衔接 | [DeepSeek-V3.2-Exp · Prefill并行策略](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v3_2_exp/zh/deepseek_v3.2_exp_inference_guide.md#prefill%E5%B9%B6%E8%A1%8C%E7%AD%96%E7%95%A5) |
| DP 数据并行 | DeepSeek-R1 Prefill 的 Attention DP 策略与取舍 | [DeepSeek-R1 · DP (Data Parallelism)切分策略](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_r1/zh/deepseek_r1_prefill_optimization.md#dp-data-parallelism%E5%88%87%E5%88%86%E7%AD%96%E7%95%A5) |
| EP 专家并行 | 路由专家分布、多卡通信与融合算子 | [DeepSeek-R1 · MoE模块实现Expert Parallel (EP)及使能融合算子](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_r1/zh/deepseek_r1_decode_optimization.md#moe%E6%A8%A1%E5%9D%97%E5%AE%9E%E7%8E%B0expert-parallel-ep%E5%8F%8A%E4%BD%BF%E8%83%BD%E8%9E%8D%E5%90%88%E7%AE%97%E5%AD%90) |
| CP 上下文并行 | 长序列 Attention 切分、KV 交换与负载均衡 | [DeepSeek-V3.2-Exp · Prefill并行策略](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v3_2_exp/zh/deepseek_v3.2_exp_inference_guide.md#prefill%E5%B9%B6%E8%A1%8C%E7%AD%96%E7%95%A5) |
| SP-TP-SP 混合切分 | token 切分与 Attention head 切分之间的转换 | [DeepSeek-R1 · SP-TP-SP混合切分策略](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_r1/zh/deepseek_r1_prefill_optimization.md#sp-tp-sp%E6%B7%B7%E5%90%88%E5%88%87%E5%88%86%E7%AD%96%E7%95%A5) |
| CP 多请求/多 Batch | 多请求 CP 的数据布局、Owner 与执行交接 | [DeepSeek-V4 · CP 多请求整体流程](../models/deepseek_v4/deepseek_v4_cp_multibatch_guide.md#cp-%E5%A4%9A%E8%AF%B7%E6%B1%82%E6%95%B4%E4%BD%93%E6%B5%81%E7%A8%8B) |
| Zigzag 负载均衡 | 头尾对称切分，平衡因果 Attention 计算量 | [DeepSeek-V4 · Prefill 并行策略](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4/zh/deepseek_v4_inference_guide.md#prefill%E5%B9%B6%E8%A1%8C%E7%AD%96%E7%95%A5) |
| Ulysses 序列并行 | 视频 Attention 的序列与 head 维度转换 | [HunyuanVideo · Ulysses Sequence Parallelism (SP)](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/hunyuan_video/zh/hunyuan_video_optimization.md#ulysses-sequence-parallelism-sp) |
| Ring Attention 序列并行 | 分块交换 KV 的序列并行 | [HunyuanVideo · Ring Attention Sequence Parallelism (SP)](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/hunyuan_video/zh/hunyuan_video_optimization.md#ring-attention-sequence-parallelism-sp) |
| Ulysses Anything Attention | 视频模型中统一序列并行的扩展方案 | [HunyuanVideo · Ulysses Anything Attention](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/hunyuan_video/zh/hunyuan_video_optimization.md#ulysses-anything-attention) |
| CFG 并行 | 条件与无条件生成分支的并行执行 | [HunyuanImage-3.0 · CFG并行优化](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/hunyuan_image_3/zh/hunyuan_image_3_optimization.md#cfg%E5%B9%B6%E8%A1%8C%E4%BC%98%E5%8C%96) |
| VAE 并行 | 图像解码阶段的并行优化 | [HunyuanImage-3.0 · VAE并行优化](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/hunyuan_image_3/zh/hunyuan_image_3_optimization.md#vae%E5%B9%B6%E8%A1%8C%E4%BC%98%E5%8C%96) |

<a id="category-2"></a>

## 2. 执行与流水优化

| 特性 | 功能说明 | 技术文档 |
| --- | --- | --- |
| 图模式 | LongCat-Flash 的图模式使能实践 | [LongCat-Flash · 使能图模式](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/longcat_flash/zh/longcat_flash_optimization.md#%E4%BD%BF%E8%83%BD%E5%9B%BE%E6%A8%A1%E5%BC%8F) |
| npugraph_ex | Kimi K3 的图捕获与执行实践 | [Kimi K3 · npugraph_ex 图模式](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/kimi_k3/zh/kimi_k3_inference_guide.md#npugraph_ex-%E5%9B%BE%E6%A8%A1%E5%BC%8F) |
| 图编译缓存 | 复用编译结果，减少重复编译开销 | [LongCat-Flash · 使能图编译缓存](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/longcat_flash/zh/longcat_flash_optimization.md#%E4%BD%BF%E8%83%BD%E5%9B%BE%E7%BC%96%E8%AF%91%E7%BC%93%E5%AD%98) |
| 多流并行与控核 | 并发编排与计算核资源分配 | [LongCat-Flash · 多流并行与控核](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/longcat_flash/zh/longcat_flash_optimization.md#%E5%A4%9A%E6%B5%81%E5%B9%B6%E8%A1%8C%E4%B8%8E%E6%8E%A7%E6%A0%B8) |
| 权重预取 | 利用执行窗口提前搬运权重 | [LongCat-Flash · 权重预取](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/longcat_flash/zh/longcat_flash_optimization.md#%E6%9D%83%E9%87%8D%E9%A2%84%E5%8F%96) |
| SuperKernel | 模型内多个 Kernel 的整体调度优化 | [LongCat-Flash · 使能SuperKernel](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/longcat_flash/zh/longcat_flash_optimization.md#%E4%BD%BF%E8%83%BDsuperkernel) |
| micro-batch 通算重叠 | 拆分 Prefill 批次，构造计算与通信流水 | [DeepSeek-R1 · micro-batch优化](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_r1/zh/deepseek_r1_prefill_optimization.md#micro-batch%E4%BC%98%E5%8C%96) |
| MoE 共享/路由专家多流 | 重叠执行共享专家与路由分支 | [DeepSeek-V4 · MoE共享路由多流并行](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4/zh/deepseek_v4_inference_guide.md#moe%E5%85%B1%E4%BA%AB%E8%B7%AF%E7%94%B1%E5%A4%9A%E6%B5%81%E5%B9%B6%E8%A1%8C) |
| Attention 多流 | Attention 内独立计算路径重叠 | [DeepSeek-V4 · Attention多流并行](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4/zh/deepseek_v4_inference_guide.md#attention%E5%A4%9A%E6%B5%81%E5%B9%B6%E8%A1%8C) |
| Indexer 输入准备多流 | Kimi K3.1 的索引输入准备与编排 | [Kimi K3 · Indexer 输入准备与多流编排](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/kimi_k3/zh/kimi_k31_inference_guide.md#indexer-%E8%BE%93%E5%85%A5%E5%87%86%E5%A4%87%E4%B8%8E%E5%A4%9A%E6%B5%81%E7%BC%96%E6%8E%92) |
| Ring Attention 通信重叠 | Wan2.2 的 Ring Attention overlap 实践 | [Wan2.2-I2V · Ring Attention Overlap](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/wan2_2_i2v/zh/wan2.2-i2v_optimization.md#ring-attention-overlap) |
| weightNZ 格式 | Matmul 权重的 NPU 亲和布局 | [DeepSeek-R1 · Matmul类算子使能weightNZ格式](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_r1/zh/deepseek_r1_prefill_optimization.md#matmul%E7%B1%BB%E7%AE%97%E5%AD%90%E4%BD%BF%E8%83%BDweightnz%E6%A0%BC%E5%BC%8F) |
| 冗余计算消除 | 消除不必要的 cast、scale 等计算 | [HunyuanImage-3.0 · 消除冗余计算](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/hunyuan_image_3/zh/hunyuan_image_3_optimization.md#%E6%B6%88%E9%99%A4%E5%86%97%E4%BD%99%E8%AE%A1%E7%AE%97) |

<a id="category-3"></a>

## 3. 量化

| 特性 | 功能说明 | 技术文档 |
| --- | --- | --- |
| W8A8 INT8 | Qwen Dense 权重与激活量化 | [Qwen Dense · W8A8 INT8 量化](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/qwen/zh/qwen_dense_optimization.md#w8a8-int8-%E9%87%8F%E5%8C%96) |
| W8A8C8 / W4A8C8 | DeepSeek-V3.2 的线性层、MoE 与缓存精度划分 | [DeepSeek-V3.2-Exp · 量化策略](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v3_2_exp/zh/deepseek_v3.2_exp_inference_guide.md#%E9%87%8F%E5%8C%96%E7%AD%96%E7%95%A5) |
| W4A16 MoE | Kimi-K2-Thinking 的低比特专家计算 | [Kimi-K2-Thinking · 融合Kernel](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/kimi_k2_thinking/zh/kimi_k2_thinking_inference_guide.md#%E8%9E%8D%E5%90%88kernel) |
| INT8-INT4 混合量化 | DeepSeek-V4-Pro 路由专家的低比特方案 | [DeepSeek-V4 · Hybrid INT8-INT4 (推荐DeepSeekV4-Pro模型使用)](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4/zh/deepseek_v4_inference_guide.md#hybrid-int8-int4-%E6%8E%A8%E8%8D%90deepseekv4-pro%E6%A8%A1%E5%9E%8B%E4%BD%BF%E7%94%A8) |
| FP8 / MXFP8 / MXFP4 混合量化 | DeepSeek-V4 在 950 上的混合精度方案 | [DeepSeek-V4 · Hybrid MXFP8-MXFP4 (推荐DeepSeekV4-Flash/Pro模型使用)](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4/zh/deepseek_v4_inference_guide.md#hybrid-mxfp8-mxfp4-%E6%8E%A8%E8%8D%90deepseekv4-flashpro%E6%A8%A1%E5%9E%8B%E4%BD%BF%E7%94%A8) |
| HiF8 混合量化 | DeepSeek-V4 的 HiF8/MXFP8/MXFP4 组合 | [DeepSeek-V4 · Hybrid HiF8-MXFP8-MXFP4 (推荐DeepSeekV4-Flash/Pro模型使用)](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4/zh/deepseek_v4_inference_guide.md#hybrid-hif8-mxfp8-mxfp4-%E6%8E%A8%E8%8D%90deepseekv4-flashpro%E6%A8%A1%E5%9E%8B%E4%BD%BF%E7%94%A8) |
| MXFP8 Attention | 视频模型 Attention 激活量化及约束 | [HunyuanVideo · MXFP8 量化注意力](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/hunyuan_video/zh/hunyuan_video_optimization.md#mxfp8-%E9%87%8F%E5%8C%96%E6%B3%A8%E6%84%8F%E5%8A%9B) |
| MXFP8 A8W8 矩阵量化 | 视频模型线性层的低精度计算 | [HunyuanVideo · MXFP8 矩阵量化 (A8W8)](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/hunyuan_video/zh/hunyuan_video_optimization.md#mxfp8-%E7%9F%A9%E9%98%B5%E9%87%8F%E5%8C%96-a8w8) |
| KV Cache / Indexer Cache 量化 | DeepSeek-V3.2 的 C8 存储与计算边界 | [DeepSeek-V3.2-Exp · 量化策略](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v3_2_exp/zh/deepseek_v3.2_exp_inference_guide.md#%E9%87%8F%E5%8C%96%E7%AD%96%E7%95%A5) |
| FP8 / FP4 混合 KV Cache | DeepSeek-V4.1 的压缩、索引与滑窗缓存精度 | [DeepSeek-V4.1 · 压缩与存储结构](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4_1/zh/deepseek_v4.1_flash_cann_tech_report.md#%E5%8E%8B%E7%BC%A9%E4%B8%8E%E5%AD%98%E5%82%A8%E7%BB%93%E6%9E%84) |

<a id="category-4"></a>

## 4. 缓存、输入与调度

| 特性 | 功能说明 | 技术文档 |
| --- | --- | --- |
| 固定 KV Cache | GPT-OSS 的静态缓存优化 | [GPT-OSS · 固定KV Cache大小](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/gpt_oss/zh/gpt_oss_optimization.md#%E5%9B%BA%E5%AE%9Akv-cache%E5%A4%A7%E5%B0%8F) |
| 分页 KV Cache 管理 | 框架块池、分配、回收及页表管理 | [框架设计 · 2. 三层结构设计](../design/kv_cache_design.md#2-%E4%B8%89%E5%B1%82%E7%BB%93%E6%9E%84%E8%AE%BE%E8%AE%A1) |
| 滑窗缓存 | 框架 SlidingWindowManager 管理机制 | [框架设计 · 2.3.2 SlidingWindowManager](../design/kv_cache_design.md#232-slidingwindowmanager) |
| Mamba 状态缓存 | 框架 MambaManager 管理机制 | [框架设计 · 2.3.3 MambaManager](../design/kv_cache_design.md#233-mambamanager) |
| Ring Cache | 框架 RingCacheManager 管理机制 | [框架设计 · 2.3.4 RingCacheManager](../design/kv_cache_design.md#234-ringcachemanager) |
| 跨层 KV / Index 复用 | DeepSeek-V4.1 的模型专用共享机制 | [DeepSeek-V4.1 · 分层结构与 KV Cache 复用](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4_1/zh/deepseek_v4.1_flash_cann_tech_report.md#%E5%88%86%E5%B1%82%E7%BB%93%E6%9E%84%E4%B8%8E-kv-cache-%E5%A4%8D%E7%94%A8) |
| Prefix Cache 命中处理 | DeepSeek-V4.1 部署方案中的前缀缓存复用与滑窗补算 | [DeepSeek-V4.1 · Prefix Cache 命中](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4_1/zh/deepseek_v4.1_flash_cann_tech_report.md#prefix-cache-%E5%91%BD%E4%B8%AD) |
| Packed Sequence | 框架不等长请求打包、输入与输出约定 | [框架设计 · 1. 两种输入布局](../design/packed_sequence_design.md#1-%E4%B8%A4%E7%A7%8D%E8%BE%93%E5%85%A5%E5%B8%83%E5%B1%80) |
| TND / NTD 布局 | DeepSeek-R1 对不等长输入的数据布局优化 | [DeepSeek-R1 · TND格式支持](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_r1/zh/deepseek_r1_prefill_optimization.md#tnd%E6%A0%BC%E5%BC%8F%E6%94%AF%E6%8C%81) |
| 请求与批次调度 | 框架请求队列、Prefill/Decode 批次及完成回收 | [框架设计 · 3.5 Scheduler](../design/executor_design.md#35-scheduler) |
| 准入控制与请求回退 | 在线 PD 调度器中的资源准入和 retraction | [框架设计 · 6.4 入场控制与 retraction](../design/online_inference_design.md#64-%E5%85%A5%E5%9C%BA%E6%8E%A7%E5%88%B6%E4%B8%8E-retraction) |
| 权重在线切分 | 模型加载阶段完成权重切分的适配入口 | [使用指南 · 权重在线切分流程总览](online_split_weight_guide.md#%E6%9D%83%E9%87%8D%E5%9C%A8%E7%BA%BF%E5%88%87%E5%88%86%E6%B5%81%E7%A8%8B%E6%80%BB%E8%A7%88) |

<a id="category-5"></a>

## 5. 投机推理

| 特性 | 功能说明 | 技术文档 |
| --- | --- | --- |
| MTP | DeepSeek-R1 的 Multi-Token Prediction 使用入口 | [DeepSeek-R1 · 支持Multi-Token Prediction (MTP)](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_r1/zh/deepseek_r1_decode_optimization.md#%E6%94%AF%E6%8C%81multi-token-prediction-mtp) |
| DSpark 块级投机解码 | DeepSeek-V4 草稿块生成、批量验证与拒绝采样 | [DeepSeek-V4 · DSpark](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4/zh/deepseek_v4_inference_guide.md#dspark) |
| ReplaySSM | Kimi K3 投机验证的递归状态提交与回退方案 | [Kimi K3 · Decode：MegaKDA、ReplaySSM 与 snapshot fallback](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/kimi_k3/zh/kimi_k3_inference_guide.md#decodemegakdareplayssm-%E4%B8%8E-snapshot-fallback) |
| 接受率与接受长度统计 | 框架 MTP 指标的定义与计算口径 | [框架设计 · 3. MTP 指标介绍](../design/mtp_design.md#3-mtp-%E6%8C%87%E6%A0%87%E4%BB%8B%E7%BB%8D) |

<a id="category-6"></a>

## 6. 分离部署与通信

| 特性 | 功能说明 | 技术文档 |
| --- | --- | --- |
| PD 分离 | 框架 Prefill/Decode 分离架构与请求链路 | [框架设计 · 2.7 端到端请求流](../design/online_inference_design.md#27-%E7%AB%AF%E5%88%B0%E7%AB%AF%E8%AF%B7%E6%B1%82%E6%B5%81) |
| KV Cache 跨节点传输 | 框架 KVTransferManager 数据面 | [框架设计 · 5. 数据面：KVTransferManager](../design/online_inference_design.md#5-%E6%95%B0%E6%8D%AE%E9%9D%A2kvtransfermanager) |
| AFD 同步/异步分离 | vLLM 集成的 Attention/FFN 分离方案 | [DeepSeek-V4 · 同步与异步 AFD 方案](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4/zh/deepseek_v4_afd_guide.md#3-af-%E5%88%86%E7%A6%BB%E6%96%B9%E6%A1%88%E5%AE%9E%E7%8E%B0) |
| EPD 三段分离 | V4.1 的视觉编码、Prefill 与 Decode 部署方案 | [DeepSeek-V4.1 · EPD 三段分离](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4_1/zh/deepseek_v4.1_flash_cann_tech_report.md#epd-%E4%B8%89%E6%AE%B5%E5%88%86%E7%A6%BB) |
| 集合通信 AIV 展开 | DeepSeek-R1 的集合通信执行优化 | [DeepSeek-R1 · 集合通信使能AIV展开](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_r1/zh/deepseek_r1_decode_optimization.md#%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E4%BD%BF%E8%83%BDaiv%E5%B1%95%E5%BC%80) |
| CCU AllReduce | V4.1 极低时延 TP 场景的通信执行方式 | [DeepSeek-V4.1 · CCU 展开 AllReduce](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4_1/zh/deepseek_v4.1_low_latency_tp_guide.md#ccu-%E5%B1%95%E5%BC%80-allreduce) |
| Matmul-AllReduce 通算融合 | Qwen3.5 的矩阵乘与通信融合 | [Qwen3.5 · Matmul AllReduce融合优化](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/qwen3_5/zh/qwen3_5_moe_optimization.md#matmul-allreduce%E8%9E%8D%E5%90%88%E4%BC%98%E5%8C%96) |
| AllGather-MM / MM-ReduceScatter | HunyuanImage 的通信与矩阵计算融合 | [HunyuanImage-3.0 · 通算融合](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/hunyuan_image_3/zh/hunyuan_image_3_optimization.md#%E9%80%9A%E7%AE%97%E8%9E%8D%E5%90%88) |
| Double-Routing | DeepSeek-R1 EP 场景的 token 分发与恢复 | [DeepSeek-R1 · MoE (Mixture of Experts)部署策略优化](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_r1/zh/deepseek_r1_prefill_optimization.md#moe-mixture-of-experts%E9%83%A8%E7%BD%B2%E7%AD%96%E7%95%A5%E4%BC%98%E5%8C%96) |
| SHMEM / HIXL 单边通信 | SHMEM 接入 HIXL 与 Mooncake 的技术实践 | [DeepSeek-V4 · 基于SHMEM实现HIXL单边通信并集成至Mooncake社区](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4/zh/deepseek_v4_shmem_guide.md#%E5%9F%BA%E4%BA%8Eshmem%E5%AE%9E%E7%8E%B0hixl%E5%8D%95%E8%BE%B9%E9%80%9A%E4%BF%A1%E5%B9%B6%E9%9B%86%E6%88%90%E8%87%B3mooncake%E7%A4%BE%E5%8C%BA) |
| SHMEM Dispatch/Combine | 基于 SHMEM 的 MoE 通信实现 | [DeepSeek-V4 · 基于SHMEM实现Dispatch&Combine并集成至DeepEP](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4/zh/deepseek_v4_shmem_guide.md#%E5%9F%BA%E4%BA%8Eshmem%E5%AE%9E%E7%8E%B0dispatchcombine%E5%B9%B6%E9%9B%86%E6%88%90%E8%87%B3deepep) |

<a id="category-7"></a>

## 7. 内存与卸载

| 特性 | 功能说明 | 技术文档 |
| --- | --- | --- |
| KV Cache Offload | DeepSeek-V3.2 将完整 KV 卸载到主机内存 | [DeepSeek-V3.2-Exp · KVCache Offload](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v3_2_exp/zh/deepseek_v3.2_exp_inference_guide.md#kvcache-offload) |
| 共享 Indexer Offload | 跨层分组复用规划及缓存管理 | [GLM-5.2 · GLM-5.2 共享 Indexer：从逐层规划到逐组复用](../models/glm_5_2/glm_5_2_offload_guide.md#glm-52-%E5%85%B1%E4%BA%AB-indexer%E4%BB%8E%E9%80%90%E5%B1%82%E8%A7%84%E5%88%92%E5%88%B0%E9%80%90%E7%BB%84%E5%A4%8D%E7%94%A8) |
| AVSG Offload | 稀疏 KV Cache 卸载及设备侧缓存管理 | [GLM-5.2 · AVSG 方案](../../models/glm_5_2/README.md#avsg-方案)；[性能评测](../models/glm_5_2/glm_5_2_avsg_offload_guide.md#双机-atlas-a3-评测) |
| KV Offload 与计算重叠 | HSTU 的逐层异步卸载与流水执行 | [HSTU · KV Offload并行](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/recommendation/hstu/zh/hstu_optimization.md#kv-offload%E5%B9%B6%E8%A1%8C) |
| CPU/NPU 专家卸载 | vLLM-Ascend + KTransformers 单卡集成方案 | [DeepSeek-V4.1 · MoE 专家的 CPU 卸载](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4_1/zh/dsv41-flash-950-single-card.md#moe-%E4%B8%93%E5%AE%B6%E7%9A%84-cpu-%E5%8D%B8%E8%BD%BD) |
| Engram Host Offload | 单卡部署中 Engram 表的主机内存驻留 | [DeepSeek-V4.1 · Engram 的 DDR 卸载](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4_1/zh/dsv41-flash-950-single-card.md#engram-%E7%9A%84-ddr-%E5%8D%B8%E8%BD%BD) |
| CPU/NPU side stream 重叠 | 单卡专家卸载的数据搬运与计算流水 | [DeepSeek-V4.1 · CPU–NPU 的 side stream 重叠](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4_1/zh/dsv41-flash-950-single-card.md#cpunpu-%E7%9A%84-side-stream-%E9%87%8D%E5%8F%A0) |
| 动态热专家 | 根据 Prefill 阶段的专家激活频率，动态调整 NPU 上的常驻专家 | [GLM-5.3-Flash 单卡推理 · 动态热专家](../integration/sglang/glm53-flash-single-npu-moe-offload/glm53_flash_single_card_design.md#51-%E5%8A%A8%E6%80%81%E7%83%AD%E4%B8%93%E5%AE%B6--%E4%BD%9C%E7%94%A8%E4%BA%8E-1--h)<br>[DeepSeek-V4.1 · 热专家标定置换](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4_1/zh/dsv41-flash-950-single-card.md#%E7%83%AD%E4%B8%93%E5%AE%B6%E6%A0%87%E5%AE%9A%E7%BD%AE%E6%8D%A2) |
| 流式 Prefill | DeepSeek-V4.1 单卡卸载方案中的 Prefill 分块处理 | [DeepSeek-V4.1 · 流式 prefill](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4_1/zh/dsv41-flash-950-single-card.md#%E6%B5%81%E5%BC%8F-prefill) |

<a id="category-8"></a>

## 8. Attention、MoE 与融合算子

| 特性 | 功能说明 | 技术文档 |
| --- | --- | --- |
| MLA 低秩压缩 | DeepSeek-R1 的缓存压缩与融合实现 | [DeepSeek-R1 · MLA (Multi-Head Latent Attention)低秩压缩优化](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_r1/zh/deepseek_r1_decode_optimization.md#mla-multi-head-latent-attention%E4%BD%8E%E7%A7%A9%E5%8E%8B%E7%BC%A9%E4%BC%98%E5%8C%96) |
| FlashAttention / FIA | Qwen Dense 的 Attention 融合优化 | [Qwen Dense · FlashAttention融合算子优化](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/qwen/zh/qwen_dense_optimization.md#flashattention%E8%9E%8D%E5%90%88%E7%AE%97%E5%AD%90%E4%BC%98%E5%8C%96) |
| 稀疏 Attention 与 Lightning Indexer | DeepSeek-V3.2 的索引与稀疏计算融合路径 | [DeepSeek-V3.2-Exp · 融合Kernel](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v3_2_exp/zh/deepseek_v3.2_exp_inference_guide.md#%E8%9E%8D%E5%90%88kernel) |
| Compressor / 压缩 Attention | DeepSeek-V4 的 Attention 稀疏与压缩结构 | [DeepSeek-V4 · Attention 稀疏与压缩](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4/zh/deepseek_v4_inference_guide.md#attention-%E7%A8%80%E7%96%8F%E4%B8%8E%E5%8E%8B%E7%BC%A9) |
| RMSNorm / AddRMSNorm | 残差与归一化融合 | [Qwen Dense · 残差融合优化](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/qwen/zh/qwen_dense_optimization.md#%E6%AE%8B%E5%B7%AE%E8%9E%8D%E5%90%88%E4%BC%98%E5%8C%96) |
| RoPE 融合 | 旋转位置编码的 NPU 融合实现 | [Qwen Dense · RoPE算子优化](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/qwen/zh/qwen_dense_optimization.md#rope%E7%AE%97%E5%AD%90%E4%BC%98%E5%8C%96) |
| QKV / Gate-Up 投影合并 | 合并线性层计算，减少算子下发 | [Qwen Dense · Tensor Parallel (TP)优化](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/qwen/zh/qwen_dense_optimization.md#tensor-parallel-tp%E4%BC%98%E5%8C%96) |
| MoE GMM 与 Routing | GPT-OSS 的专家批量计算与路由优化 | [GPT-OSS · GMM使能与Routing优化](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/gpt_oss/zh/gpt_oss_optimization.md#gmm%E4%BD%BF%E8%83%BD%E4%B8%8Erouting%E4%BC%98%E5%8C%96) |
| MegaMoE | DeepSeek-V4.1 的 MoE 通算融合 | [DeepSeek-V4.1 · MegaMoE 融合算子](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4_1/zh/deepseek_v4.1_flash_cann_tech_report.md#megamoe-%E8%9E%8D%E5%90%88%E7%AE%97%E5%AD%90) |
| ChunkGDR / Gated DeltaNet | Qwen3.5 线性 Attention 的融合优化 | [Qwen3.5 · ChunkGDR融合算子优化](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/qwen3_5/zh/qwen3_5_moe_optimization.md#chunkgdr%E8%9E%8D%E5%90%88%E7%AE%97%E5%AD%90%E4%BC%98%E5%8C%96) |
| FlashKDA / MegaKDA | Kimi K3 分阶段 KDA 融合实现 | [Kimi K3 · KDA 融合算子](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/kimi_k3/zh/kimi_k3_inference_guide.md#kda-%E8%9E%8D%E5%90%88%E7%AE%97%E5%AD%90) |
| FlashKDA CP | Kimi K3.1 的 KDA 上下文并行 | [Kimi K3 · FlashKDA CP](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/kimi_k3/zh/kimi_k31_inference_guide.md#flashkda-cp) |
| mHC 融合 | DeepSeek-V4 的 HcPre/HcPost 实现 | [DeepSeek-V4 · HcPre融合算子实现](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/deepseek_v4/zh/deepseek_v4_mHC_guide.md#hcpre%E8%9E%8D%E5%90%88%E7%AE%97%E5%AD%90%E5%AE%9E%E7%8E%B0) |
| AttnRes 两阶段融合 | Kimi K3 的 Attention Residuals 优化 | [Kimi K3 · 当前融合实现](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/llm/kimi_k3/zh/kimi_k3_inference_guide.md#%E5%BD%93%E5%89%8D%E8%9E%8D%E5%90%88%E5%AE%9E%E7%8E%B0) |
| HSTU Paged Attention | 推荐模型的 hstu_paged 融合算子 | [HSTU · NPU hstu融合算子](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/recommendation/hstu/zh/hstu_optimization.md#npu-hstu%E8%9E%8D%E5%90%88%E7%AE%97%E5%AD%90) |
| Jagged 数据拼接 | HSTU 变长数据拼接适配 | [HSTU · NPU concat_nd_jagged算子](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/recommendation/hstu/zh/hstu_optimization.md#npu-concat_nd_jagged%E7%AE%97%E5%AD%90) |

<a id="category-9"></a>

## 9. 多模态与生成优化

| 特性 | 功能说明 | 技术文档 |
| --- | --- | --- |
| 多模态编码调度 | 框架媒体编码、请求队列与 Prefill 回填 | [框架设计 · 2. 请求处理与调度](../design/mm_encode_design.md#2-%E8%AF%B7%E6%B1%82%E5%A4%84%E7%90%86%E4%B8%8E%E8%B0%83%E5%BA%A6) |
| TeaCache | 扩散过程的中间计算复用 | [HunyuanVideo · TeaCache](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/hunyuan_video/zh/hunyuan_video_optimization.md#teacache) |
| FBCache | 视频模型的 First Block Cache 实践 | [HunyuanVideo · FBCache](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/hunyuan_video/zh/hunyuan_video_optimization.md#fbcache) |
| TaylorSeer | 利用历史去噪步骤的特征变化预测当前特征，减少重复计算 | [Wan2.2-I2V · TaylorSeer](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/wan2_2_i2v/zh/wan2.2-i2v_optimization.md#taylorseer)<br>[HunyuanVideo · DiT 缓存配置](../../models/hunyuan-video/README.md#dit-cache-说明) |
| TopK 块稀疏 Attention | HunyuanVideo 的块稀疏计算 | [HunyuanVideo · TopK](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/hunyuan_video/zh/hunyuan_video_optimization.md#topk) |
| SVG 块稀疏 Attention | HunyuanVideo 的 SVG 稀疏方案 | [HunyuanVideo · SVG](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/hunyuan_video/zh/hunyuan_video_optimization.md#svg) |
| 块稀疏与序列并行组合 | TopK/SVG 与 Ulysses/Ring 联合优化 | [HunyuanVideo · TopK/SVG + 序列并行联合优化](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/hunyuan_video/zh/hunyuan_video_optimization.md#topksvg--%E5%BA%8F%E5%88%97%E5%B9%B6%E8%A1%8C%E8%81%94%E5%90%88%E4%BC%98%E5%8C%96) |
| 1×1 Conv2d 优化 | SANA-Video 的卷积计算优化 | [SANA-Video · 1×1 conv2d优化](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/sana_video/zh/SANA-Video_optimization.md#11-conv2d%E4%BC%98%E5%8C%96) |
| 时序 Conv2d 布局优化 | SANA-Video 的 H/W 轴布局调整 | [SANA-Video · 时序conv2d的hw轴调换优化](https://gitcode.com/cann/cann-recipes-docs/blob/master/infer/multimodal/sana_video/zh/SANA-Video_optimization.md#%E6%97%B6%E5%BA%8Fconv2d%E7%9A%84hw%E8%BD%B4%E8%B0%83%E6%8D%A2%E4%BC%98%E5%8C%96) |
