# DeepSeek-V4.1 极低时延场景技术报告

本文针对 Ascend 950 平台上 DeepSeek-V4.1 Flash 模型的小 Batch 极低时延推理场景，介绍并行部署、Attention/MoE 算子优化及设备侧调度等优化方案。结合 DSpark 投机推理，在 GBS=1 场景下取得 Decode 1.61 ms 量级的等效时延。

与大Batch的高吞吐场景相比，极低时延场景Decode的计算量更小，优化重点在于减少权重搬运，降低算子启动、通信头开销等固有耗时。

## Highlights

- 针对GBS=1场景的Tp部署方式，包括Attention Q Head Tp和MOE Tp；
- 针对DSv4系列模型的Attention异构分卡部署，充分利用模型结构内的独立数据通路，取得并行收益；
- 针对Tp场景的融合算子优化，MOE模块支持稀疏Group List通路，Attention按层类型接入Mega-MLA、Mega-Full-Index、Mega-ReIndex、Mega-Compress，以及MLA Prolog和Attention Epilog，减少Kernel启动和中间结果搬运；
- 针对单机场景的通信策略，高效CCU AllReduce；
- 框架特性优化：Target、验证和DSpark Draft共用一张Npugraph EX图，减少图下发和小算子耗时。

## Outline

- [模型结构](#模型结构)
- [部署策略](#部署策略)
- [算子优化](#算子优化)
- [框架执行优化](#框架执行优化)
- [Benchmark](#benchmark)
- [Future Plan](#future-plan)


## 模型结构

本实践的低时延优化围绕Attention和MoE两条主路径展开。

### Attention

DeepSeek-V4.1的Attention路径由压缩、索引、稀疏注意力和输出投影组成：

1. **Compressor** 将历史 KV 压缩到低维表示，并按压缩比写入压缩Cache；
2. **Indexer/LI** 根据压缩表示计算索引权重，选择Sparse Attention所需的Top-K位置；
3. **MLA Prolog** 计算当前 Token 的 Query 与滑窗 KV，完成归一化、RoPE及量化相关后处理；压缩 KV 由 Compressor 路径生成；
4. **SFA（Sparse Flash Attention）** 使用 Q、压缩KV和Top-K索引完成稀疏注意力；
5. **O Projection** 将本地注意力结果投影回隐藏维度，再经 TP 规约及 mHC/Norm 进入后续 MoE；规约可独立执行，也可与 mHC/Norm 融合。

Indexer的输出决定SFA的访存范围，Compressor的输出KV则作为后续Attention阶段的输入。部署设计需要基于数据依赖识别 Compressor、Indexer和MLA Prolog之间的并行窗口；同时在多`stream`并发的片段要注意错开不同流上算子消耗的资源，减少并行争抢带来的劣化。

<p align="center">
  <img src="./figures/v41_network_structure.jpg" width="100%" alt="DeepSeek V4.1 网络结构及四类 Attention 路径">
</p>

上图左侧为论文架构，右侧展开Attention的四类路径。从上到下依次为滑窗注意力（Win Attn）、生成压缩KV和索引的CSA2 Full、复用Cache并重新打分的ReIndex，以及直接复用压缩KV和索引的 ReUse。

### MoE

MoE模块包含共享专家和路由专家。路由分支依次经过Router、TopK选择、专家分组、FFN和Token复原，最后与共享专家输出相加。GBS=1时，每个专家收到的Token数可能很少，耗时大头在专家权重搬运与Token分发通信。

MoE路径的优化重点是减少无效专家处理、使专家权重分片与执行`rank`对齐，并采用适合低Token数的Grouped MatMul输入格式。共享专家沿本地残差路径计算，与路由专家并行计算，最后与路由专家的局部结果在既定通信点汇合。

<p align="center">
  <img src="./figures/v41_moe_structure.svg" width="60%" alt="共享专家与路由专家的并行计算及输出汇合">
</p>

### DSpark

DeepSeek-V4.1 Flash的[DSpark方案](./deepseek_v4.1_flash_cann_tech_report.md#dspark)支持Ascend 950系列，在一次草稿模型执行中生成一组Draft Token，由主模型批量Verify。与原生MTP逐步生成候选不同，DSpark使用多级Proposal Layer生成Draft Block，并通过Markov Head建模块内Token依赖，Confidence Head给出候选置信度。

<p align="center">
  <img src="./figures/dspark.png" width="60%" alt="dspark">
</p>

## 部署策略

### Attention 部署策略

**Q Head Tp切分**

在支持本地`head`输入的 Mega-MLA 路径上，Q-A投影生成各`head`共用的低秩表示。从Q-B开始，对Query Head做Tp并行切分，各`rank`只计算本地`head`的投影和注意力，避免重复计算完整Query。Indexer与压缩KV不参与Tp切分，依然进行全量计算。

TP切分的范围覆盖Q-B、SFA和O-projection。O-A按注意力头对应的分组维度切分，该维度是分组矩阵乘的 batch 维，不是请求 Batch；O-B沿累加维切分。局部输出通过独立 AllReduce，或由 AllReduceMhcNorm 融合规约后进入下一子层。

**Prolog异构分卡部署**

在全局 TP8 的基础上，`mega_mla_continuous` 路径在 Decode 阶段将8张卡按 `(0,1)`、`(2,3)`、`(4,5)`、`(6,7)` 配对。Full/ReIndex 源层内部按4个 MLA rank 切分 Q-B、Gather FA 和输出投影，每个卡对处理16个 Query Heads。奇数卡执行 MLA Prolog，将本卡对的 Q 和 packed window KV rows 发送给偶数卡；偶数卡执行 Compressor/Indexer、Gather FA 和输出投影。Indexer 与压缩 KV 不做该 TP4 切分。

<p align="center">
  <img src="./figures/attention_deployment_current.png" width="100%" alt="源层 TP4、Reuse TP8 与两种规约配置下的连续 KV 传输时序">
</p>

连续 KV 和有效长度由偶数卡通过独立卡对通信流发给奇数卡，时序取决于 `kernel_config.fused_ar_mhc`：

- `native`：源层执行独立 Attention AllReduce，再发起连续 KV 传输；传输可与后续 mHC/MoE 重叠。
- `ascendc`：先发起连续 KV 传输，再由 AllReduceMhcNorm 融合 Attention 规约及 mHC/Norm，无前置独立 Attention AllReduce。末层及相邻 Engram 等边界保留对应的常规处理。

后续 Reuse 层在全部8卡上按 Query Head 做 TP8 切分，每卡计算8个头。同一 `(KV source, Top-K source)` 组在当前 Decode step 内只传输一次，首个 Reuse 消费前等待通信完成；KV 源或 Top-K 源改变后重新导出和同步，不跨 step 复用旧导出。通信可重叠的程度以实际 Profiling 为准。

Prefill及回退到普通Attention时，Reuse层仍使用分页KV，各卡计算完整的64个头，再取本卡的8个头做输出投影。

### MoE 部署策略

**全局采用 GBS=1 的 TP 部署**

MoE模块延续前序模块的TP切分，使同一请求在各`rank`上保持一致的并行部署。与EP部署相比，该TP路径可减少Dispatch/Combine阶段因Token分发产生的通信开销。

MoE 低时延部署包含以下关键策略：

- **延续前序模块的 TP 切分**：Attention模块的输出进入MoE模块后继续使用既有TP域，减少额外的Dispatch通信和Token重排；
- **负载均衡**：TP部署保障各`rank`均有所有专家部分权重，避免负载集中于少数`rank`，并降低最大权重搬运量；
- **搬运亲和的 TP Shape 切分**：结合专家分组、执行Rank和片上Cache容量划分权重，使权重搬运路径与GMM的输入布局匹配，减少重复HBM访问。

GBS=1 场景下，每个专家接收的Token数较少，本实践使能了稀疏Group List表达GMM计算所需要的专家，节省Kernel内专家遍历与匹配的开销。同时TP切分后的权重Shape需要亲和GMM的搬运粒度，使得算子获得更佳的计算性能。

<p align="center">
  <img src="./figures/moe_deployment_strategy.png" width="70%" alt="moe_deploy">
</p>

上图对比EP和TP两种MOE的部署方式。EP模式通过Dispatch/Combine通信在不同`rank`间交换Token，匹配Token与选择计算的Experts；TP模式在各`rank`保留所有专家的对应偏移分片，本地计算后通过`all_reduce`获得完整计算结果。低时延场景沿用前序模块的TP布局，以减少额外的Token分发。

### Low Latency Tp场景各模块并行策略

| 模块名称 | Tp Size | 作用 |
| --- | ---: | --- |
| `world_size` | `8` | 全局参与计算的Rank数 |
| `attn_tp_size` | `8` | YAML 全局 TP；源层内部使用4个 MLA rank，Reuse 使用全部8卡 |
| `o_proj_tp_size` | `8` | YAML 全局 TP；源层输出投影内部按4份切分 |
| `moe_tp_size` | `8` | MOE模块的Tp并行度 |


仓库中的统一配置入口为 [`low_latency_tp 8 卡 YAML 配置`](../../../models/deepseek_v4_1/config/deepseek_v4_1_flash_rank_8_1bs_tp.yaml)。

源层内部 TP4 无需修改 YAML 的全局 TP8 配置。连续 KV 路径要求 `cp_size=1`、`block_size=128` 和受支持的量化、归一化及 Query 行数。示例启用 `fused_ar_mhc: ascendc`，仅支持主模型 Decode 的 T=6/8（T 为输入 Token 行数，单请求 DSpark7 对应 T=8）；其他 T 报错，需设为 `native`。Prefill 和 Draft 不走该融合。

## 算子优化


### Attention 融合算子

Full 层更新压缩 KV 和 Top-K，ReIndex 层复用压缩 KV 并刷新 Top-K；两者均由 Gather FA 导出连续 KV，供后续 Reuse 使用。三类流水图见[技术报告的融合范围](deepseek_v4.1_flash_cann_tech_report.md#融合范围)。

| 算子 | 融合范围与输出 |
| --- | --- |
| MegaMLA | 包括MLA Prolog与SFA计算；适用在共享层，压缩KV和索引由对应源层提供，直接做为Mega算子的输入。 |
| Mega MLA Continuous | 在Reuse层复用Gather FA输出的连续KV和有效长度，融合MLA Prolog、稀疏注意力和输出投影。 |
| MegaCompress | 2倍压缩源层融合 KV/Gate 投影、Pooling 和 RMSNorm，并更新压缩状态；1倍压缩仅做 KV 投影和 Norm。RoPE、量化和 Cache 写回在调用层执行，Indexer K 使用 Norm 后、RoPE 前的 latent。 |
| MegaFullIndex | L20层融合低秩 Query 后续投影、逐头权重、K 投影及索引打分；Q-A、Norm 和 MXFP8 输入准备在算子外。更新 Index K Cache，输出 Top-512、候选块与候选长度。 |
| MegaReIndex | L24、L28、L32、L36复用L20的Index K和候选掩码，融合本层Query与权重的计算、候选打分、逐头归约和Top-K选择，刷新本层的注意力索引。 |
| Attention Epilog | 接收SFA输出的本地`head`分片，融合逆RoPE与WoA、WoB计算。 |
| AllReduceMhcNorm | 主模型 Decode 在受支持边界上融合 TP 输出规约及 mHC/Norm，接收尚未规约的局部输出。 |

### MoE 融合算子

完成Top-K选择路由专家后，按专家对`token`分组，依次执行Gate/Up GMM、SwiGLU和Down GMM。针对GBS=1的小`token`场景，对两次GMM的输入格式、量化精度和权重分片进行了优化。

#### MoE A4W4 量化

路由专家的Grouped MatMul使用4 bit激活和4 bit权重。原A8W4路径需要在Vector上将4 bit权重反量化到8 bit，再交给 Cube做A8W8矩阵乘。Ascend 950的Cube支持直接执行A4W4，使用A4W4量化省去了在Vector反量化权重的步骤，降低了算子流水掩盖的难度，从而拿到性能收益。

#### 稀疏 Grouplist

稀疏Grouplist使用二维格式描述 `expert_id` 和Token数，将有效专家排在前部，尾部保留无效或零Token项，Grouped MatMul只处理有效专家。在Token数量较少的极低时延场景，可以减少空专家的冗余遍历，降低Scalar开销。与固定长度专家表相比，该方式还减少专家边界解析和本地专家重排。

#### Cache 亲和的专家权重切分

专家权重切分时，让不同`rank`成对上下对齐权重Shape，使切分后的Shape对齐64等亲和搬运的Shape（与自定义swiglu算子的尾部约束一致），在搬运Bound的场景获取更低的计算时延。

| 切分方式 | Rank0 GMM1 Shape | Rank0 GMM2 Shape | Rank4 GMM1 Shape | Rank4 GMM2 Shape |
| --- | --- | --- | --- | --- |
| 均匀切分 | E=384, K=5120, N=576 | E=384, K=288, N=5120 | E=384, K=5120, N=576 | E=384, K=288, N=5120 |
| 非均匀切分 | E=384, K=5120, N=640 | E=384, K=320, N=5120 | E=384, K=5120, N=512 | E=384, K=256, N=5120 |

> 均匀切分行仅作对照：TP8 均匀分片 I=288 不满足 GMM 的 64 对齐约束（需 padding），实际走非均匀切分。非均匀切分在 64 对齐下为 [320×4, 256×4]：Rank0~3 的 I=320（GMM1 N=2×320=640，GMM2 K=320），Rank4~7 的 I=256（GMM1 N=512，GMM2 K=256）。表中为逻辑维度（FP4 权重按打包前计），GMM1 的 N 因 w13 合并（w1+w3）为 2×I。


## 框架执行优化

### CCU 展开 AllReduce

CCU展开AllReduce将重复的通信任务描述下沉到设备侧，由一次模板提交展开多个底层通信Task，减少CPU/SQE 提交开销。Ascend 950 的 HCCL 通信组支持 `hccl_op_expansion_mode=5`，实际启用状态由平台版本和通信组初始化逻辑共同决定。

典型执行流程为：CPU 提交CCU指令模板，STARS提交一次CCU SQE，CCU根据运行参数展开多个通信Task，随后由UBC完成底层数据搬运和规约。该机制减少任务组织和队列提交次数，但不减少跨卡数据传输量。部署时需要结合通信组初始化参数检查 `hccl_op_expansion_mode`，并通过通信Profiling 确认设备侧展开已生效。

<p align="center">
  <img src="./figures/deepseek_v4_allreduce_ccu.png" width="50%" alt="allreduce_ccu">
</p>

### Npugraph Ex图

`npugraph_ex` 捕获稳定的Decode图并在后续Step回放，避免Host逐算子下发。固定的算子拓扑、Cache地址和通信域有利于复用编译结果；首次运行仍包含编译开销，输入`guard`变化也可能触发重新编译，因此性能评估需要区分冷启动与稳定Decode。

### Target 与 Draft 共用一张 Decode 图

在八卡单请求配置中，启用 `speculative_config.enable_drafter_fused_decode` 后，`npugraph_ex` 将主模型执行、Draft Token Verify、Draft输入准备及Draft模型执行编为同一张Decode图。原先Host需要在两张图之间处理接受结果、准备输入并下发Draft图。在裸模型耗时统计时，会引入Draft图下发的Host开销、以及不同`rank`间Host执行抖动导致的首次通信缓慢开销。现在个Step下发一张图的优化可以省略这些开销。

![DSpark单请求Decode的图内执行顺序与图外状态交接](./figures/v41_dspark_fused_decode.svg)

单请求路径还优化了Sampling与Markov Head计算两个图内片对，减少算子个数，提升每个Step一张图策略的收益。


### DSpark AutoFuse

开启 `model_config.custom_params.enable_autofuse` 后，AscendC AutoFuse 会融合 DSpark 草稿生成阶段的小算子，减少算子下发开销。优化范围包括 Markov Head 分数修正、草稿采样和置信度计算。

同时开启合图解码（`speculative_config.enable_drafter_fused_decode`）时，AutoFuse 还会优化拒绝采样和下一轮草稿输入准备。

### 多流与资源调度

多流通过事件依赖将无直接数据依赖的MLA、Indexer、Compressor和共享专家阶段调度到独立Stream，并在SFA、O-Projection或MoE汇合前建立同步关系。多流收益取决于计算和核资源是否形成有效重叠；如果并发分支同时占满 Cube/Vector 核，执行时间线仍可能串行或产生拖尾。

配置关系如下：

- `model_config.custom_params.enable_multi_streams: True` 启用多流编排；
- 连续 KV 同步使用独立卡对通信流，在首个 Reuse 消费前通过事件同步。

当前 V4.1 未接入 `enable_limit_core` 和 `cmpr_aic_num`；多流收益应以实际 Profiling 为准。


## Benchmark

| 平台 | 卡数 | GBS | 输入长度 | MoE 量化 | 投机配置 | 平均步长（token/轮） | 等效 TPOT（ms/token） |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: |
| Ascend 950 | 8 | 1 | 8192 | W4A4 | DSpark7 | 5.7 | **1.61** |
| Ascend 950 | 8 | 4 | 8192 | W4A4 | DSpark7 | 5.7 | **2.06** |

>注：性能数据基于DSpark7采集，平均步长5.7，用户可按照数据集实际接受率自行折算benchmark性能。

以上为原有测试数据，本次未重新实测。GBS=4 配合 DSpark7 时 T=32，应设置 `fused_ar_mhc: native`，并在相同环境下重新验证。

## Future Plan

### SuperKernel

SuperKernel通过合并Decode/MTP `scope`内的小算子，减少Kernel调度边界。该能力适用于算子Shape和执行顺序稳定的路径；存在强数据依赖或资源争用的`scope`可能保留为普通Kernel，实际融合范围以Profiling结果为准。

### 权重预取

框架使用独立预取`stream`和依赖Tensor，将部分HBM权重搬运隐藏在计算间隙中。权重预取适用于目标算子受权重访存限制、依赖Tensor与目标算子处于同一执行路径，且预取数据不挤占当前计算所需片上Cache的场景。对于计算受限或通信受限算子，预取可能增加带宽竞争而无法降低时延。

### Slot Mapping 批量构造

增加Decode图内批量计算KV Cache管理使用的`slot_mappping`映射，减少逐Token构造映射产生的框架开销和小粒度计算。该优化仅调整映射生成方式，不改变 `block_table`、物理 slot、KV Cache 寻址关系、Cache布局或Attention 计算语义。
