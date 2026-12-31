# coding=utf-8
# Adapted from
# https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/model.py
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Copyright 2023 DeepSeek-AI and The HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

""" PyTorch DeepSeek model."""
import os
from typing import NamedTuple, Optional, Tuple, Dict, Iterable, Set
from enum import Enum, auto
import torch
import torch.nn.functional as F

from torch import nn
import torch.distributed as dist

import torch_npu
import cann_ops_transformer
import cann_ops_nn
from transformers.utils import (
    add_start_docstrings,
    add_start_docstrings_to_model_forward,
    logging,
)

from executor.utils import (
    calc_moe_hccl_buffer_size)

from executor.model_loader.weight_utils import default_weight_loader
from executor.utils import (
    weight_dequant)
from executor.utils.stream_utils import npu_stream_switch, record_event, wait_event, record_stream, create_stream, create_event
from executor.core.config import InferenceConfig, CommManager, PlatformVersion
from executor.core.kv_cache.cache_info import CacheEntry, LayerCacheInfo, ModelCacheInfo
from executor.utils.forward_metadata import BatchStage, ForwardMetaData
from module.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    VocabParallelEmbedding
    )
from module.fuse_moe_gmm import FusedMoEGMM
from module.moe import MoE
from module.utils import get_moe_num_chunks
from module.quantization.utils.quant_utils import (reshape_mx_scale)
from module.quantization import QuantizeMethodBase
from module.quantization.fp8 import Fp8PerTileMoEGMMMethod
from module.quantization.mxfp4 import W4A4MxFp4MoEGMMMethod
from .configuration_deepseek import DeepseekV41Config
from .modules import (DeepseekV41RMSNorm, _init_rope, DEEPSEEKV41_START_DOCSTRING,
                      DEEPSEEKV41_INPUTS_DOCSTRING, DeepseekV41PreTrainedModel, AttnMetaData, PACKED_KV_STORAGE_DTYPE,
                      PACKED_KV_COMPUTE_DTYPE, gather_cp_segments, get_cmp_block_table, get_cp_tmp_cache,
                      get_kv_cache_dim, has_cp_decode_requests, pick_request_tail,
                      scatter_cache_rows, select_cp_segments
                    )
from .modules import Compressor, Engram, EngramLayout, NgramHashState
from .modules.indexer import Indexer, MXFP4_VALUES_PER_BYTE, MXFP4_SCALE_GROUP_SIZE
from .modules.common_modules import initialize_packed_null_block
from .modules.fused_runtime import (
    prepare_decode_metadata, prepare_decode_resources, register_decode_backend,
)
from .modules.compressor import write_compressed_kv
from .modules.indexer import FusedIndexer
from .modules.registry import OpKernel, auto_import_modules
from .modules.mega_config import (
    oproj_group_size, use_attn_post, use_mega_mla, use_mega_mla_continuous, use_tp8_reuse,
)
from .modules.mega_gate import _mega_gate_gemm
from .modeling_deepseek_vision import DeepseekV41VisionModel
from .modules.op_impls.mhc import make_identity_pre_mix, hc_pre_mix
from .modules.all_reduce_mhc_norm import (
    SUPPORTED_ALL_REDUCE_MHC_TOKENS,
    fused_ar_mhc_enabled,
    fused_mhc_input,
    prepare_contexts,
)
from .modules.op_impls.mega_mhc import _mega_mhc_input
logger = logging.get_logger(__name__)

# Profiled for Engram consumers at layers 1/14: launch after layer 2 mHC,
# finish after layer 4 mHC, covering fetch latency with intermediate compute.
# These offsets are a scheduling choice, not a universal optimum.
_ENGRAM_LATE_FETCH_OFFSET = 1
_ENGRAM_LATE_WAIT_OFFSET = 3

HADAMARD_SIZE = 128
MATMUL_MAX_AXIS_VALUE = 65535


class _MlaMessage(NamedTuple):
    tag_offset: int
    ready_event: Optional[int] = None


SEPARATE_MLA_KV = _MlaMessage(tag_offset=0, ready_event=0)
SEPARATE_MLA_INDICES = _MlaMessage(tag_offset=1, ready_event=1)
SEPARATE_MLA_PROLOG = _MlaMessage(tag_offset=3, ready_event=3)
SEPARATE_MLA_PROLOG_KV = _MlaMessage(tag_offset=4, ready_event=4)
# Both Gather FA outputs share the source layer's transfer event.
SEPARATE_MLA_GATHER_KV = _MlaMessage(tag_offset=6)
SEPARATE_MLA_GATHER_LENGTHS = _MlaMessage(tag_offset=7)
SEPARATE_MLA_TAG_STRIDE = 8
MLA_EVENT_DONE = 2
MLA_EVENT_PROLOG_READY = 5


def _super_kernel_scope_begin(name: Optional[str], enabled: bool) -> None:
    """Mark the start of a SuperKernel fusion scope (no-op when disabled).

    ``name=None`` marks an exclusion region kept out of SuperKernel fusion.
    """
    if enabled:
        torch.npu.super_kernel_scope_begin(name)


def _super_kernel_scope_end(name: Optional[str], enabled: bool) -> None:
    """Mark the end of a SuperKernel fusion scope (no-op when disabled)."""
    if enabled:
        torch.npu.super_kernel_scope_end(name)


def _load_native_mqsmla_entry():
    """Load registered MQSMLA operators for split Q heads."""
    import cann_ops_transformer.ops.attention.mixed_quant_sparse_flash_mla.mixed_quant_sparse_flash_mla

    return (
        torch.ops.cann_ops_transformer.mixed_quant_sparse_flash_mla.default,
        torch.ops.cann_ops_transformer.mixed_quant_sparse_flash_mla_metadata.default,
    )


class KVCache:
    """Per-layer view of the model-owned KV resources."""
    def __init__(self, layer_idx, source_layer=None):
        self.layer_idx = layer_idx
        self.source_layer = source_layer
        self.is_source = source_layer is not None and layer_idx == source_layer
        self.shared_idx = None
        self.cmp_cache = None
        self.indexer_cache = None
        self.indexer_cache_scale = None
        self.indexer_qsli_cache = None
        self.win_kv = None
        self.state_cache = None


class _Scope(Enum):
    PER_LAYER = auto()
    SHARED = auto()
    SHARED_HEAD = auto()


def build_cache_mapping(kv_source_layers, compress_ratios, num_layers):
    """Build the source/consumer topology used by shared KV caches.

    A source layer owns one compressed cache and serves the consecutive layers
    up to (but excluding) the next source. Layers before the first source are
    left unmapped because they do not participate in the shared path. The
    returned forward map is used for O(1) per-layer lookup, while the reverse
    map is used by cache setters to fan one allocated tensor out to consumers.
    """
    # Every model layer must have a corresponding compression ratio so that
    # source-group validation cannot silently read an unrelated index.
    if len(compress_ratios) < num_layers:
        raise ValueError("compress_ratios length must be at least num_layers")

    # Normalize and sort source declarations. Duplicate source IDs do not
    # create additional cache groups.
    sources = sorted({int(x) for x in (kv_source_layers or [])})
    if sources and (sources[0] < 0 or sources[-1] >= num_layers):
        raise ValueError("kv_source_layers contains an out-of-range layer")

    layer_to_source = {}
    source_to_layers = {source: [] for source in sources}
    for layer_idx in range(num_layers):
        # The latest source at or before this layer is its cache provider.
        eligible = [source for source in sources if source <= layer_idx]
        if eligible:
            source = eligible[-1]
            layer_to_source[layer_idx] = source
            source_to_layers[source].append(layer_idx)

    for source, group in source_to_layers.items():
        # Shared NPU tensors require one contiguous execution interval, and a
        # source must always be the first layer in its own interval.
        if not group or group[0] != source or group != list(range(group[0], group[-1] + 1)):
            raise ValueError(f"source layer {source} has a non-contiguous group")

        # All consumers of a source must use the same compression layout.
        ratio = compress_ratios[source]
        if any(compress_ratios[i] != ratio for i in group):
            raise ValueError(f"source layer {source} group has mismatched compress_ratios")
    return layer_to_source, source_to_layers


def get_max_position_embeddings(infer_config: InferenceConfig):
    return infer_config.data_config.input_truncated_len + infer_config.scheduler_config.max_new_tokens


def get_max_local_prefill_tokens(infer_config: InferenceConfig, segment_min_len: int):
    """Upper bound on the prefill tokens one rank computes in a single step."""
    max_prefill_tokens = infer_config.scheduler_config.max_prefill_tokens
    cp_size = infer_config.parallel_config.cp_size
    if cp_size <= 1:
        return max_prefill_tokens
    # CP pads every request to 2 * cp_size segments and hands two of them to each rank.
    segments = 2 * cp_size
    segment_len = max((max_prefill_tokens + segments - 1) // segments, segment_min_len)
    extra_requests = infer_config.scheduler_config.cp_mini_batch - 1
    return 2 * segment_len + 2 * extra_requests * (segment_min_len + 1)


def get_megamoe_mode(infer_config: InferenceConfig) -> str:
    parallel = infer_config.parallel_config
    default = "ascendc" if parallel.moe_ep_size > 1 and parallel.moe_tp_size == 1 else "native"
    return infer_config.model_config.custom_params.get("kernel_config", {}).get("megamoe", default)


class Attention(nn.Module):
    """Multi-Query Attention (MQA) Layer."""
    def __init__(
        self,
        config: DeepseekV41Config,
        infer_config: InferenceConfig,
        comm_manager: CommManager = None,
        layer_idx: Optional[int] = None,
        prefix: Optional[str] = "",
        sk_attn_enabled: bool = False,
        **kwargs,
    ):
        super().__init__()
        self.config = config
        self.infer_config = infer_config
        self.comm_manager = comm_manager
        self.is_online = (
            infer_config.disagg_config.disaggregation_mode in ("PREFILL", "DECODE")
        )
        self.batch_size = self.infer_config.scheduler_config.batch_size
        self.batch_size_per_rank = self.infer_config.scheduler_config.batch_size_per_dp_rank
        self.attn_tp_size = self.infer_config.parallel_config.attn_tp_size
        self.low_latency_tp = bool(
            self.infer_config.model_config.custom_params.get("low_latency_tp", False)
        )
        self.attn_dp_size = self.infer_config.parallel_config.attn_dp_size
        self.moe_tp_size = self.infer_config.parallel_config.moe_tp_size
        self.moe_ep_size = self.infer_config.parallel_config.moe_ep_size
        self.world_size = self.infer_config.parallel_config.world_size
        self.cp_size = self.infer_config.parallel_config.cp_size
        self.platform_version = self.infer_config.model_config.platform_version
        self.layer_idx = layer_idx
        self.enable_multi_streams = self.infer_config.model_config.custom_params.get("enable_multi_streams", False)
        self.enable_sk_attn = sk_attn_enabled
        self.compress_ratio = config.compress_ratios[layer_idx]
        self.attention_type = config.attention_types[layer_idx]
        self.global_rank = kwargs["global_rank"]
        self.is_kv_source = layer_idx in config.kv_source_layers
        self.is_index_source = layer_idx in config.index_source_layers
        self.is_index_source_kv_share = self.is_index_source and not self.is_kv_source
        self.oproj_tp_size = oproj_group_size(infer_config)
        self.use_attn_post = use_attn_post(infer_config)
        is_mla_reuse_layer = (
            use_mega_mla_continuous(infer_config)
            and layer_idx < config.num_hidden_layers
            and self.compress_ratio > 0
            and not self.is_index_source
        )
        # Continuous MLA reuse and DSpark both need full WoA/WoB. Keep the
        # target's inter-rank AttnPost workspace out of the draft execution.
        if self.use_attn_post and (is_mla_reuse_layer or kwargs.get("is_dspark", False)):
            self.use_attn_post = False
            self.oproj_tp_size = 1
        if self.oproj_tp_size > config.o_groups:
            raise ValueError(f"{self.oproj_tp_size=} should not be greater than {config.o_groups=}")
        self.use_mega_mla = use_mega_mla(infer_config)
        self.tp8_reuse_enabled = use_tp8_reuse(infer_config)
        self.use_mega_mla_decode = (
            (self.use_mega_mla or self.tp8_reuse_enabled)
            and self.compress_ratio > 0
            and not self.is_kv_source
            and not self.is_index_source
        )
        self.mega_mla_backend = None
        self.gather_transfer_ready = None
        self.use_separate_mla = (
            self.low_latency_tp
            and self.compress_ratio > 0
            and not self.use_mega_mla_decode
        )
        # Source layers pair LI and Gather FA on even ranks with the prologue on odd ranks.
        self.li_on_mla_card = self.use_separate_mla and use_mega_mla_continuous(infer_config)
        self.local_q_heads = self.low_latency_tp and not self.use_separate_mla
        self.is_mla_rank = not self.use_separate_mla or self.global_rank % 2 == 0
        self.attn_group_name = "attn_tp_group"
        self.attn_tp_rank = self.comm_manager.get_rank(self.attn_group_name) if self.attn_tp_size > 1 else 0
        if self.use_separate_mla:
            self.separate_mla_peer_rank = self.global_rank ^ 1
            self.separate_mla_stream = kwargs["separate_mla_stream"]
            self.attn_group_name = "separate_mla_tp"
            self.attn_tp_size //= 2
            self.oproj_tp_size //= 2
            self.attn_tp_rank = self.global_rank // 2
        self.mm_quant_mode = (
            config.quant_config.mm_quant_mode
            if config.quant_config is not None
            else "w16a16")

        self.dim = config.hidden_size
        self.n_heads = config.num_attention_heads

        self.num_heads_per_rank = self.n_heads // self.attn_tp_size
        self.split_q_heads = self.use_separate_mla and use_tp8_reuse(infer_config) and self.cp_size == 1
        self._native_mqsmla_entry = None
        self.q_num_heads = (
            self.num_heads_per_rank
            if (self.split_q_heads or not self.low_latency_tp)
            else self.n_heads
        )
        self.q_lora_rank = config.q_lora_rank
        self.o_lora_rank = config.o_lora_rank
        self.head_dim = config.head_dim
        self.rope_head_dim = config.qk_rope_head_dim
        # set self.partial_slice, used for inplace_partial_rotary_mul
        self.partial_slice = [self.head_dim - self.rope_head_dim, self.head_dim]
        self.nope_head_dim = config.head_dim - config.qk_rope_head_dim
        self.n_groups = config.o_groups

        self.num_groups_per_rank = max(self.n_groups // self.attn_tp_size, 1)
        self.window_size = config.sliding_window
        self.eps = config.rms_norm_eps

        self.ced_boundary = config.kv_source_layers[-1] if config.kv_source_layers else -1
        # With li_on_mla_card, even ranks run LI and MLA; odd peers run source-layer prologue.
        runs_indexer = (self.is_mla_rank if self.li_on_mla_card else
                        not self.low_latency_tp or self.compress_ratio == 0 or not self.is_mla_rank)
        if self.use_separate_mla and runs_indexer and self.is_kv_source:
            self.compressor_stream = kwargs["separate_mla_compressor_stream"]
        runs_mla = self.is_mla_rank

        if runs_mla:
            sink_heads = self.q_num_heads if self.local_q_heads else self.num_heads_per_rank
            self.attn_sink = nn.Parameter(torch.empty(sink_heads, dtype=torch.float32))
            self.attn_sink.weight_loader = self.load_attn_sink
            self.register_buffer("full_attn_sink", None, persistent=False)
        if runs_mla or self.is_index_source or self.li_on_mla_card:
            self.wq_a = ReplicatedLinear(self.dim,
                                         self.q_lora_rank,
                                         params_dtype=torch.bfloat16,
                                         quant_config=config.quant_config,
                                         prefix=f"{prefix}.wq_a",
                                         )
            self.q_norm = DeepseekV41RMSNorm(self.q_lora_rank, self.eps)

        if runs_mla or self.li_on_mla_card:
            # Sparse FA consumes all Q heads; keep Q-B replicated for low-latency TP.
            # Split layers shard Q-B so each MLA rank expands only its local heads.
            replicate_q_b = self.low_latency_tp and not self.split_q_heads
            self.wq_b = ColumnParallelLinear(config.q_lora_rank,
                                            self.n_heads * self.head_dim,
                                            bias=False,
                                            quant_config=config.quant_config,
                                            tp_size=1 if replicate_q_b else self.attn_tp_size,
                                            tp_rank=0 if replicate_q_b else self.attn_tp_rank,
                                            prefix=f"{prefix}.wq_b",
                                            )
            self.wkv = ReplicatedLinear(self.dim,
                                        self.head_dim,
                                        params_dtype=torch.bfloat16,
                                        quant_config=config.quant_config,
                                        prefix=f"{prefix}.wkv",
                                        )
            self.kv_norm = DeepseekV41RMSNorm(self.head_dim, self.eps)

        if runs_mla:
            # consider oproj_tp
            if self.low_latency_tp and self.compress_ratio > 0:
                wo_tp_size = self.attn_tp_size
                wo_tp_rank = self.attn_tp_rank
            elif self.oproj_tp_size == 1:
                wo_tp_size = self.attn_tp_size
                wo_tp_rank = self.comm_manager.get_rank("attn_tp_group") if self.attn_tp_size > 1 else 0
            else:
                wo_tp_size = self.oproj_tp_size
                wo_tp_rank = self.comm_manager.get_rank("oproj_tp_group")
            quant_config = config.quant_config if self.mm_quant_mode in (
                "w8a8mxfloat8", "w8a8hifloat8") else None
            self.wo_a = ColumnParallelLinear(self.n_heads * self.head_dim // self.n_groups,
                                            self.n_groups * self.o_lora_rank,
                                            params_dtype=torch.bfloat16,
                                            bias=False,
                                            quant_config=quant_config,
                                            tp_size=wo_tp_size,
                                            tp_rank=wo_tp_rank,
                                            prefix=f"{prefix}.wo_a",
                                            )
            self.wo_b = RowParallelLinear(self.n_groups * self.o_lora_rank,
                                        self.dim,
                                        tp_size=wo_tp_size,
                                        tp_rank=wo_tp_rank,
                                        bias=False,
                                        input_is_parallel=True,
                                        quant_config=config.quant_config,
                                        prefix=f"{prefix}.wo_b",
                                        )
        self.softmax_scale = self.head_dim ** -0.5

        self.max_position_embeddings = get_max_position_embeddings(self.infer_config)
        self.original_seq_len = config.max_seq_len

        self.block_size = self.infer_config.scheduler_config.block_size

        self.compressor = None
        self.indexer = None
        if self.is_kv_source and runs_indexer:
            self.compressor = Compressor(config, self.infer_config, layer_idx, self.compress_ratio,
                                         head_dim=self.head_dim, prefix=f"{prefix}.compressor",
                                         comm_manager=self.comm_manager, **kwargs)
        if self.is_index_source and runs_indexer:
            self.indexer = Indexer(config, self.infer_config, layer_idx, self.compress_ratio,
                                   prefix=f"{prefix}.indexer", comm_manager=self.comm_manager,
                                   **kwargs)
        import custom_ops  # Registers the repository's KV quantization writer.
        self.sparse_attn_ops = torch.ops.cann_ops_transformer.ds41.mixed_quant_sparse_flash_mla

        self.attn_prologue_backend = None
        self.attn_epilogue_backend = None

    def apply_rope(self, x, attn_metadata, inverse=False):
        """Apply interleaved RoPE to the tail of a packed [T, N, D] tensor."""
        rope_key = "win" if self.attention_type == "win" else "comp"
        cos_sin = attn_metadata["cos_sin"]
        cos, sin = cos_sin[rope_key]
        if inverse:
            sin = cos_sin[f"{rope_key}_neg_sin"]
        torch.ops.cann_ops_transformer.inplace_partial_rotary_mul(
            x.unsqueeze(2), cos, sin,
            rotary_mode="interleave",
            partial_slice=self.partial_slice,
        )
        return x

    def compute_win_cache(self, x: torch.Tensor, kv_cache: KVCache, attn_metadata):
        is_ced_prefill_tail = attn_metadata.get("is_ced_prefill_tail", False)
        if not attn_metadata["is_prefill"] and self.attn_prologue_backend is not None:
            backend = self.attn_prologue_backend
            cos, sin = attn_metadata["projection_rope"][backend.rope_key]
            qr, q = backend.run(x, cos, sin, attn_metadata["cache_slot_mapping"]["win_kv"],
                                kv_cache.win_kv, attn_metadata.get("prologue_rope"))
            return kv_cache.win_kv, qr, q
        if attn_metadata["is_prefill"] and self.cp_size > 1 and not is_ced_prefill_tail:
            return self.compute_win_cache_cp(x, kv_cache, attn_metadata)
        # The recipe Linear modules handle their own weight/activation quantization.
        # Keep normalized qr in BF16 for the Indexer; quantize KV only when writing cache.
        qr = self.q_norm(self.wq_a(x))
        q = self.wq_b(qr).unflatten(-1, (self.q_num_heads, self.head_dim))
        kv = self.kv_norm(self.wkv(x)).unsqueeze(1)
        q = self.apply_rope(q, attn_metadata)
        kv = self.apply_rope(kv, attn_metadata)

        if is_ced_prefill_tail and self.cp_size > 1:
            # CP tail only when layer_idx > ced_boundary: update win cache for prefill attn; update win kv for decode
            win_kv = attn_metadata["full_kv_cache"]
            self.update_win_kv(kv, attn_metadata["cache_slot_mapping"]["full_kv"], win_kv)
            self.update_decode_win_kv_tail(kv, attn_metadata, kv_cache)
            return win_kv, qr, q

        self.update_win_kv(kv, attn_metadata["cache_slot_mapping"]["win_kv"], kv_cache.win_kv)
        win_kv = kv_cache.win_kv
        if attn_metadata["is_prefill"] and not is_ced_prefill_tail:
            # The persistent SWA pages only retain the tail; early prefill queries
            # need the full current prompt. This temporary buffer is reused by layers.
            win_kv = attn_metadata["full_kv_cache"]
            self.update_win_kv(kv, attn_metadata["cache_slot_mapping"]["full_kv"], win_kv)
        return win_kv, qr, q

    def compute_win_cache_cp(self, x: torch.Tensor, kv_cache: KVCache, attn_metadata):
        """Write this rank's window rows, then exchange the tail window of every segment.

        Each segment attends to the window that ends inside the previous segment, which lives on
        another rank, so the quantized tail rows are gathered and written into the temporary cache.
        """
        qr = self.q_norm(self.wq_a(x))
        q = self.wq_b(qr).unflatten(-1, (self.q_num_heads, self.head_dim))
        kv = self.kv_norm(self.wkv(x)).unsqueeze(1)
        q = self.apply_rope(q, attn_metadata)
        kv = self.apply_rope(kv, attn_metadata)

        win_kv = attn_metadata["full_kv_cache"]
        # Row gather and the zigzag restore have no fp8 kernels, so the rows travel as bytes.
        cache_rows = win_kv.view(-1, win_kv.shape[-1]).view(torch.uint8)
        tail_rows = []
        for zigzag_flag, kv_seg in zip(("prev", "next"), kv.chunk(2, dim=0)):
            seg_metadata = attn_metadata[zigzag_flag]
            own_slots = seg_metadata["slot_mapping_seg"].long()
            self.update_win_kv(kv_seg, own_slots, win_kv)
            tail_rows.append(self.take_window_tails(cache_rows, own_slots, seg_metadata))

        all_win = gather_cp_segments(
            torch.cat(tail_rows, dim=0), attn_metadata["cp_metadata"],
            self.comm_manager.get_group("cp_group"))
        batch_size = attn_metadata["cp_metadata"]["batch_size"]
        all_win = all_win.view(win_kv.dtype).view(-1, batch_size, self.window_size, win_kv.shape[-1])
        for zigzag_flag in ("prev", "next"):
            seg_metadata = attn_metadata[zigzag_flag]
            if seg_metadata["is_start"]:
                continue
            scatter_cache_rows(
                win_kv, seg_metadata["slot_mapping_pre_win"],
                all_win[seg_metadata["segment_idx"] - 1].flatten(0, 1))
        if has_cp_decode_requests(attn_metadata["cp_metadata"]):
            self.update_decode_win_kv(all_win, attn_metadata, kv_cache)
        return win_kv, qr, q

    def take_window_tails(self, cache_rows, own_slots, seg_metadata):
        """Last window_size rows this segment holds for every request, zero padded when shorter."""
        tails, offset = [], 0
        for segment_len, cur_kv_len in zip(seg_metadata["segment_lens"], seg_metadata["cur_kv_len"]):
            slots = own_slots[offset:offset + segment_len]
            offset += segment_len
            if cur_kv_len >= self.window_size:
                tails.append(cache_rows.index_select(0, slots[cur_kv_len - self.window_size:cur_kv_len]))
            else:
                rows = cache_rows.index_select(0, slots[:cur_kv_len])
                tails.append(F.pad(rows, (0, 0, 0, self.window_size - cur_kv_len)))
        return torch.cat(tails, dim=0)

    def update_decode_win_kv(self, all_win, attn_metadata, kv_cache: KVCache):
        """Keep the window of the last valid tokens in the persistent cache of the decoding rank."""
        cp_metadata = attn_metadata["cp_metadata"]
        win_slots = cp_metadata["slot_mapping_last_win"]
        last_wins, slots = [], []
        for request in cp_metadata["owner_request_indices"].tolist():
            last_wins.append(pick_request_tail(all_win, cp_metadata, request, self.window_size))
            slots.append(win_slots[request * self.window_size:(request + 1) * self.window_size])
        scatter_cache_rows(kv_cache.win_kv, torch.cat(slots, dim=0), torch.cat(last_wins, dim=0))

    def update_decode_win_kv_tail(self, kv, attn_metadata, kv_cache: KVCache):
        """Write requests' CED tail window into the persistent decode win_kv.
        KV is in TND format without padding on request.
        """
        cp_metadata = attn_metadata["cp_metadata"]
        if not has_cp_decode_requests(cp_metadata):
            return
        win_slots = cp_metadata["slot_mapping_last_win"]
        rows = kv.index_select(0, attn_metadata["ced_tail_decode_row_idx"])
        slots = win_slots.index_select(0, attn_metadata["ced_tail_decode_slot_idx"])
        self.update_win_kv(rows, slots, kv_cache.win_kv)

    def update_win_kv(self, kv, slot_mapping, cache):
        torch.ops.custom.kv_compress_epilog_v2(
            cache=cache.view(-1, cache.shape[-1]),
            x=kv.view(-1, self.head_dim),
            slot_mapping=slot_mapping.view(-1),
            quant_group_size=MXFP4_SCALE_GROUP_SIZE,
            quant_mode="mxfp8_bf16",
            round_scale=True,
        )

    def get_runtime_cmp_cache(self, attn_metadata, kv_cache: KVCache):
        """Offline CP prefill reads the full-length temporary compressed cache."""
        tmp_cache = get_cp_tmp_cache(attn_metadata, self.compress_ratio)
        if tmp_cache is not None:
            return tmp_cache["cmp_cache"]
        return kv_cache.cmp_cache

    def compute_comp_kv(self, x: torch.Tensor, qr: torch.Tensor, kv_cache: KVCache, attn_metadata, is_prefill, offset):
        if self.is_kv_source:
            latent = self.compressor(x, attn_metadata, is_prefill, kv_cache)
            # calc & store comp_idx, store index_cache if latent
            comp_idx = self.indexer(x, qr, attn_metadata, latent, kv_cache, offset)
            kv_cache.shared_idx = comp_idx

        elif self.is_index_source_kv_share:
            # calc & store comp_idx
            comp_idx = self.indexer(x, qr, attn_metadata, None, kv_cache, offset)
            kv_cache.shared_idx = comp_idx

        else:
            comp_idx = kv_cache.shared_idx

        return self.get_runtime_cmp_cache(attn_metadata, kv_cache), comp_idx

    def _fa_metadata_key(self):
        """Select the FA kernel metadata variant matching this layer's Q head count."""
        if self.split_q_heads:
            return f"{self.attention_type}_h{self.q_num_heads}_metadata"
        return f"{self.attention_type}_metadata"

    def prepare_fa_kwargs(
        self,
        q: torch.Tensor,
        win_kv: torch.Tensor,
        cmp_kv: Optional[torch.Tensor],
        cmp_sparse_indices: Optional[torch.Tensor],
        attn_metadata: Dict,
        is_prefill: bool,
    ):
        # V4.1 ratio 0 is window-only; ratio 1 still has indexed shared KV.
        has_cmp_kv = self.compress_ratio > 0
        is_ced_prefill_tail = attn_metadata.get("is_ced_prefill_tail", False)
        if is_ced_prefill_tail:
            # CP scatters KV across ranks, so the tail window is gathered into a per-rank
            # scratch buffer (full_kv); non-CP already has it in the persistent win_kv.
            win_key = "full_kv" if self.cp_size > 1 else "win_kv"
        else:
            win_key = "full_kv" if is_prefill else "win_kv"

        attn_kwargs = {
            "q": q,
            "ori_kv": win_kv.view(torch.uint8),
            "ori_sparse_indices": attn_metadata["win_sparse_indices"],
            "ori_block_table": attn_metadata["block_table"][win_key],
            "cu_seqlens_q": attn_metadata["cu_seq_lens_q"],
            "seqused_q": None,
            "seqused_ori_kv": attn_metadata["actual_seq_k"],
            "ori_topk_length": attn_metadata["win_topk_length"],
            "sinks": self.attn_sink.detach(),  # The DSL ABI requires a plain Tensor.
            "quant_mode": 1,
            "softmax_scale": self.softmax_scale,
            "layout_q": "TND",
            "layout_kv": "PA_BBND",
            "return_softmax_lse": False,
            "metadata": attn_metadata["kernel_metadata"][self._fa_metadata_key()],
        }
        if has_cmp_kv:
            # Preserve shared_idx; only the FA input uses zero-based [T, 1, K] indices.
            cmp_sparse_indices = cmp_sparse_indices.reshape(q.shape[0], 1, cmp_sparse_indices.shape[-1])
            cmp_sparse_indices = F.pad(
                cmp_sparse_indices, (0, self.config.index_topk - cmp_sparse_indices.shape[-1]), value=-1)
            ratio_key = str(self.compress_ratio)
            attn_kwargs.update({
                "cmp_kv": cmp_kv,
                "cmp_sparse_indices": cmp_sparse_indices,
                "cmp_block_table": get_cmp_block_table(attn_metadata, self.compress_ratio),
                "seqused_cmp_kv": attn_metadata["compressed_seq_lens"][ratio_key],
            })
            attn_kwargs["cmp_topk_length"] = attn_metadata["cmp_topk_length_by_ratio"][ratio_key]
        if self.split_q_heads:
            # Mode 4 accepts the existing packed KV records.
            attn_kwargs["quant_mode"] = 4
        return attn_kwargs

    def sparse_attn(self, q, win_kv, cmp_kv, cmp_sparse_indices, attn_metadata, is_prefill):
        if is_prefill and self.cp_size > 1 and not attn_metadata.get("is_ced_prefill_tail", False):
            if self.layer_idx == 0:
                wait_event(self.enable_multi_streams, attn_metadata["metadata_event"], 1)
            # The two zigzag segments see different causal ranges, so each runs with its own metadata.
            q_prev, q_next = q.chunk(2, dim=0)
            if cmp_sparse_indices is None:
                idx_prev, idx_next = None, None
            else:
                idx_prev, idx_next = cmp_sparse_indices.chunk(2, dim=0)
            o_prev = self.sparse_attn_ops(**self.prepare_fa_kwargs(
                q_prev, win_kv, cmp_kv, idx_prev, attn_metadata["prev"], is_prefill))[0]
            o_next = self.sparse_attn_ops(**self.prepare_fa_kwargs(
                q_next, win_kv, cmp_kv, idx_next, attn_metadata["next"], is_prefill))[0]
            output = torch.cat([o_prev, o_next], dim=0)
            return self.select_local_attn_heads(output)
        fa_kwargs = self.prepare_fa_kwargs(q, win_kv, cmp_kv, cmp_sparse_indices, attn_metadata, is_prefill)
        is_ced_prefill_tail = attn_metadata.get("is_ced_prefill_tail", False)
        if self.layer_idx == 0 or (is_ced_prefill_tail and self.layer_idx == self.ced_boundary + 1):
            wait_event(self.enable_multi_streams, attn_metadata["metadata_event"], 1)
        return self.select_local_attn_heads(self.sparse_attn_ops(**fa_kwargs)[0])

    def select_local_attn_heads(self, output):
        if not self.low_latency_tp:
            return output
        if self.split_q_heads:
            return output.contiguous()
        start = self.attn_tp_rank * self.num_heads_per_rank
        return output[:, start:start + self.num_heads_per_rank].contiguous()

    def _native_mqsmla_ops(self):
        if self._native_mqsmla_entry is None:
            self._native_mqsmla_entry = _load_native_mqsmla_entry()
        return self._native_mqsmla_entry

    def sparse_attn_low_latency(self, q, win_kv, cmp_kv, cmp_sparse_indices, attn_metadata, is_prefill):
        if self.is_index_source and not self.li_on_mla_card:
            wait_event(True, attn_metadata["attention_events"]["separate_mla"], MLA_EVENT_DONE)
        fa_kwargs = self.prepare_fa_kwargs(q, win_kv, cmp_kv, cmp_sparse_indices, attn_metadata, is_prefill)
        if self.split_q_heads:
            # Mode-4 DSL FA returns this rank's local heads directly; the sink
            # parameter already carries the matching per-rank heads.
            fa_kwargs["sinks"] = self.attn_sink.detach()
            return self._native_mqsmla_ops()[0](**fa_kwargs)[0]
        fa_kwargs["sinks"] = self.full_attn_sink if self.attn_tp_size > 1 else self.attn_sink.detach()
        return self.select_local_attn_heads(self.sparse_attn_ops(**fa_kwargs)[0])

    def attn_post(
        self,
        o: torch.Tensor,
        attn_metadata: Optional[Dict] = None,
        is_dspark: bool = False,
    ):
        '''
        oproj_tp: split on group dim, o: [B, S, G, N, D/G] -> [B, S, G/tp_size, N, D/G]
        transpose to make the split dim to be the primary
        split o_a on group dim (batch); split o_b on group dim (reduce)
        '''
        if self.attn_epilogue_backend is not None and (is_dspark or not attn_metadata["is_prefill"]):
            rope = attn_metadata["dspark_epilogue_rope"] if is_dspark else None
            x = self.attn_epilogue_backend.run(o, attn_metadata, rope=rope)
            if (self.low_latency_tp and self.attn_group_name == "attn_tp_group"
                    and "mhc_contexts" not in attn_metadata):
                dist.all_reduce(x, group=self.comm_manager.get_group("oproj_tp_group"))
            return x

        num_tokens = o.shape[0]
        if is_dspark:
            rope_slices = attn_metadata["dspark_rope_slices"]
            draft_cos, _ = rope_slices["draft"]
            draft_neg_sin = rope_slices["draft_neg_sin"]
            o = self._apply_win_rope(o, (draft_cos, draft_neg_sin))
        else:
            o = self.apply_rope(o, attn_metadata, inverse=True)
        o = o.view(num_tokens, self.num_groups_per_rank, -1).to(torch.bfloat16)
        if self.mm_quant_mode == "w8a8hifloat8":
            o = torch_npu.npu_dtype_cast(o, dtype=torch_npu.hifloat8)

        local_num_tokens = num_tokens
        if self.oproj_tp_size > 1 and self.attn_tp_size == 1:
            oproj_max_tokens = attn_metadata.get("oproj_max_tokens", None)
            if attn_metadata["is_prefill"] and oproj_max_tokens is not None:
                o = F.pad(o, (0, 0, 0, 0, 0, oproj_max_tokens - num_tokens))
                num_tokens = oproj_max_tokens
            # [num_tokens, tp_size, G/tp_size, ND/G] -> [tp_size, BS, G/tp_size, ND/G]
            o = o.view(num_tokens, self.oproj_tp_size, self.num_groups_per_rank // self.oproj_tp_size, -1)
            o = o.transpose(1, 0).contiguous().view(-1)
            all2all_output = torch.empty_like(o)
            dist.all_to_all_single(all2all_output, o,
                                   group=self.comm_manager.get_group("oproj_tp_group"))
            o = all2all_output.view(self.oproj_tp_size * num_tokens,
                                    self.num_groups_per_rank // self.oproj_tp_size, -1)

        # o_a_proj
        if self.mm_quant_mode == "w8a8mxfloat8":
            o, o_scale = torch_npu.npu_dynamic_mx_quant(o, dst_type=torch.float8_e4m3fn)
            o = torch_npu.npu_transpose_quant_batchmatmul(o, self.wo_a.weight, dtype=torch.bfloat16,
                                                            x1_scale=o_scale.view(torch.float8_e8m0fnu),
                                                            x2_scale=self.wo_a.weight_scale.view(torch.float8_e8m0fnu),
                                                            group_sizes=(0, 0, 32), perm_x1=(1, 0, 2),
                                                            perm_x2=(0, 1, 2), perm_y=(1, 0, 2))
        elif self.mm_quant_mode == "w8a8hifloat8":
            o = torch_npu.npu_transpose_quant_batchmatmul(o, self.wo_a.weight, dtype=torch_npu.hifloat8,
                                                            x1_scale=self.wo_a.x_scale,
                                                            x2_scale=self.wo_a.weight_scale,
                                                            group_sizes=(0, 0, 0), perm_x1=(1, 0, 2),
                                                            perm_x2=(0, 1, 2), perm_y=(1, 0, 2),
                                                            batch_split_factor=1,
                                                            x1_dtype=torch_npu.hifloat8,
                                                            x2_dtype=torch_npu.hifloat8)
        else:
            o = torch_npu.npu_transpose_batchmatmul(o, self.wo_a.weight, perm_x1=(1, 0, 2), perm_y=(1, 0, 2))
        if self.oproj_tp_size > 1 and self.attn_tp_size == 1:
            # [oproj_tp_size, num_tokens, num_groups_per_rank // oproj_tp_size * o_lora_rank]
            o = o.view(self.oproj_tp_size, num_tokens, -1)
        else:
            o = o.view(num_tokens, -1)

        # o_b_proj
        x = self.wo_b(o)

        if self.low_latency_tp:
            if not self.use_separate_mla and "mhc_contexts" not in attn_metadata:
                dist.all_reduce(x, group=self.comm_manager.get_group("oproj_tp_group"))
        elif self.oproj_tp_size > 1:
            # [oproj_tp_size, num_tokens, dim] --> [oproj_tp_size * num_tokens, dim]
            x = x.view(self.oproj_tp_size * num_tokens, -1)
            reduce_scatter_output = torch.empty((num_tokens, x.shape[-1]), dtype=x.dtype, device=x.device)
            dist.reduce_scatter_tensor(reduce_scatter_output, x,
                                       group=self.comm_manager.get_group("oproj_tp_group"))
            x = reduce_scatter_output.view(num_tokens, x.shape[-1])

            # trim tokens if padded in prefill
            if attn_metadata["is_prefill"] and (local_num_tokens < num_tokens):
                x = x[:local_num_tokens]
        return x

    def load_attn_sink(self, param, loaded_weight):
        if self.local_q_heads:
            shard = loaded_weight
        else:
            rank = self.attn_tp_rank if self.low_latency_tp else 0
            shard = loaded_weight.narrow(0, rank * self.num_heads_per_rank, self.num_heads_per_rank)
        default_weight_loader(param, shard)

    def separate_mla_send_recv(self, tensor, is_prefill, payload: _MlaMessage):
        group = self.comm_manager.get_group("separate_mla_pair")
        peer = self.separate_mla_peer_rank
        if is_prefill:
            sender = self.is_mla_rank if self.li_on_mla_card else not self.is_mla_rank
            dist.broadcast(tensor, src=self.global_rank if sender else peer, group=group)
            return

        if self.li_on_mla_card:
            is_prologue = payload in (SEPARATE_MLA_PROLOG, SEPARATE_MLA_PROLOG_KV)
            send = not self.is_mla_rank if is_prologue else self.is_mla_rank
            stride = SEPARATE_MLA_TAG_STRIDE
        else:
            send = not self.is_mla_rank
            stride = 2  # Only paged KV and indices cross ranks in this mode.
        tag = self.layer_idx * stride + payload.tag_offset
        if send:
            dist.send(tensor, dst=peer, group=group, tag=tag)
        else:
            dist.recv(tensor, src=peer, group=group, tag=tag)

    def separate_mla_send(self, tensor, attn_metadata, is_prefill, payload: _MlaMessage):
        separate_mla_events = attn_metadata["attention_events"]["separate_mla"]
        record_event(True, separate_mla_events, payload.ready_event)
        record_stream(True, tensor, self.separate_mla_stream)
        with npu_stream_switch(True, self.separate_mla_stream):
            wait_event(True, separate_mla_events, payload.ready_event)
            self.separate_mla_send_recv(tensor, is_prefill, payload)
            record_event(True, separate_mla_events, MLA_EVENT_DONE)

    def process_li_rank_inputs(self, x, attn_metadata, is_prefill, kv_cache):
        """Receive new paged KV rows and, for paged attention, the source indices."""
        separate_mla_events = attn_metadata["attention_events"]["separate_mla"]
        indices = (torch.empty((x.shape[0], self.config.index_topk), dtype=torch.int32, device=x.device)
                   if self.is_index_source and not attn_metadata.get("use_mega_mla_continuous", False) else None)
        # The receiver reuses the KV event to mark its input/buffer readiness.
        record_event(True, separate_mla_events, SEPARATE_MLA_KV.ready_event)
        # Sequential None-scope pairs: the exclusion closes around the KV write so it stays fusable.
        _super_kernel_scope_begin(None, self.enable_sk_attn)
        with npu_stream_switch(True, self.separate_mla_stream):
            wait_event(True, separate_mla_events, SEPARATE_MLA_KV.ready_event)
            if self.is_kv_source:
                slots = attn_metadata['slot_mapping'][f'c{self.compress_ratio}a_cmp_kv']
                kv = x.new_empty((slots.numel(), self.head_dim))
                if kv.numel():
                    self.separate_mla_send_recv(kv, is_prefill, SEPARATE_MLA_KV)
                    _super_kernel_scope_end(None, self.enable_sk_attn)
                    write_compressed_kv(kv, slots, kv_cache.cmp_cache)
                    _super_kernel_scope_begin(None, self.enable_sk_attn)
            # Index-source layers receive fresh indices; other layers use None and reuse cached indices.
            if indices is not None:
                self.separate_mla_send_recv(indices, is_prefill, SEPARATE_MLA_INDICES)
            record_event(True, separate_mla_events, MLA_EVENT_DONE)
        _super_kernel_scope_end(None, self.enable_sk_attn)
        if indices is not None:
            record_stream(True, indices, self.separate_mla_stream)
        return indices

    def attention_prolog_mla_rank(self, x, attn_metadata, is_prefill, kv_cache):
        if self.is_index_source:
            kv_cache.shared_idx = self.process_li_rank_inputs(x, attn_metadata, is_prefill, kv_cache)
        win_kv, _, q = self.compute_win_cache(x, kv_cache, attn_metadata)
        return win_kv, q

    def attention_prolog_li_rank(self, x, attn_metadata, is_prefill, kv_cache):
        if not self.is_index_source:
            return
        if is_prefill:
            qr = self.q_norm(self.wq_a(x))
            latent = None
            if self.is_kv_source:
                latent = self.compress_and_send_kv(x, attn_metadata, True, kv_cache)
            indices = self.indexer(x, qr, attn_metadata, latent, kv_cache)
        else:
            indices = self.decode_indexer(x, attn_metadata, kv_cache)
        if self.use_mega_mla:
            kv_cache.shared_idx = indices
        self.separate_mla_send(indices, attn_metadata, is_prefill, SEPARATE_MLA_INDICES)
        wait_event(True, attn_metadata["attention_events"]["separate_mla"], MLA_EVENT_DONE)

    def decode_indexer(self, x, attn_metadata, kv_cache):
        """Overlap Q/W preparation with compressed KV and Indexer K updates."""
        fused_indexer = self.indexer.fused
        if fused_indexer is not None:
            wait_event(self.enable_multi_streams, attn_metadata["metadata_event"], 2)
            if self.indexer.is_candidate_source:
                events = attn_metadata["attention_events"]["compressor"]
                main_stream = torch.npu.current_stream()
                record_event(True, events, 0)
                record_stream(True, x, self.compressor_stream)
                with npu_stream_switch(True, self.compressor_stream):
                    wait_event(True, events, 0)
                    latent = self.compress_and_send_kv(x, attn_metadata, False, kv_cache, events)
                    record_event(True, events, 2)
                record_stream(True, latent, main_stream)
                qr = self.q_norm(self.wq_a(x))
                indices = fused_indexer.run_full_index(
                    x, qr, latent, attn_metadata, kv_cache, latent_ready_events=events)
                wait_event(True, events, 2)
                return indices
            return fused_indexer.run_reindex(x, attn_metadata, kv_cache)
        attention_events = attn_metadata["attention_events"]
        use_fused_prolog_qw = self.indexer.use_fused_prolog_qw
        if not use_fused_prolog_qw:
            main_stream = torch.npu.current_stream()
            record_event(True, attention_events["indexer_weights"], 0)
            record_stream(True, x, self.indexer_weights_stream)
            with npu_stream_switch(True, self.indexer_weights_stream):
                wait_event(True, attention_events["indexer_weights"], 0)
                weights = self.indexer.prepare_weights(x)
                record_event(True, attention_events["indexer_weights"], 1)
            record_stream(True, weights, main_stream)
        _super_kernel_scope_begin(None, self.enable_sk_attn)
        if self.is_kv_source:
            record_event(True, attention_events["compressor"], 0)
            record_stream(True, x, self.compressor_stream)
            with npu_stream_switch(True, self.compressor_stream):
                wait_event(True, attention_events["compressor"], 0)
                latent = self.compress_and_send_kv(x, attn_metadata, False, kv_cache)
                self.indexer.update_indexer_cache(latent, attn_metadata, kv_cache)
                record_event(True, attention_events["compressor"], 1)
        qr = self.q_norm(self.wq_a(x))
        cos, sin = attn_metadata["cos_sin"]["comp"]
        if use_fused_prolog_qw:
            q, q_scale, weights = OpKernel.indexer_prolog_qw(self.indexer, x, qr, cos, sin)
        else:
            q, q_scale = self.indexer.prepare_query(qr, cos, sin)
            wait_event(True, attention_events["indexer_weights"], 1)
        if self.is_kv_source:
            wait_event(True, attention_events["compressor"], 1)
        _super_kernel_scope_end(None, self.enable_sk_attn)
        return self.indexer.select_indices(q, q_scale, weights, attn_metadata, kv_cache)

    def needs_peer_paged_inputs(self, metadata):
        if not self.tp8_reuse_enabled:
            return False
        if not metadata.get("use_mega_mla_continuous", False):
            return True
        # Fused DSpark always pads target decode to [batch, next_n + 1].
        # Otherwise keep the peer's KV history for a possible odd-row fallback.
        return self.is_kv_source and not self.infer_config.speculative_config.enable_drafter_fused_decode

    def compress_and_send_kv(self, x, attn_metadata, is_prefill, kv_cache, latent_ready_events=None):
        kv, latent = self.compressor.compressor_prolog(
            x, attn_metadata, kv_cache, latent_ready_events=latent_ready_events,
        )
        if kv.numel():
            if not self.li_on_mla_card or self.needs_peer_paged_inputs(attn_metadata):
                self.separate_mla_send(kv.contiguous(), attn_metadata, is_prefill, SEPARATE_MLA_KV)
            if self.use_mega_mla or self.li_on_mla_card:
                slots = attn_metadata['slot_mapping'][f'c{self.compress_ratio}a_cmp_kv']
                write_compressed_kv(kv, slots, kv_cache.cmp_cache)
        return latent

    def send_decode_prologue(self, x, metadata, cache):
        backend = self.attn_prologue_backend
        if backend is not None:
            cos, sin = metadata["projection_rope"][backend.rope_key]
            rows, _, q = backend.run_staged(x, cos, sin, metadata.get("prologue_rope"))
        else:
            # Form contiguous packed rows without scattering into the peer's unused cache.
            qr = self.q_norm(self.wq_a(x))
            q = self.apply_rope(self.wq_b(qr).unflatten(-1, (self.q_num_heads, self.head_dim)), metadata)
            kv = self.apply_rope(self.kv_norm(self.wkv(x)).unsqueeze(1), metadata)
            rows = cache.win_kv.new_empty((x.shape[0], cache.win_kv.shape[-1]))
            slots = torch.arange(x.shape[0], dtype=torch.int64, device=x.device)
            self.update_win_kv(kv, slots, rows)
            rows = rows.view(torch.uint8)
        self.separate_mla_send(rows.contiguous(), metadata, False, SEPARATE_MLA_PROLOG_KV)
        self.separate_mla_send(q.contiguous(), metadata, False, SEPARATE_MLA_PROLOG)

    def recv_decode_prologue(self, x, metadata, cache):
        window = cache.win_kv.view(torch.uint8)
        q = x.new_empty((x.shape[0], self.q_num_heads, self.head_dim))
        rows = window.new_empty((x.shape[0], window.shape[-1]))
        slots = metadata["cache_slot_mapping"]["win_kv"]
        events = metadata["attention_events"]["separate_mla"]
        record_event(True, events, SEPARATE_MLA_PROLOG.ready_event)
        with npu_stream_switch(True, self.separate_mla_stream):
            wait_event(True, events, SEPARATE_MLA_PROLOG.ready_event)
            self.separate_mla_send_recv(rows, False, SEPARATE_MLA_PROLOG_KV)
            scatter_cache_rows(window, slots, rows)
            self.separate_mla_send_recv(q, False, SEPARATE_MLA_PROLOG)
            record_event(True, events, MLA_EVENT_PROLOG_READY)
        for tensor in (q, rows, slots):
            record_stream(True, tensor, self.separate_mla_stream)
        return q

    def prepare_li_on_mla_card(self, x, metadata, is_prefill, cache):
        if is_prefill:
            window, qr, q = self.compute_win_cache(x, cache, metadata)
        else:
            q = self.recv_decode_prologue(x, metadata, cache)
            window, qr = cache.win_kv, None
        if self.is_index_source:
            if is_prefill:
                latent = self.compress_and_send_kv(x, metadata, True, cache) if self.is_kv_source else None
                indices = self.indexer(x, qr, metadata, latent, cache)
            else:
                indices = self.decode_indexer(x, metadata, cache)
            cache.shared_idx = indices.contiguous()
            if self.tp8_reuse_enabled and not metadata.get("use_mega_mla_continuous", False):
                self.separate_mla_send(cache.shared_idx, metadata, is_prefill, SEPARATE_MLA_INDICES)
        if not is_prefill:
            wait_event(True, metadata["attention_events"]["separate_mla"], MLA_EVENT_PROLOG_READY)
        return window, q

    def forward_li_on_mla_card(self, x, metadata, is_prefill, cache):
        paired_prologue = not is_prefill and (
            self.is_index_source or not metadata.get("use_mega_mla_continuous", False)
        )
        if self.is_mla_rank:
            window, q = self.prepare_li_on_mla_card(x, metadata, is_prefill, cache)
            out = self.sparse_attn_low_latency(q, window, cache.cmp_cache, cache.shared_idx, metadata, is_prefill)
            output = self.attn_post(out, metadata)
        else:
            if paired_prologue:
                self.send_decode_prologue(x, metadata, cache)
            if self.needs_peer_paged_inputs(metadata):
                cache.shared_idx = self.process_li_rank_inputs(x, metadata, is_prefill, cache)
            output = torch.zeros_like(x)
        if "mhc_contexts" not in metadata:
            dist.all_reduce(output, group=self.comm_manager.get_group("oproj_tp_group"))
        if self.tp8_reuse_enabled or (paired_prologue and not self.is_mla_rank):
            wait_event(True, metadata["attention_events"]["separate_mla"], MLA_EVENT_DONE)
        return output

    def forward_separate_mla(self, x, attn_metadata, is_prefill, kv_cache):
        if self.li_on_mla_card:
            return self.forward_li_on_mla_card(x, attn_metadata, is_prefill, kv_cache)
        if self.is_mla_rank:
            win_kv, q = self.attention_prolog_mla_rank(x, attn_metadata, is_prefill, kv_cache)
            o = self.sparse_attn_low_latency(
                q, win_kv, kv_cache.cmp_cache, kv_cache.shared_idx, attn_metadata, is_prefill,
            )
            output = self.attn_post(o, attn_metadata)
        else:
            self.attention_prolog_li_rank(x, attn_metadata, is_prefill, kv_cache)
            output = torch.zeros_like(x)
        # MLA shards contribute once; the same result reaches every MoE/mHC rank.
        if "mhc_contexts" not in attn_metadata:
            dist.all_reduce(output, group=self.comm_manager.get_group("oproj_tp_group"))
        return output

    def forward_with_mega_decode(
        self, x, attn_metadata=None, is_prefill=True, kv_cache=None, **kwargs,
    ):
        if attn_metadata is None or not attn_metadata.get("use_mega_mla_continuous", False):
            # TP8 Reuse runs full-head paged attention on each rank, then selects local heads for projection.
            return Attention.forward(self, x, attn_metadata, is_prefill, kv_cache, **kwargs)
        if self.is_mla_rank:
            output = self.forward_mega_decode(x, attn_metadata, kv_cache)
        else:
            output = self.forward_li_on_mla_card(x, attn_metadata, False, kv_cache)
        if self.gather_transfer_ready is not None:
            self.start_gathered_kv_transfer(attn_metadata, x.shape[0], kv_cache.cmp_cache)
        return output

    def start_gathered_kv_transfer(self, metadata, tokens, compressed):
        """Overlap the paired KV transfer with the source layer's mHC and MoE."""
        step = metadata["mega_mla_continuous_inputs"]
        if not self.is_mla_rank:
            from .modules.mega_mla_continuous import allocate_gathered_kv
            step["compressed"] = allocate_gathered_kv(compressed, tokens, self.config.index_topk)
        gathered, lengths = step["compressed"]
        done = metadata["attention_events"]["separate_mla"][MLA_EVENT_DONE]
        # Keep both transfers on the pair stream. Dynamo cannot trace isend/irecv by default.
        self.gather_transfer_ready.record()
        record_stream(True, gathered, self.separate_mla_stream)
        record_stream(True, lengths, self.separate_mla_stream)
        with npu_stream_switch(True, self.separate_mla_stream):
            self.gather_transfer_ready.wait()
            self.separate_mla_send_recv(gathered, False, SEPARATE_MLA_GATHER_KV)
            self.separate_mla_send_recv(lengths, False, SEPARATE_MLA_GATHER_LENGTHS)
            done.record()
        step["gather_done"] = done

    def forward_mega_decode(self, x, attn_metadata, kv_cache):
        backend = self.mega_mla_continuous_backend
        if self.low_latency_tp:
            if backend.is_producer:
                window, q = self.prepare_li_on_mla_card(x, attn_metadata, False, kv_cache)
                out = backend.produce(q, attn_metadata, window, kv_cache.cmp_cache, kv_cache.shared_idx)
                output = self.attn_post(self.select_local_attn_heads(out), attn_metadata)
                if self.needs_peer_paged_inputs(attn_metadata):
                    wait_event(True, attn_metadata["attention_events"]["separate_mla"], MLA_EVENT_DONE)
            else:
                output = backend.run(x, attn_metadata, kv_cache.win_kv)
            if "mhc_contexts" not in attn_metadata:
                dist.all_reduce(output, group=self.comm_manager.get_group("oproj_tp_group"))
            return output
        if self.layer_idx == 0 or (attn_metadata.get("is_ced_prefill_tail", False)
                                   and self.layer_idx == self.ced_boundary + 1):
            # Event 1 publishes sparse-attention metadata, as in sparse_attn.
            wait_event(self.enable_multi_streams, attn_metadata["metadata_event"], 1)
        if backend.is_producer:
            window, qr, q = self.compute_win_cache(x, kv_cache, attn_metadata)
            offset = attn_metadata["block_table"]["win_kv"].numel() * window.shape[1]
            compressed, indices = self.compute_comp_kv(x, qr, kv_cache, attn_metadata, False, offset)
            out = backend.produce(q, attn_metadata, window, compressed, indices)
            return self.attn_post(out, attn_metadata)
        return backend.run(x, attn_metadata, kv_cache.win_kv)

    def select_kv(self, cache, topk_ids, block_table, attn_metadata = None):
        # cache: [num_blocks, block_size, N, D]
        # topk_ids: [T, K] (or [T, 1, K])
        # block_table: block ids for the current request
        if cache is None or topk_ids is None or block_table is None:
            return None, None

        if cache.ndim < 3:
            raise ValueError(
                f"cache must have shape [num_blocks, block_size, N, D], got {tuple(cache.shape)}"
            )

        # The indexer may keep a singleton head dimension in its output.
        if topk_ids.ndim < 2:
            raise ValueError(
                f"topk_ids must have shape [T, K], got {tuple(topk_ids.shape)}"
            )
        topk_ids = topk_ids.reshape(topk_ids.shape[0], -1).to(device=cache.device)

        block_ids = block_table.reshape(-1).to(device=cache.device, dtype=torch.long)
        request_cache = cache.index_select(0, block_ids).reshape(-1, *cache.shape[2:])
        if attn_metadata:
            # win_kv
            safe_topk_ids = attn_metadata["win_topk_ids"]
            valid_mask = attn_metadata["win_topk_mask"]
        else:
            valid_mask = topk_ids >= 0
            safe_topk_ids = topk_ids.masked_fill(~valid_mask, 0).to(dtype=torch.long)
        gather_index = safe_topk_ids.reshape(-1, 1, 1).expand(
            -1, request_cache.shape[-2], request_cache.shape[-1]
        )
        selected_kv = torch.gather(request_cache, dim=0, index=gather_index)
        selected_kv = selected_kv.reshape(
            topk_ids.shape[0], topk_ids.shape[1], *request_cache.shape[1:]
        ) # T, K, D
        return selected_kv, valid_mask

    def forward(
        self,
        x: torch.Tensor,
        attn_metadata: Optional[Dict] = None,
        is_prefill: bool = True,
        kv_cache: Optional[KVCache] = None,
        **kwargs,
    ):
        if kv_cache is not None and kv_cache.layer_idx != self.layer_idx:
            raise RuntimeError("KVCache layer does not match Attention layer")
        if self.use_separate_mla:
            return self.forward_separate_mla(x, attn_metadata, is_prefill, kv_cache)
        if self.mega_mla_backend is not None and not is_prefill:
            attn_output = self.mega_mla_backend.run(self, x, attn_metadata, kv_cache)
            return self.attn_post(attn_output, attn_metadata)
        win_kv, qr, q = self.compute_win_cache(x, kv_cache, attn_metadata)
        is_ced_prefill_tail = attn_metadata.get("is_ced_prefill_tail", False)
        if is_ced_prefill_tail:
            win_key = "full_kv" if self.cp_size > 1 else "win_kv"
        else:
            win_key = "full_kv" if is_prefill else "win_kv"
        block_table = attn_metadata["block_table"][win_key]
        offset = block_table.numel() * win_kv.shape[1]
        compress_kv, compress_idxs = None, None
        if self.compress_ratio > 0:
            compress_kv, compress_idxs = self.compute_comp_kv(x, qr, kv_cache, attn_metadata, is_prefill, offset)
        o = self.sparse_attn(q, win_kv, compress_kv, compress_idxs, attn_metadata, is_prefill)
        x = self.attn_post(o, attn_metadata)

        return x


class DeepseekV41MegaGateMoE(MoE):
    """Replace only the gate computation, reusing the shared MoE forward path."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _compute_forward_gate(self, hidden_states, input_ids=None, image_mask=None, *, is_prefill=False,
                              gate_topk_fn=None):
        x = hidden_states.reshape(-1, hidden_states.shape[-1]).contiguous()
        image_bias = self.gate.bias_vl if image_mask is not None else None
        mask = image_mask.view(-1) if image_bias is not None else None
        ep_rank = self.comm_manager.get_rank("moe_ep_group") if self.moe_ep_size > 1 else 0
        topk_idx, topk_weight = _mega_gate_gemm(
            x, self.gate.weight, self.gate.e_score_correction_bias, image_bias, mask,
            self.top_k, float(self.routed_scaling_factor), ep_rank, self.scoring_func,
        )
        return topk_idx, topk_weight, None


class DeepseekV41DecoderLayer(nn.Module):
    def __init__(
        self,
        config: DeepseekV41Config,
        infer_config: InferenceConfig,
        comm_manager: CommManager = None,
        layer_idx: int = 0,
        prefix: str = "",
        engram_layout: EngramLayout = None,
        is_dspark: bool = False,
        enable_mega_mhc: bool = False,
        **kwargs,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.infer_config = infer_config
        self.comm_manager = comm_manager
        self.hidden_size = config.hidden_size
        self.enable_superkernel = bool(infer_config.model_config.custom_params.get("enable_superkernel", False))
        sk_attn_exclude_layer_ids = infer_config.model_config.custom_params.get("sk_attn_exclude_layer_ids", None)
        self.sk_attn_enabled = self.enable_superkernel and (
            sk_attn_exclude_layer_ids is None or layer_idx not in sk_attn_exclude_layer_ids)
        self.sk_attn_disabled = self.enable_superkernel and (
            sk_attn_exclude_layer_ids is not None and layer_idx in sk_attn_exclude_layer_ids)
        if not is_dspark:
            self.attn = Attention(
                config=config,
                infer_config=self.infer_config,
                comm_manager=self.comm_manager,
                layer_idx=layer_idx,
                prefix=f"{prefix}.attn",
                sk_attn_enabled=self.sk_attn_enabled,
                **kwargs)

        n_routed_experts = int(config.n_routed_experts)
        num_experts_per_tok = int(config.num_experts_per_tok)
        if layer_idx >= config.num_hidden_layers:
            n_routed_experts = int(getattr(config, "dspark_n_routed_experts", 0) or 0) or n_routed_experts
            num_experts_per_tok = int(getattr(config, "dspark_n_activated_experts", 0) or 0) or num_experts_per_tok

        self.enable_deepinfer_kernel = infer_config.model_config.custom_params.get(
            "enable_deepinfer_kernel", False
        )
        moe_cls = DeepseekV41MegaGateMoE if self.enable_deepinfer_kernel else MoE
        self.ffn = moe_cls(
            config,
            self.infer_config,
            self.comm_manager,
            layer_idx=layer_idx,
            prefix=f"{prefix}.mlp",
            mc2_group_name="dspark_moe_ep_group_mc2" if is_dspark else "moe_ep_group_mc2",
            n_routed_experts=n_routed_experts,
            num_experts_per_tok=num_experts_per_tok,
            gate_kwargs={"params_dtype": torch.bfloat16},
            **kwargs,
        )

        # mhc parameters
        self.hc_mult = hc_mult = config.hc_mult
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        mix_hc = (2 + hc_mult) * hc_mult
        hc_dim = hc_mult * config.hidden_size
        origin_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)
        self.hc_attn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim))
        self.hc_ffn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim))
        self.hc_attn_base = nn.Parameter(torch.empty(mix_hc))
        self.hc_ffn_base = nn.Parameter(torch.empty(mix_hc))
        self.hc_attn_scale = nn.Parameter(torch.empty(3))
        self.hc_ffn_scale = nn.Parameter(torch.empty(3))
        torch.set_default_dtype(origin_dtype)

        self.attn_norm = DeepseekV41RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.ffn_norm = DeepseekV41RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.norm_eps = config.rms_norm_eps
        self.enable_mega_mhc = enable_mega_mhc
        self.cp_size = self.infer_config.parallel_config.cp_size
        self.global_rank = kwargs.get("global_rank")

        self.engram = None
        if engram_layout is not None and layer_idx in engram_layout.layer_ids:
            self.engram = Engram(config, self.infer_config, layer_idx, engram_layout, f"{prefix}.engram",
                                 self.comm_manager)

    def _prepare_attention_inputs(self, hidden_states, pre_mix):
        """Prepare mHC/norm on the main stream before attention."""
        if isinstance(pre_mix, tuple):
            # Use the mega_mhc operator before attention, excluding Engram layers.
            prev_residual, prev_post, prev_comb, prev_pre = pre_mix
            hidden_states, residual, post, comb, attn_pre = _mega_mhc_input(
                self, hidden_states, prev_residual, prev_post, prev_comb, prev_pre, target="attn"
            )
        else:
            residual = hidden_states
            hidden_states, post, comb, attn_pre = OpKernel.hc_pre(hidden_states, pre_mix,
                                                            self.hc_attn_fn, self.hc_attn_scale,
                                                            self.hc_attn_base, self.hc_mult,
                                                            self.hc_sinkhorn_iters,
                                                            self.norm_eps, self.hc_eps)

            hidden_states = self.attn_norm(hidden_states)
        return hidden_states, residual, post, comb, attn_pre

    def forward(
        self,
        hidden_states: torch.Tensor,
        pre_mix: torch.Tensor,
        attn_metadata: Optional[Dict] = None,
        past_residual: Optional[torch.Tensor] = None,
        is_prefill: Optional[bool] = False,
        cur_topk_list: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        image_mask: Optional[torch.Tensor] = None,
        prefill_moe_global_chunks: Optional[int] = None,
        kv_cache: Optional[KVCache] = None,
        engram_hashes: Optional[torch.Tensor] = None,
        engram_precomputed=None,
        engram_resource_events=None,
        prepared_attention_inputs=None,
        next_layer_is_engram: bool = False,
        is_last_layer: bool = True,
        **kwargs,
    ) -> Tuple[torch.FloatTensor]:
        if self.engram is not None and (engram_hashes is not None or engram_precomputed is not None):
            engram_metadata = attn_metadata.get("engram", {})
            hidden_states = self.engram(
                hidden_states, engram_hashes, is_prefill=is_prefill,
                engram_metadata=engram_metadata, image_mask=image_mask,
                precomputed=engram_precomputed)
        _super_kernel_scope_begin(None, self.sk_attn_disabled)
        if prepared_attention_inputs is None:
            prepared_attention_inputs = self._prepare_attention_inputs(hidden_states, pre_mix)
        hidden_states, residual, post, comb, attn_pre = prepared_attention_inputs
        contexts = attn_metadata.get("mhc_contexts")
        hidden_states = self.attn(
            x=hidden_states,
            attn_metadata=attn_metadata,
            is_prefill=is_prefill,
            kv_cache=kv_cache,
        )
        if contexts is not None:
            hidden_states, residual, post, comb, ffn_pre = fused_mhc_input(
                contexts[0], self, hidden_states, residual, post, comb, attn_pre, target="ffn",
            )
        elif self.enable_mega_mhc:
            # Use the mega_mhc operator after attention, including every layers.
            hidden_states, residual, post, comb, ffn_pre = _mega_mhc_input(
                self, hidden_states, residual, post, comb, attn_pre, target="ffn"
            )
        else:
            hidden_states = OpKernel.hc_post(
                hidden_states, residual, post, comb, is_prefill=is_prefill
            )

            residual = hidden_states
            hidden_states, post, comb, ffn_pre = OpKernel.hc_pre(hidden_states, attn_pre, self.hc_ffn_fn,
                                                        self.hc_ffn_scale, self.hc_ffn_base,
                                                        self.hc_mult, self.hc_sinkhorn_iters,
                                                        self.norm_eps, self.hc_eps)

            hidden_states = self.ffn_norm(hidden_states)
        _super_kernel_scope_end(None, self.sk_attn_disabled)
        has_next_attention = not is_last_layer and not next_layer_is_engram
        fuse_moe = contexts is not None and has_next_attention
        hidden_states = self.ffn(hidden_states,
            defer_tp_reduce=fuse_moe,
            is_prefill=is_prefill,
            cur_topk_list=cur_topk_list,
            gate_topk_fn=OpKernel.gate_topk,
            input_ids=input_ids,
            image_mask=image_mask,
            prefill_moe_global_chunks=prefill_moe_global_chunks,
            engram_resource_events=engram_resource_events,
            moe_events=attn_metadata.get("moe_events"),
        )
        if has_next_attention and (contexts is not None or self.enable_mega_mhc):
            return hidden_states, (residual, post, comb, ffn_pre)
        hidden_states = OpKernel.hc_post(
            hidden_states, residual, post, comb, is_prefill=is_prefill
        )
        return hidden_states, ffn_pre


@add_start_docstrings(
    "The bare DeepseekV41 Model outputting raw hidden-states without any specific head on top.",
    DEEPSEEKV41_START_DOCSTRING,
)
class DeepseekV41Model(DeepseekV41PreTrainedModel):
    """
    Transformer decoder consisting of *config.num_hidden_layers* layers. Each layer is a [`DeepseekV41DecoderLayer`]

    Args:
        config: DeepseekV41Config
    """

    def __init__(
        self,
        config: DeepseekV41Config,
        infer_config: InferenceConfig,
        comm_manager: CommManager = None,
        prefix: str = "",
        **kwargs,
    ):
        super().__init__(config)
        self.config = config
        self.infer_config = infer_config
        kernels = infer_config.model_config.custom_params.get("kernel_config", {})
        self.enable_mega_mhc = kernels.get("mega_mhc", "ascendc") == "ascendc"
        self.comm_manager = comm_manager
        self.mm_quant_mode = (
            config.quant_config.mm_quant_mode
            if config.quant_config is not None
            else "w16a16")
        self.embed_tp_size = self.infer_config.parallel_config.embed_tp_size
        self.embed_dp_size = self.infer_config.parallel_config.embed_dp_size
        self.attn_tp_size = self.infer_config.parallel_config.attn_tp_size
        self.cp_size = self.infer_config.parallel_config.cp_size
        self.moe_ep_size = self.infer_config.parallel_config.moe_ep_size
        self.oproj_tp_size = oproj_group_size(self.infer_config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.vocab_size_per_rank = self.vocab_size // self.embed_tp_size
        self.global_rank = kwargs.get("global_rank")
        self.enable_superkernel = self.infer_config.model_config.custom_params.get("enable_superkernel", False)
        self.enable_multi_streams = self.infer_config.model_config.custom_params.get("enable_multi_streams", False)
        self.collect_layer_ids = self.config.dspark_target_layer_ids

        self.world_size = self.infer_config.parallel_config.world_size
        self.max_position_embeddings = get_max_position_embeddings(self.infer_config)

        self.embed_tokens = VocabParallelEmbedding(
            self.vocab_size,
            config.hidden_size,
            self.padding_idx,
            torch.bfloat16,
            tp_size=self.embed_tp_size,
            tp_rank=self.comm_manager.get_rank("embed_tp_group") if self.embed_tp_size > 1 else 0)

        self.engram_layout = EngramLayout.from_args(config)
        self.engram_hash = NgramHashState(
            config, self.infer_config, self.engram_layout, config.tokenizer
        )
        self.with_engram = self.engram_layout is not None

        self.layers = nn.ModuleList(
            [
                DeepseekV41DecoderLayer(
                    config,
                    self.infer_config,
                    self.comm_manager,
                    layer_idx,
                    prefix=f"layers.{layer_idx}",
                    engram_layout=self.engram_layout,
                    enable_mega_mhc=self.enable_mega_mhc,
                    **kwargs)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.kv_source_layers = config.kv_source_layers
        self.compress_ratios = config.compress_ratios

        # layer_to_source: dict, key = layer_id, value = corresponding source layer id
        # e.g. layer_id -> source_layer, maps each layer to its source layer
        # source_layers: dict, key is shared source layer id, value is list of layers sharing this source layer.
        # Example: 2: [3,4,5,6,7] means layer 3~7 share source layer 2
        self.layer_to_source, self.source_to_layers = build_cache_mapping(
            self.kv_source_layers or [], self.compress_ratios, len(self.layers)
        )

        self._init_model_cache_layout()
        self._use_flash_attention_2 = config._attn_implementation == "flash_attention_2"
        self.norm = DeepseekV41RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # Engram multi-stream configuration
        custom_params = self.infer_config.model_config.custom_params
        self.engram_tp_size = int(custom_params.get("engram_tp_size", 1))
        self.enable_engram_offload = bool(custom_params.get("enable_engram_offload", False))
        exe_mode = self.infer_config.model_config.exe_mode
        self.engram_stream = None
        self.engram_layer_ids = ()
        self.engram_ready_events = ()  # Each Engram consumer waits for its precomputed kv.
        self.engram_late_start_events = ()  # Start late fetch after main-stream mHC in prefill.
        self.engram_start_events = ()  # Start early fetch after main-stream mHC in prefill.
        self.engram_early_finish_events = ()  # Finish early fetch and run wkv after Layer-0 in prefill.
        self.engram_late_finish_events = ()  # Finish late fetch and run wkv after main-stream compute in prefill.
        self.engram_resource_events = None
        if self.enable_multi_streams and self.with_engram:
            self.engram_stream = create_stream("engram_precompute", exe_mode)
            self.engram_layer_ids = tuple(
                self.engram_layout.layer_ids if self.engram_layout else ())
            self.engram_ready_events = tuple(
                create_event(exe_mode, self.enable_multi_streams) for _ in self.engram_layer_ids)
            self.engram_late_start_events = (create_event(exe_mode, self.enable_multi_streams),)
            self.engram_start_events = (create_event(exe_mode, self.enable_multi_streams),)
            self.engram_early_finish_events = (create_event(exe_mode, self.enable_multi_streams),)
            self.engram_late_finish_events = (create_event(exe_mode, self.enable_multi_streams),)
            # Resource events gate Cube/Vector overlap on Layer-0 (ev[5] =
            # post-GroupedMM boundary, consumed by the wkv wait on the side
            # stream).  Eager only.
            if exe_mode == "eager":
                self.engram_resource_events = tuple(
                    create_event(exe_mode, self.enable_multi_streams) for _ in range(6)
                )

        self._init_engram_schedule()

        # mhc
        self.hc_mult = config.hc_mult
        self.norm_eps = config.rms_norm_eps

        # CED prefill tail (SWA Bounded Replay): for layers > kv_source[-1] (the decoder half),
        # prefill recomputes only the last sliding_window tokens
        self.enable_ced_prefill_tail = bool(custom_params.get("enable_ced_prefill_tail", False))
        self.ced_boundary = self.kv_source_layers[-1] if self.kv_source_layers else -1
        self.ced_tail_len = config.sliding_window
        # The candidate Indexer is instantiated only on its assigned TP ranks.
        source = config.candidate_source_layer
        self.is_li_candidate_rank = (
            0 <= source <= self.ced_boundary and self.layers[source].attn.indexer is not None
        )

        self.gradient_checkpointing = False
        # Initialize weights and apply final processing
        self.post_init()
        _init_rope(self)

    def _entry_link_setter(self, layer_idx, name, tensor):
        for field, store, scope in self._entry_specs:
            if not name.startswith(field):
                continue
            key = layer_idx if scope is _Scope.PER_LAYER else self.layer_to_source.get(layer_idx, layer_idx)
            # Mega Gate can receive non-finite values from an uninitialized KV null block.
            if field in ("win_kv", "cmp_cache") and (
                getattr(self, "decode_backends", None)
                or self.infer_config.model_config.custom_params.get("enable_deepinfer_kernel", False)
            ):
                initialize_packed_null_block(tensor, self.head_dim, compressed=(field == "cmp_cache"))
            store[key] = tensor
            targets = self.source_to_layers.get(key, [key]) if scope is _Scope.SHARED else [key]
            for target in targets:
                setattr(self.kv_cache_by_layer[target], field, tensor)
                self.kv_cache_by_layer[target].shared_idx = self.shared_idx
            return
        raise KeyError(f"unknown cache entry name: {name}")

    def _init_model_cache_layout(self):
        self.fused_index_cache = FusedIndexer.uses_combined_cache(self.infer_config)
        self.cache_entries_by_layer = {i: [] for i in range(len(self.layers))}
        compressed_sources = {
            source for source in self.kv_source_layers
            if self.compress_ratios[source] > 1
        }
        # source_layer --> cmp_cache
        self.cmp_cache_by_layer = {source: torch.tensor([]) for source in self.kv_source_layers}
        # source_layer --> indexer_cache
        self.indexer_cache_by_layer = {
            source: torch.tensor([]) for source in self.kv_source_layers
        }
        self.indexer_cache_scale_by_layer = {
            source: torch.tensor([]) for source in self.kv_source_layers
        }
        index_layers = set(self.config.index_source_layers)
        qsli_sources = {
            source
            for source, consumers in self.source_to_layers.items()
            if any(consumer > source and consumer in index_layers for consumer in consumers)
        }
        # QSLI reads the combined cache owned by its source layer; QLI-only
        # sources do not need a QSLI cache placeholder.
        self.indexer_qsli_cache_by_layer = {
            source: torch.tensor([]) for source in qsli_sources
        }
        # layer --> win_kv
        self.win_kv_by_layer = {i: torch.tensor([]) for i in range(len(self.layers))}
        # source_layer & cmp_ratio == 2 --> state_cache
        self.state_cache_by_layer = {source: torch.tensor([]) for source in compressed_sources}
        # layer --> kv_cache
        self.kv_cache_by_layer = {
            i: KVCache(i, self.layer_to_source.get(i)) for i in range(len(self.layers))
        }

        self.shared_idx = None

        self.head_dim = self.config.head_dim
        self.indexer_head_dim = self.config.index_head_dim
        self.cache_dtype = PACKED_KV_STORAGE_DTYPE
        self.win_cache_dtype = PACKED_KV_COMPUTE_DTYPE
        self.block_size = self.infer_config.scheduler_config.block_size
        win_cache_dim = get_kv_cache_dim(self.head_dim)
        cmp_cache_dim = get_kv_cache_dim(self.head_dim, is_compressed=True)
        if self.indexer_head_dim % MXFP4_SCALE_GROUP_SIZE:
            raise ValueError(
                f"MXFP4 index_head_dim must be divisible by {MXFP4_SCALE_GROUP_SIZE}, "
                f"got {self.indexer_head_dim}"
            )
        self.indexer_cache_dim = self.indexer_head_dim // MXFP4_VALUES_PER_BYTE
        self.indexer_cache_dtype = torch.uint8
        self.indexer_cache_scale_dim = self.indexer_head_dim // MXFP4_SCALE_GROUP_SIZE
        self.indexer_cache_scale_dtype = torch.uint8
        candidate_block_size = int(getattr(self.config, "candidate_block_size", 8))
        if self.block_size % candidate_block_size != 0:
            raise ValueError(
                "scheduler block_size must be divisible by candidate_block_size, "
                f"got block_size={self.block_size}, candidate_block_size={candidate_block_size}"
            )
        self.indexer_qsli_candidate_block_size = candidate_block_size
        self.indexer_qsli_cache_dim = candidate_block_size * (
            self.indexer_cache_dim + self.indexer_cache_scale_dim
        )
        self.indexer_qsli_cache_dtype = torch.uint8
        self.state_cache_dtype = torch.float32
        self.block_size = self.infer_config.scheduler_config.block_size
        self.next_n = self.infer_config.speculative_config.num_speculative_tokens
        self.window_size = self.config.sliding_window
        self._entry_specs = (
            ("win_kv", self.win_kv_by_layer, _Scope.PER_LAYER),
            ("cmp_cache", self.cmp_cache_by_layer, _Scope.SHARED),
            ("indexer_cache_scale", self.indexer_cache_scale_by_layer, _Scope.SHARED),
            ("indexer_cache", self.indexer_cache_by_layer, _Scope.SHARED),
            ("indexer_qsli_cache", self.indexer_qsli_cache_by_layer, _Scope.SHARED),
            ("state_cache", self.state_cache_by_layer, _Scope.SHARED_HEAD),
        )

        def add_entry(common, layer_idx, name, dim, dtype, **kwargs):
            num_head = kwargs.pop("num_head", 1)
            entry_common = dict(common)
            entry_common.update(kwargs)
            setter = lambda tensor, n=name, i=layer_idx: self._entry_link_setter(i, n, tensor)
            cache_entries.append(CacheEntry(
                cache_name=name,
                dim=dim,
                num_head=num_head,
                dtype=dtype,
                tensor_setter=setter,
                **entry_common))

        for layer_idx, _ in enumerate(self.layers):
            cache_entries = self.cache_entries_by_layer[layer_idx]
            win_setter = lambda tensor, i=layer_idx: self._entry_link_setter(
                i, f"win_kv_layer{i}", tensor)
            # every layer owns one win_kv
            cache_entries.append(CacheEntry(
                cache_name=f"win_kv_layer{layer_idx}",
                attn_type="SlidingWindow",
                dim=win_cache_dim,
                num_head=1,
                dtype=self.win_cache_dtype,
                needs_block=True,
                block_size=self.block_size,
                manager_key="win_kv",
                tensor_setter=win_setter,
                sliding_window=self.window_size,
            ))

            ratio = self.compress_ratios[layer_idx]
            if layer_idx not in self.source_to_layers or ratio < 1:
                continue

            # create cmp_cache/indexer cache for source layers
            common = dict(attn_type="FullAttention",
                          needs_block=True,
                          block_size=self.block_size * ratio,
                          manager_key=f"c{ratio}a_cmp_kv",
                          compress_ratio=ratio)

            add_entry(common, layer_idx, f"cmp_cache_src{layer_idx}", cmp_cache_dim, self.cache_dtype)
            add_entry(common, layer_idx, f"indexer_cache_src{layer_idx}", self.indexer_cache_dim,
                      self.indexer_cache_dtype)
            add_entry(common, layer_idx, f"indexer_cache_scale_src{layer_idx}",
                      self.indexer_cache_scale_dim, self.indexer_cache_scale_dtype)

            # QSLI consumes source-layer K/V in candidate-sized combined
            # blocks. QLI-only sources keep the split cache pair above.
            has_qsli_consumer = any(
                consumer > layer_idx and consumer in index_layers
                for consumer in self.source_to_layers.get(layer_idx, [])
            )
            if has_qsli_consumer:
                combined_direct = self.fused_index_cache and ratio == 1
                qsli_common = dict(
                    attn_type="FullAttention",
                    needs_block=True,
                    block_size=(self.block_size if combined_direct else
                                (self.block_size * ratio) // self.indexer_qsli_candidate_block_size),
                    manager_key=f"c{ratio}a_qsli_combined_kv",
                    compress_ratio=self.indexer_qsli_candidate_block_size if combined_direct else 1,
                )
                add_entry(
                    qsli_common,
                    layer_idx,
                    f"indexer_qsli_cache_src{layer_idx}",
                    self.indexer_qsli_cache_dim,
                    self.indexer_qsli_cache_dtype,
                )

            if ratio == 1:
                continue
            # create state_cache for source layers (cmp_ratio > 1)
            # Keep the unfinished compression group while all query rows are
            # projected into the ring (including speculative lookahead rows).
            block_size = self.next_n + ratio
            cache_entries.append(CacheEntry(
                cache_name=f"state_cache_src{layer_idx}",
                attn_type="RingCache",
                dim=self.head_dim,
                num_head=2,
                dtype=torch.float32,
                needs_block=True,
                block_size=block_size,
                manager_key=f"c{ratio}a_cmp_state",
                tensor_setter=lambda tensor, i=layer_idx:
                self._entry_link_setter(i, "state_cache", tensor)))

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def calc_input_embeddings(
        self,
        input_ids,
        is_prefill,
    ):
        num_tokens = input_ids.shape[0]
        cp_size = self.cp_size if is_prefill else 1
        attn_dp_size = self.world_size // self.attn_tp_size // cp_size
        if self.embed_tp_size > 1:
            embed_tp_group = self.comm_manager.get_group("embed_tp_group")
            if attn_dp_size > self.embed_dp_size:
                allgather_ratio = self.embed_tp_size // self.attn_tp_size
                if is_prefill:
                    local_num_tokens = num_tokens
                    max_num_tokens = torch.tensor([local_num_tokens], dtype=torch.long, device=input_ids.device)
                    dist.all_reduce(max_num_tokens, op=dist.ReduceOp.MAX, group=embed_tp_group)
                    max_num_tokens = int(max_num_tokens.item())

                    padded_input_ids = input_ids
                    if local_num_tokens < max_num_tokens:
                        padded_input_ids = torch.nn.functional.pad(
                            input_ids, (0, max_num_tokens - local_num_tokens), value=0
                        )
                    all_input_ids = input_ids.new_empty(max_num_tokens * allgather_ratio)
                    dist.all_gather_into_tensor(all_input_ids, padded_input_ids, group=embed_tp_group)
                else:
                    all_input_ids = input_ids.new_empty(num_tokens * allgather_ratio)
                    dist.all_gather_into_tensor(all_input_ids, input_ids, group=embed_tp_group)
                input_ids = all_input_ids

            new_input_ids = input_ids - (self.global_rank % self.embed_tp_size) * self.vocab_size_per_rank
            mask = (new_input_ids >= 0) & (new_input_ids < self.vocab_size_per_rank) # [T]
            new_input_ids_per_rank = new_input_ids * mask
            inputs_embeds = self.embed_tokens(new_input_ids_per_rank) * mask.unsqueeze(-1)

            if attn_dp_size <= self.embed_dp_size:
                dist.all_reduce(inputs_embeds, group=embed_tp_group)
            else:
                if is_prefill:
                    inputs_embeds_attn = inputs_embeds.new_empty(max_num_tokens, inputs_embeds.shape[-1])
                    dist.reduce_scatter_tensor(inputs_embeds_attn, inputs_embeds, group=embed_tp_group)
                    inputs_embeds = inputs_embeds_attn[:local_num_tokens]
                else:
                    inputs_embeds_attn = inputs_embeds.new_empty(num_tokens, inputs_embeds.shape[-1])
                    dist.reduce_scatter_tensor(inputs_embeds_attn, inputs_embeds, group=embed_tp_group)
                    inputs_embeds = inputs_embeds_attn
        else:
            inputs_embeds = self.embed_tokens(input_ids)
        hidden_states = inputs_embeds

        return hidden_states

    def update_cp_cos_sin(self, attn_metadata, hidden_states, kv_len):
        for zigzag_flag in ["prev", "next"]:
            position_ids_cur = attn_metadata[zigzag_flag]["position_ids_cur"]
            cos_sin = {
                "win": self.rotary_emb(hidden_states, position_ids_cur, kv_len, self.max_position_embeddings),
            }
            cos_sin.update({"win_neg_sin": -cos_sin["win"][1]})

            position_ids_cmp = attn_metadata[zigzag_flag]["position_ids_cmp_for_rope"]
            cos_sin.update({
                "comp": self.compress_rotary_emb(
                    hidden_states, position_ids_cur, kv_len, self.max_position_embeddings),
                "c2a": self.compress_rotary_emb(
                    hidden_states, position_ids_cmp["2"], kv_len, self.max_position_embeddings),
            })
            cos_sin.update({"comp_neg_sin": -cos_sin.get("comp")[1]})
            cos_sin["c1a"] = cos_sin["comp"]
            attn_metadata[zigzag_flag].update({
                "cos_sin": cos_sin,
            })

        # Local tokens are laid out as [prev | next]; token-wise RoPE uses the concatenated tables.
        prev_cos_sin, next_cos_sin = attn_metadata["prev"]["cos_sin"], attn_metadata["next"]["cos_sin"]
        cos_sin = {}
        for key in ("win", "comp"):
            cos_sin[key] = tuple(torch.cat([p, n], dim=0) for p, n in zip(prev_cos_sin[key], next_cos_sin[key]))
            cos_sin[f"{key}_neg_sin"] = torch.cat(
                [prev_cos_sin[f"{key}_neg_sin"], next_cos_sin[f"{key}_neg_sin"]], dim=0)
        cos_sin["c1a"] = cos_sin["comp"]
        attn_metadata["cos_sin"] = cos_sin

    def generate_cos_sin(self, attn_metadata, hidden_states, is_dspark=False):
        # WIN uses base RoPE; C2A/C1A Attention and Indexer use comp.
        # C1A Compressor uses per-token comp; C2A Compressor uses group positions in c2a.
        position_ids = attn_metadata["position_ids"]
        kv_len = attn_metadata["kv_len"]
        cos_sin = {
            "win": self.rotary_emb(hidden_states, position_ids, kv_len, self.max_position_embeddings),
        }
        cos_sin.update({"win_neg_sin": -cos_sin["win"][1]})
        if is_dspark:
            return cos_sin

        position_ids_c = attn_metadata["position_ids_c"]
        cos_sin.update({
            "comp": self.compress_rotary_emb(
                hidden_states, position_ids, kv_len, self.max_position_embeddings),
        })
        # The ratio-2 compressor is only used in prefill encoder part and decode stage
        if not attn_metadata.get("is_ced_prefill_tail", False):
            cos_sin["c2a"] = self.compress_rotary_emb(
                hidden_states, position_ids_c["2"], kv_len, self.max_position_embeddings)
        cos_sin.update({"comp_neg_sin": -cos_sin["comp"][1]})
        cos_sin["c1a"] = cos_sin["comp"]
        return cos_sin

    def merge_visual_embeddings(self, hidden_states, full_input_ids, visual_embeddings, attn_metadata=None):
        image_mask = full_input_ids == self.config.image_token_id
        image_token_count = int(image_mask.sum().item())
        if image_token_count != visual_embeddings.shape[0]:
            raise RuntimeError(
                f"Visual embedding rows ({visual_embeddings.shape[0]}) do not match "
                f"image tokens ({image_token_count})")
        visual_ordinals = image_mask.long().cumsum(0) - 1
        if attn_metadata is not None:
            # CP: locate images on the full input_ids, then keep the positions held by this rank.
            image_mask = select_cp_segments(image_mask, attn_metadata["cp_metadata"])
            visual_ordinals = select_cp_segments(visual_ordinals, attn_metadata["cp_metadata"])
        hidden_states[image_mask] = visual_embeddings[visual_ordinals[image_mask]]
        return hidden_states, image_mask

    def get_prefill_moe_global_chunks(self, hidden_states, is_prefill):
        if not is_prefill:
            return None
        moe_chunk_max_len = self.infer_config.model_config.custom_params.get("moe_chunk_max_len", 65536)
        moe_ep_group = None
        if self.moe_ep_size > 1:
            moe_ep_group = self.comm_manager.get_group("moe_ep_group")
        return get_moe_num_chunks(hidden_states, moe_chunk_max_len, moe_ep_group)

    def get_prefill_oproj_max_tokens(self, hidden_states, is_prefill):
        # get global max tokens
        if not is_prefill or self.oproj_tp_size <= 1:
            return None
        local_num_token = hidden_states.shape[0]
        max_num_token = torch.tensor([local_num_token], dtype=torch.int32, device=hidden_states.device)
        dist.all_reduce(max_num_token, op=dist.ReduceOp.MAX, group=self.comm_manager.get_group("oproj_tp_group"))
        return max_num_token

    def compute_engram_hashes(self, input_ids, is_prefill, attn_metadata,
                              prefix_input_ids=None, ngram_shift_mask=None):
        """Hash the full sequence, then keep this rank's segments: n-grams reach across segments."""
        hashes = self.engram_hash(
            input_ids, is_prefill,
            prefix_input_ids=prefix_input_ids,
            ngram_shift_mask=ngram_shift_mask)
        engram_metadata = attn_metadata.get("engram", {})
        select_indices = engram_metadata.get("hash_select_indices")
        if is_prefill and select_indices is not None:
            hashes = hashes.index_select(1, select_indices)
        if is_prefill and self.cp_size > 1:
            hashes = select_cp_segments(hashes.squeeze(0), attn_metadata["cp_metadata"]).unsqueeze(0)
        return hashes

    def _init_engram_schedule(self):
        """Validate the two-layer layout once; single-stream needs no overlap schedule."""
        self.engram_prefetch_layer = None
        self.engram_fetch_wait_layer = None
        if not (self.enable_multi_streams and self.with_engram):
            return
        if len(self.engram_layer_ids) != 2:
            raise ValueError("Engram multi-stream requires exactly two Engram layers")
        early, late = self.engram_layer_ids
        finish = early + _ENGRAM_LATE_WAIT_OFFSET
        if not (0 < early < finish < late < len(self.layers)):
            raise ValueError("Engram multi-stream requires layer 0 before early and late after the wait layer")
        if any(layer.engram is not None for i, layer in enumerate(self.layers)
               if i not in self.engram_layer_ids):
            raise ValueError("Engram multi-stream requires only the two configured Engram layers")
        if any(self.layers[i].engram is None for i in self.engram_layer_ids):
            raise ValueError("Configured Engram layers must contain Engram modules")
        self.engram_prefetch_layer = early + _ENGRAM_LATE_FETCH_OFFSET
        self.engram_fetch_wait_layer = finish
        logger.info(
            "Engram multi-stream: launch_layer=%s, prefill_offload_wait_layer=%s; "
            "decode and resident embeddings finish at the launch layer",
            self.engram_prefetch_layer, self.engram_fetch_wait_layer,
        )

    def _schedule_engram_multistream(self, input_ids, is_prefill, exe_mode, attn_metadata,
                                     prefix_input_ids=None, ngram_shift_mask=None):
        """Submit hash (Stage 0) + embedding (Stage 1) for the early engram
        layer to the side stream before the layer loop starts.

        wkv (Stage 2) is submitted later from _run_decoder_layer after
        Layer-0's GroupedMM completes, so wkv (Cube) does not contend
        with GroupedMM (Cube).

        Returns: (pending, side_pending, engram_hashes)
            pending:       {layer_idx: (key,value,weight)} — empty initially;
                           early entry filled after Layer-0.
            side_pending:  mutable dict carrying embeddings
                           from here to _run_decoder_layer; None if disabled.
            engram_hashes: hash tensor computed on the side stream; needed
                           for late-layer submission; None if disabled.
        """
        if not (self.enable_multi_streams and self.with_engram):
            return {}, None, None

        early = self.engram_layer_ids[0]

        # Mutable result table populated by the decoder layer loop.
        pending = {}
        side_pending = {'stage': 'init'}

        # Prefill starts after Layer-0 mHC/norm, which needs all Vector cores.
        # Record before switching streams so graph replay retains the ordering.
        record_event(self.enable_multi_streams, self.engram_start_events, 0, exe_mode)
        with npu_stream_switch(self.enable_multi_streams, self.engram_stream, exe_mode=exe_mode):
            wait_event(self.enable_multi_streams, self.engram_start_events, 0, exe_mode)
            engram_hashes = self.compute_engram_hashes(
                input_ids, is_prefill, attn_metadata,
                prefix_input_ids=prefix_input_ids,
                ngram_shift_mask=ngram_shift_mask)
            early_layer = self.layers[early]
            layer_hash_index = early_layer.engram.layer_hash_index
            layer_engram_hash = engram_hashes[:, :, layer_hash_index, :]
            if is_prefill and early_layer.engram.multi_head_embedding.engram_offload:
                side_pending['finish'] = early_layer.engram.multi_head_embedding.prefetch_offloaded(
                    layer_engram_hash)
                side_pending['stage'] = 'fetch_started'
            else:
                embeddings = early_layer.engram.precompute_embeddings(
                    layer_engram_hash, is_prefill=is_prefill)
                side_pending['embeddings'] = embeddings
                side_pending['stage'] = 'embeddings_done'
                record_stream(self.enable_multi_streams, embeddings, self.engram_stream, exe_mode)

        return pending, side_pending, engram_hashes

    def _submit_late_engram(self, engram_hashes, is_prefill, exe_mode):
        late_layer = self.layers[self.engram_layer_ids[-1]]
        record_event(self.enable_multi_streams, self.engram_late_start_events, 0, exe_mode)
        _super_kernel_scope_begin(None, self.enable_superkernel)
        with npu_stream_switch(self.enable_multi_streams, self.engram_stream, exe_mode=exe_mode):
            wait_event(self.enable_multi_streams, self.engram_late_start_events, 0, exe_mode)
            layer_hash_index = late_layer.engram.layer_hash_index
            layer_engram_hash = engram_hashes[:, :, layer_hash_index, :]
            if late_layer.engram.multi_head_embedding.engram_offload:
                offloaded = late_layer.engram.multi_head_embedding.prefetch_offloaded(layer_engram_hash)
                _super_kernel_scope_end(None, self.enable_superkernel)
                return offloaded
            embeddings = late_layer.engram.precompute_embeddings(layer_engram_hash, is_prefill=is_prefill)
        _super_kernel_scope_end(None, self.enable_superkernel)
        return lambda: embeddings

    def _finish_late_engram(self, finish, is_prefill, exe_mode):
        late_layer = self.layers[self.engram_layer_ids[-1]]
        record_event(self.enable_multi_streams, self.engram_late_finish_events, 0, exe_mode)
        _super_kernel_scope_begin(None, self.enable_superkernel)
        with npu_stream_switch(self.enable_multi_streams, self.engram_stream, exe_mode=exe_mode):
            wait_event(self.enable_multi_streams, self.engram_late_finish_events, 0, exe_mode)
            embeddings = finish().view(
                -1, late_layer.engram.multi_head_embedding.embedding_dim * late_layer.engram.n_hash_cols)
            kv = late_layer.engram.precompute_kv(embeddings, is_prefill=is_prefill)
            record_event(self.enable_multi_streams, self.engram_ready_events, 1, exe_mode)
        _super_kernel_scope_end(None, self.enable_superkernel)
        for tensor in kv:
            record_stream(self.enable_multi_streams, tensor, self.engram_stream, exe_mode)
        return kv

    def _wait_engram_ready(self, decoder_layer, pending_engram, exe_mode):
        """Wait for the side stream to finish before consuming precomputed results."""
        layer_idx = decoder_layer.layer_idx
        precomputed = pending_engram.get(layer_idx)
        if precomputed is None:
            return
        if layer_idx in self.engram_layer_ids:
            wait_event(self.enable_multi_streams, self.engram_ready_events,
                       self.engram_layer_ids.index(layer_idx), exe_mode)

    def _run_decoder_layer(self, decoder_layer, hidden_states, pre_mix, attn_metadata,
                           residual, is_prefill, cur_topk_list, input_ids, image_mask,
                           prefill_moe_global_chunks,
                           engram_hashes, pending_engram, exe_mode,
                           engram_side_pending=None, next_layer_is_engram=False, is_last_layer=True,
                           prepared_attention_inputs=None):
        """Invoke one decoder layer with appropriate engram arguments."""
        layer_idx = decoder_layer.layer_idx
        consumes_engram = getattr(decoder_layer, "engram", None) is not None
        use_engram_ms = self.enable_multi_streams and self.with_engram

        current_precomputed = pending_engram.get(layer_idx) if consumes_engram else None
        layer_engram_hashes = None
        if not use_engram_ms and engram_hashes is not None and consumes_engram:
            layer_hash_index = decoder_layer.engram.layer_hash_index
            layer_engram_hashes = engram_hashes[:, :, layer_hash_index, :]

        # Only Layer-0 needs resource events (ev[5] = post-GroupedMM
        # boundary consumed by the wkv wait on the side stream).
        resource_events = self.engram_resource_events if layer_idx == 0 else None

        kv_cache = self.kv_cache_by_layer[layer_idx]
        if is_prefill and attn_metadata.get("batch_stage") == BatchStage.SUFFIX:
            self._prepare_prefix_cache_for_layer(kv_cache, attn_metadata)
        kv_cache.shared_idx = self.shared_idx
        hidden_states, pre_mix = decoder_layer(
            hidden_states,
            pre_mix,
            attn_metadata=attn_metadata,
            past_residual=residual,
            next_layer_is_engram=next_layer_is_engram,
            is_last_layer=is_last_layer,
            is_prefill=is_prefill,
            cur_topk_list=cur_topk_list,
            input_ids=input_ids,
            image_mask=image_mask,
            prefill_moe_global_chunks=prefill_moe_global_chunks,
            kv_cache=kv_cache,
            engram_hashes=layer_engram_hashes,
            engram_precomputed=current_precomputed,
            engram_resource_events=resource_events,
            prepared_attention_inputs=prepared_attention_inputs,
        )
        self.shared_idx = kv_cache.shared_idx

        early = self.engram_layer_ids[0] if self.engram_layer_ids else None

        # After Layer-0 completes: submit wkv (Stage 2) to the side stream.
        # wkv waits on ev[5] (post-GroupedMM) so it only starts after
        # GroupedMM (Cube) finishes, avoiding Cube contention.  The main
        # stream continues to Layer-1 immediately.
        if (use_engram_ms and layer_idx == 0 and engram_side_pending is not None
                and engram_side_pending.get('stage') in ('embeddings_done', 'fetch_started')
                and early is not None):
            early_layer = self.layers[early]
            # Cover offload latency with Layer-0 before waiting or using Cube cores.
            if is_prefill:
                record_event(self.enable_multi_streams, self.engram_early_finish_events, 0, exe_mode)
            _super_kernel_scope_begin(None, self.enable_superkernel)
            with npu_stream_switch(self.enable_multi_streams, self.engram_stream, exe_mode=exe_mode):
                if is_prefill:
                    wait_event(self.enable_multi_streams, self.engram_early_finish_events, 0, exe_mode)
                wait_event(self.engram_resource_events is not None,
                           self.engram_resource_events, 5, exe_mode)
                if engram_side_pending['stage'] == 'fetch_started':
                    engram_side_pending['embeddings'] = engram_side_pending['finish']().view(
                        -1, early_layer.engram.multi_head_embedding.embedding_dim * early_layer.engram.n_hash_cols)
                    engram_side_pending['finish'] = None
                kv = early_layer.engram.precompute_kv(
                    engram_side_pending['embeddings'], is_prefill=is_prefill)
                record_event(self.enable_multi_streams, self.engram_ready_events, 0, exe_mode)
            _super_kernel_scope_end(None, self.enable_superkernel)
            for tensor in kv:
                record_stream(self.enable_multi_streams, tensor, self.engram_stream, exe_mode)
            pending_engram[early] = kv
            engram_side_pending['stage'] = 'kv_ready'

        return hidden_states, pre_mix

    @staticmethod
    def _prepare_prefix_cache_for_layer(kv_cache, attn_metadata):
        """Copy Prefix window rows into the shared Suffix full-KV scratch cache."""
        transfer = attn_metadata.get("prefix_cache_transfer")
        if transfer is None or transfer["src_indices"].numel() == 0:
            return

        torch_npu.npu_scatter_nd_update_(
            attn_metadata["full_kv_cache"].view(torch.uint8).flatten(0, -2),
            transfer["dst_indices"],
            torch.index_select(
                kv_cache.win_kv.view(torch.uint8).flatten(0, -2),
                0,
                transfer["src_indices"],
            ),
        )

    def gather_cp_tail(self, tensor, attn_metadata):
        """Gather the last window of every request to all ranks, padded to the window.

        Accepts any per-token tensor; the non-token dims are flattened for the gather
        and restored afterwards. Returns ``[bsz * window, *tensor.shape[1:]]``.
        """
        cp_metadata = attn_metadata["cp_metadata"]
        window = self.window_size
        segment_lens = cp_metadata["segment_lens"]
        rest = tensor.shape[1:]
        flat = tensor.reshape(tensor.shape[0], -1)
        row_dim = flat.shape[-1]
        tails, offset = [], 0
        for zigzag_flag in ("prev", "next"):
            for segment_len, cur_kv_len in zip(segment_lens, attn_metadata[zigzag_flag]["cur_kv_len"]):
                rows = flat[offset:offset + cur_kv_len][-window:]
                tails.append(F.pad(rows, (0, 0, 0, window - rows.shape[0])))
                offset += segment_len
        all_tails = gather_cp_segments(
            torch.cat(tails, dim=0), cp_metadata, self.comm_manager.get_group("cp_group"))
        all_tails = all_tails.view(-1, len(segment_lens), window, row_dim)
        picked = [
            pick_request_tail(all_tails, cp_metadata, request, window)
            for request in range(len(segment_lens))
        ]
        return torch.cat(picked, dim=0).view(-1, *rest)

    def _prepare_ced_tail(self, hidden_states, pre_mix, attn_metadata, input_ids,
                          image_mask, cur_topk_list, is_prefill):
        """Slice per-token state to the tail window and switch to the tail metadata.

        The decoder half only replays the last ``ced_tail_len`` tokens (SWA Bounded
        Replay), and the boundary source layer's top-k indices cover the full
        sequence, so both are narrowed to the tail rows here. Returns the decoder-half
        state together with the tail ``attn_metadata`` and the recomputed MoE chunk
        count.
        """
        tail_attn_metadata = attn_metadata["ced_tail_metadata"]
        if self.cp_size > 1:
            return self._prepare_ced_tail_cp(
                hidden_states, pre_mix, attn_metadata, input_ids,
                image_mask, cur_topk_list, tail_attn_metadata, is_prefill)
        tail_idx = tail_attn_metadata["ced_tail_idx"]

        hidden_states = hidden_states.index_select(0, tail_idx)
        pre_mix = pre_mix.index_select(0, tail_idx)
        input_ids = input_ids.index_select(0, tail_idx)
        image_mask = image_mask.index_select(0, tail_idx) if image_mask is not None else None
        cur_topk_list = cur_topk_list.index_select(0, tail_idx) if cur_topk_list is not None else None

        if self.shared_idx is not None:
            self.shared_idx = self.shared_idx.index_select(0, tail_idx)
        if self.is_li_candidate_rank:
            tail_attn_metadata["li_candidates"] = attn_metadata["li_candidates"].index_select(0, tail_idx)
            tail_attn_metadata["li_candidate_lengths"] = (
                attn_metadata["li_candidate_lengths"].index_select(0, tail_idx))

        tail_attn_metadata["cos_sin"] = self.generate_cos_sin(tail_attn_metadata, hidden_states)
        tail_attn_metadata["oproj_max_tokens"] = self.get_prefill_oproj_max_tokens(
            hidden_states, is_prefill)
        prefill_moe_global_chunks = self.get_prefill_moe_global_chunks(hidden_states, is_prefill)
        return (hidden_states, pre_mix, input_ids, image_mask, cur_topk_list,
                tail_attn_metadata, prefill_moe_global_chunks)

    def _prepare_ced_tail_cp(self, hidden_states, pre_mix, attn_metadata, input_ids,
                             image_mask, cur_topk_list, tail_attn_metadata, is_prefill):
        """CP variant: gather the tail window to every rank, then unpad to packed rows."""
        hidden_states = self.gather_cp_tail(hidden_states, attn_metadata)
        pre_mix = self.gather_cp_tail(pre_mix, attn_metadata)
        input_ids = self.gather_cp_tail(input_ids.unsqueeze(-1), attn_metadata).squeeze(-1)
        image_mask = self.gather_cp_tail(
            image_mask.unsqueeze(-1), attn_metadata).squeeze(-1) if image_mask is not None else None
        cur_topk_list = self.gather_cp_tail(cur_topk_list, attn_metadata) if cur_topk_list is not None else None
        if self.shared_idx is not None:
            self.shared_idx = self.gather_cp_tail(self.shared_idx, attn_metadata)
        li_candidates = attn_metadata["prev"].get("li_candidates")
        if li_candidates is not None:
            li_candidates = self.gather_cp_tail(
                torch.cat([li_candidates, attn_metadata["next"]["li_candidates"]], dim=0),
                attn_metadata)
            li_candidate_lengths = self.gather_cp_tail(
                torch.cat([attn_metadata["prev"]["li_candidate_lengths"],
                           attn_metadata["next"]["li_candidate_lengths"]], dim=0),
                attn_metadata)
        else:
            li_candidate_lengths = None

        # Unpad the window-padded gather to packed tail rows.
        tail_lens = tail_attn_metadata["actual_seq_q"].long()
        window = self.window_size
        device = hidden_states.device
        tail_idx = torch.cat(
            [
                torch.arange(r * window, r * window + tail_lens[r], device=device)
                for r in range(tail_lens.numel())
            ],
            dim=0,
        )
        hidden_states = hidden_states.index_select(0, tail_idx)
        pre_mix = pre_mix.index_select(0, tail_idx)
        input_ids = input_ids.index_select(0, tail_idx)
        image_mask = image_mask.index_select(0, tail_idx) if image_mask is not None else None
        cur_topk_list = cur_topk_list.index_select(0, tail_idx) if cur_topk_list is not None else None
        if self.shared_idx is not None:
            self.shared_idx = self.shared_idx.index_select(0, tail_idx)
        if li_candidates is not None:
            tail_attn_metadata["li_candidates"] = li_candidates.index_select(0, tail_idx)
            tail_attn_metadata["li_candidate_lengths"] = (
                li_candidate_lengths.index_select(0, tail_idx))

        tail_attn_metadata["cos_sin"] = self.generate_cos_sin(tail_attn_metadata, hidden_states)
        tail_attn_metadata["oproj_max_tokens"] = self.get_prefill_oproj_max_tokens(
            hidden_states, is_prefill)
        prefill_moe_global_chunks = self.get_prefill_moe_global_chunks(hidden_states, is_prefill)
        return (hidden_states, pre_mix, input_ids, image_mask, cur_topk_list,
                tail_attn_metadata, prefill_moe_global_chunks)

    @add_start_docstrings_to_model_forward(DEEPSEEKV41_INPUTS_DOCSTRING)
    def forward(
        self,
        input_ids: torch.LongTensor,
        position_ids: torch.Tensor,
        attn_metadata: Optional[Dict] = None,
        is_prefill: Optional[bool] = False,
        cur_topk_list: Optional[torch.Tensor] = None,
        visual_embeddings: Optional[torch.Tensor] = None,
    ):
        full_input_ids = input_ids
        exe_mode = self.infer_config.model_config.exe_mode
        if is_prefill and self.cp_size > 1 and self.embed_tp_size == 1:
            input_ids = select_cp_segments(input_ids, attn_metadata["cp_metadata"])

        inputs_embeds = self.calc_input_embeddings(input_ids, is_prefill)
        hidden_states = inputs_embeds
        image_mask = None
        if visual_embeddings is not None:
            cp_local_hidden = is_prefill and self.cp_size > 1 and self.embed_tp_size == 1
            hidden_states, image_mask = self.merge_visual_embeddings(
                hidden_states, full_input_ids, visual_embeddings,
                attn_metadata if cp_local_hidden else None,
            )
        if is_prefill and self.cp_size > 1 and self.embed_tp_size > 1:
            # Keep full input_ids for embedding TP, then switch hidden states to attention CP layout.
            input_ids = select_cp_segments(input_ids, attn_metadata["cp_metadata"])
            hidden_states = select_cp_segments(inputs_embeds, attn_metadata["cp_metadata"])
            if image_mask is not None:
                image_mask = select_cp_segments(image_mask, attn_metadata["cp_metadata"])
            del inputs_embeds

        # V4.1 returns hidden states and optional auxiliary states. The early
        # return keeps the Prefill-to-Decode handoff shape while bypassing all
        # decoder layers.
        if is_prefill and self.infer_config.model_config.custom_params.get("enable_prefill_skip", False):
            if self.collect_layer_ids:
                auxiliary_hidden_states = hidden_states.new_zeros(
                    hidden_states.shape[0], hidden_states.shape[1] * len(self.collect_layer_ids)
                )
                return hidden_states, auxiliary_hidden_states
            return hidden_states

        kv_len = attn_metadata["kv_len"]
        if is_prefill and self.cp_size > 1:
            self.update_cp_cos_sin(attn_metadata, hidden_states, kv_len)
        else:
            cos_sin = self.generate_cos_sin(attn_metadata, hidden_states)
            attn_metadata.update({'cos_sin': cos_sin})
        if not is_prefill and getattr(self, "decode_backends", None):
            # Prologue and Epilogue use main-stream RoPE. They do not need Indexer
            # or compressed attention metadata queued on the metadata stream.
            if self.projection_rope_keys:
                attn_metadata["projection_rope"] = {
                    key: tuple(t.reshape(-1, 64).float().contiguous() for t in cos_sin[key])
                    for key in self.projection_rope_keys
                }
            prepare_decode_metadata(self, attn_metadata)
            if self.use_attn_prologue:
                attn_metadata["prologue_rope"] = {}

        residual = None
        prefill_moe_global_chunks = self.get_prefill_moe_global_chunks(hidden_states, is_prefill)
        attn_metadata["oproj_max_tokens"] = self.get_prefill_oproj_max_tokens(hidden_states, is_prefill)

        # Engram hash inputs
        engram_meta = attn_metadata.get("engram", {})
        prefix_input_ids = engram_meta.get("prefix_input_ids")
        ngram_shift_mask = engram_meta.get("shift_mask")
        engram_input_ids = engram_meta.get("hash_input_ids", full_input_ids)

        # mhc init one-hot pre_mix
        hidden_states = hidden_states.unsqueeze(1).repeat(1, self.hc_mult, 1)
        pre_mix = make_identity_pre_mix(hidden_states, self.hc_mult)

        collected_hidden_states = []
        # --- Engram multi-stream scheduling ---
        # Multistream: hash + embedding on side stream; wkv after Layer-0.
        # Non-multistream: hash on main stream.
        prepared_attention_inputs = None
        use_engram_ms = self.enable_multi_streams and self.with_engram
        if is_prefill and use_engram_ms:
            # Start the full-core initial mHC before EngramFetch can occupy
            # all Vector cores. Engram still overlaps Layer-0 attention/MoE.
            prepared_attention_inputs = self.layers[0]._prepare_attention_inputs(
                hidden_states, pre_mix)
        pending_engram, side_pending, engram_hashes = self._schedule_engram_multistream(
            engram_input_ids, is_prefill, exe_mode, attn_metadata,
            prefix_input_ids=prefix_input_ids,
            ngram_shift_mask=ngram_shift_mask)
        if engram_hashes is None and self.with_engram:
            engram_hashes = self.compute_engram_hashes(
                engram_input_ids, is_prefill, attn_metadata,
                prefix_input_ids=prefix_input_ids,
                ngram_shift_mask=ngram_shift_mask)
        late_wait_layer = self.engram_prefetch_layer
        if use_engram_ms and is_prefill and self.enable_engram_offload:
            # Keep fetch/dequant away from the intervening full-core mHC calls.
            late_wait_layer = self.engram_fetch_wait_layer
        late_fetch_finish = None
        _super_kernel_scope_begin("dsv41", self.enable_superkernel)
        for layer_idx, decoder_layer in enumerate(self.layers):
            # if enable ced_prefill_tail, need to add one Post calculate for boundary layer.
            needs_full_residual = (layer_idx in self.collect_layer_ids or
                                   (is_prefill and self.enable_ced_prefill_tail
                                    and layer_idx == self.ced_boundary + 1))
            if needs_full_residual and isinstance(pre_mix, tuple):
                prev_residual, prev_post, prev_comb, prev_pre = pre_mix
                hidden_states = OpKernel.hc_post(
                    hidden_states, prev_residual, prev_post, prev_comb, is_prefill=is_prefill
                )
                pre_mix = prev_pre
            # if enable ced in prefill, cutoff input ids after the boundary layer to run only swa cache
            if (is_prefill and self.enable_ced_prefill_tail and layer_idx == self.ced_boundary + 1):
                (hidden_states, pre_mix, input_ids, image_mask, cur_topk_list,
                 attn_metadata, prefill_moe_global_chunks) = self._prepare_ced_tail(
                    hidden_states, pre_mix, attn_metadata, input_ids,
                    image_mask, cur_topk_list, is_prefill)

            # collect hidden states for dspark
            if layer_idx in self.collect_layer_ids:
                collected_hidden_states.append(hidden_states.mean(dim=1))
            if use_engram_ms:
                if is_prefill and layer_idx in (self.engram_prefetch_layer, late_wait_layer):
                    prepared_attention_inputs = decoder_layer._prepare_attention_inputs(hidden_states, pre_mix)
                if layer_idx == self.engram_prefetch_layer:
                    late_fetch_finish = self._submit_late_engram(engram_hashes, is_prefill, exe_mode)
                if layer_idx == late_wait_layer:
                    pending_engram[self.engram_layer_ids[-1]] = self._finish_late_engram(
                        late_fetch_finish, is_prefill, exe_mode)
                    late_fetch_finish = None
            self._wait_engram_ready(decoder_layer, pending_engram, exe_mode)
            is_last_layer = layer_idx == len(self.layers) - 1
            next_layer_is_engram = (
                not is_last_layer and self.layers[layer_idx + 1].engram is not None
            )
            hidden_states, pre_mix = self._run_decoder_layer(
                decoder_layer, hidden_states, pre_mix, attn_metadata, residual,
                is_prefill, cur_topk_list, input_ids, image_mask,
                prefill_moe_global_chunks,
                engram_hashes, pending_engram, exe_mode,
                engram_side_pending=side_pending,
                next_layer_is_engram=next_layer_is_engram, is_last_layer=is_last_layer,
                prepared_attention_inputs=prepared_attention_inputs)
            prepared_attention_inputs = None
            if "mhc_contexts" in attn_metadata and isinstance(pre_mix, tuple):
                next_layer = None if is_last_layer else self.layers[layer_idx + 1]
                prev_residual, prev_post, prev_comb, prev_pre = pre_mix
                prepared_attention_inputs = fused_mhc_input(
                    attn_metadata["mhc_contexts"][1], next_layer, hidden_states,
                    prev_residual, prev_post, prev_comb, prev_pre, target="attn",
                )
                hidden_states = prepared_attention_inputs[1]
                pre_mix = prev_pre
            pending_engram.pop(layer_idx, None)
        _super_kernel_scope_end("dsv41", self.enable_superkernel)
        self.shared_idx = None

        hidden_states = hc_pre_mix(hidden_states, pre_mix)
        hidden_states = self.norm(hidden_states)
        if self.collect_layer_ids:
            return hidden_states, torch.cat(collected_hidden_states, dim=-1)
        return hidden_states


class DeepseekV41ForCausalLM(DeepseekV41PreTrainedModel):
    _tied_weights_keys = ["lm_head.weight"]
    # Decode metadata depends on token shape and positions, not on input_ids values.
    zos_can_prepare_decode_metadata_before_sample = True
    megamoe_ep_group_name = "megamoe_ep_group"

    @staticmethod
    def decode_prefix_ids(model_inputs):
        """Return the history that precedes the current target input."""
        return model_inputs["attn_metadata"].get("engram", {}).get("prefix_input_ids")

    def set_auxiliary_hidden_layers(self, layer_ids) -> None:
        """Enable generic intermediate hidden-state collection for a consumer."""
        layer_ids = tuple(layer_ids or ())
        if any(layer_id < 0 or layer_id >= self.config.num_hidden_layers for layer_id in layer_ids):
            raise ValueError("Auxiliary hidden layer ids must refer to main-model layers.")
        self.model.collect_layer_ids = frozenset(layer_ids)

    def __init__(
        self,
        config,
        infer_config: InferenceConfig,
        comm_manager: CommManager = None,
        prefix: str = "",
        is_dspark: bool = False
    ):
        super().__init__(config)
        self.config = config
        self.infer_config = infer_config
        self.comm_manager = comm_manager
        self.is_dspark = is_dspark
        self.input_max_len = self.infer_config.data_config.input_truncated_len
        self.platform_version = self.infer_config.model_config.platform_version
        self.get_parallel_settings()
        self.experts_per_rank = config.n_routed_experts // self.moe_ep_size
        self.top_k = config.num_experts_per_tok
        self.max_position_embeddings = get_max_position_embeddings(self.infer_config)
        self.force_eplb = self.infer_config.model_config.force_eplb
        self.num_experts_per_tok = config.num_experts_per_tok
        # total experts num
        self.num_experts = config.n_routed_experts
        self.mm_quant_mode = (
            config.quant_config.mm_quant_mode
            if config.quant_config is not None
            else "w16a16")
        self.update_kv_quant_settings()
        self.update_gmm_quant_mode()
        self.low_latency_tp = bool(
            self.infer_config.model_config.custom_params.get("low_latency_tp", False)
        )
        self.disagg_mode = self.infer_config.disagg_config.disaggregation_mode
        mode = get_megamoe_mode(infer_config)
        # DSpark passes is_dspark=True when constructing its draft model.
        self.prefill_megamoe = (
            not is_dspark and self.disagg_mode != "DECODE" and mode in ("ascendc", "prefill_ascendc", "deepgemm")
        )
        # DSpark also runs a Decode proposal immediately after target Prefill on a P worker.
        runs_decode = is_dspark or self.disagg_mode != "PREFILL"
        self.decode_megamoe = runs_decode and mode in ("ascendc", "decode_ascendc")
        self.li_cache_quant_mode = config.quant_config.li_cache_quant_mode
        self.attention_data = AttnMetaData(self.config, comm_manager, self.infer_config, is_dspark)

        self.enable_static_kernel = self.infer_config.model_config.enable_static_kernel
        self.enable_npugraph_ex = self.infer_config.model_config.exe_mode == "npugraph_ex"
        self.enable_multi_streams = self.infer_config.model_config.custom_params.get("enable_multi_streams", False)
        self.engram_tp_size = self.infer_config.model_config.custom_params.get("engram_tp_size", 1)
        self.enable_engram_offload = self.infer_config.model_config.custom_params.get("enable_engram_offload", False)

        self.metadata_event = []
        self.metadata_event_tail = []
        if self.enable_multi_streams:
            # event[0]: metadata stream may start after the main stream inputs
            # are ready; event[1]: sparse-attention metadata is ready; event[2]:
            # QLI/QSLI metadata is ready for the first Indexer layer.
            self.metadata_event = [torch.npu.Event() for _ in range(3)]
            # Independent events for the CED tail metadata, so the encoder layers
            # (layer 0 / first indexer) never wait on the tail metadata.
            self.metadata_event_tail = [torch.npu.Event() for _ in range(3)]

        self.local_rank = int(os.getenv("LOCAL_RANK", "0"))
        self.rank_offset = int(os.getenv("RANK_OFFSET", "0"))
        self.global_rank = self.local_rank + self.rank_offset
        self.world_size = self.infer_config.parallel_config.world_size
        kwargs = {
            "global_rank": self.global_rank,
            "shared_expert_stream": self.attention_data.shared_expert_stream,
        }
        if not self.is_dspark:
            self.with_engram = True
        else:
            self.with_engram = False
        self.init_parallel_comm_group()
        if self.low_latency_tp:
            kwargs["separate_mla_stream"] = create_stream("separate_mla")
            compressor_rank = 0 if use_mega_mla_continuous(self.infer_config) else 1
            if self.global_rank % 2 == compressor_rank:
                kwargs["separate_mla_compressor_stream"] = create_stream("separate_mla_compressor")
        self.megamoe_context = None
        self.megamoe_backend = None
        self.selected_op_kernels = {}
        self.batch_size_per_rank = self.infer_config.scheduler_config.batch_size_per_dp_rank
        if self.prefill_megamoe or self.decode_megamoe:
            backend = "deepgemm" if mode == "deepgemm" else "ascendc"
            self.update_op_kernel_dict(("megamoe",), {"megamoe": backend})
            max_tokens = 0
            if self.prefill_megamoe:
                max_tokens = get_max_local_prefill_tokens(infer_config, config.sliding_window)
            if self.decode_megamoe:
                tokens_per_request = (
                    config.dspark_block_size
                    if is_dspark else 1 + infer_config.speculative_config.num_speculative_tokens
                )
                max_decode_batch = self.batch_size_per_rank
                if is_dspark and self.cp_size > 1 and self.disagg_mode != "DECODE":
                    # CP Prefill proposes a draft block for the whole mini-batch before DP slicing.
                    max_decode_batch = max(max_decode_batch, infer_config.scheduler_config.cp_mini_batch)
                max_tokens = max(max_tokens, max_decode_batch * tokens_per_request)
            self.megamoe_context, self.megamoe_backend = OpKernel.megamoe(
                config, max_tokens, self.comm_manager,
                ep_group_name=self.megamoe_ep_group_name,
            )
            kwargs.update(
                megamoe_backend=self.megamoe_backend,
                enable_prefill_megamoe=self.prefill_megamoe,
                enable_decode_megamoe=self.decode_megamoe,
            )
        if not is_dspark:
            self.model = DeepseekV41Model(config, self.infer_config, self.comm_manager, prefix, **kwargs)

        self.vocab_size = config.vocab_size
        self.rope_head_dim = config.qk_rope_head_dim
        if not is_dspark:
            self.lm_head = ColumnParallelLinear(
                input_size=config.hidden_size,
                output_size=config.vocab_size,
                bias=False,
                tp_size=self.lmhead_tp_size,
                tp_rank=self.comm_manager.get_rank("lmhead_tp_group") if self.lmhead_tp_size > 1 else 0,
                quant_config=None,
                prefix="lm_head"
                )

        # Initialize weights and apply final processing
        self.post_init()
        self.block_size = self.infer_config.scheduler_config.block_size
        self.window_size = config.sliding_window
        self.cp_segment_min_len = self.window_size
        # Rows per request that prefill CP hands to a draft model.
        self.cp_prefill_tail_tokens = self.window_size
        self.init_cache_dim()
        self.first_layer_idx = 0
        self.first_layer_ratio = self.config.compress_ratios[self.first_layer_idx]
        # Keep local metadata alongside the full-head variant for compressed layers.
        self.source_split_heads = 0
        self._native_mqsmla_entry = None
        if not is_dspark:
            split_heads = {
                layer.attn.q_num_heads
                for layer in self.model.layers
                if layer.attn.split_q_heads
            }
            if len(split_heads) > 1:
                raise ValueError(f"Inconsistent local Q head counts: {split_heads}")
            if split_heads:
                self.source_split_heads = split_heads.pop()
                self._native_mqsmla_entry = _load_native_mqsmla_entry()
        self.sparse_attn_metadata_ops = torch.ops.cann_ops_transformer.ds41.mixed_quant_sparse_flash_mla_metadata
        from cann_ops_transformer.ops.ds41 import (
            quant_lightning_indexer_metadata,
            quant_sparse_lightning_indexer_metadata,
        )
        self.quant_lightning_indexer_metadata_ops = quant_lightning_indexer_metadata
        self.quant_sparse_lightning_indexer_metadata_ops = quant_sparse_lightning_indexer_metadata

    def _initialize_mega_mla(self):
        from .modules.mega_mla import MegaMlaBackend

        config = self.config
        if not set(config.kv_source_layers).issubset(config.index_source_layers):
            raise ValueError("Mega MLA needs Indexer outputs from every source of compressed KV")
        strategy = self.infer_config.model_config.custom_params.get(
            "mega_cmp_decode_strategy", self.infer_config.DEFAULT_MEGA_MLA_CMP_DECODE_STRATEGY
        )
        rope_specs = set()
        sparse_ratios = set()
        for layer in self.model.layers:
            attention = layer.attn
            if not attention.is_mla_rank:
                continue
            if attention.use_mega_mla_decode:
                attention.mega_mla_backend = MegaMlaBackend(attention, strategy=strategy)
                rope_specs.add(("win" if attention.attention_type == "win" else "comp", True))
            else:
                sparse_ratios.add(attention.compress_ratio)
        self.decode_sparse_metadata_ratios = tuple(ratio for ratio in (0, 2, 1) if ratio in sparse_ratios)
        register_decode_backend(self, f"mega_mla_{strategy}",
                                rope_specs=rope_specs, prepare=MegaMlaBackend.prepare_metadata)

    @staticmethod
    def update_model_cfg(config, infer_config: InferenceConfig):
        """Set the chat template default before the engine shares the tokenizer."""
        config.tokenizer.enable_thinking = infer_config.model_config.custom_params.get("enable_thinking", True)

    @staticmethod
    def check_model_config_before_loading(config, infer_config):
        model_config = infer_config.model_config
        custom_params = model_config.custom_params
        fused_ar_mhc_enabled(custom_params)
        parallel_config = infer_config.parallel_config
        scheduler_config = infer_config.scheduler_config

        enable_deepinfer_kernel = custom_params.get("enable_deepinfer_kernel", False)
        if enable_deepinfer_kernel:
            if config.topk_method != "noaux_tc":
                raise ValueError("mega_gate requires noaux_tc routing")
            logger.warning_once(
                "The mega_gate operator is enabled. "
                "The standalone gate_topk operator configuration will have no effect."
            )

        if use_mega_mla(infer_config):
            if (config.hidden_size, config.q_lora_rank, config.head_dim, config.qk_rope_head_dim) != (
                5120, 1280, 512, 64
            ):
                raise ValueError("The Mega kernels require hidden/rank/head/rope=5120/1280/512/64")
            if config.rms_norm_eps != 1e-20 or config.quant_config.mm_quant_mode != "w8a8mxfloat8":
                raise ValueError("The Mega kernels require MXFP8 weights and rms_norm_eps=1e-20")

        kv_cache_quant_mode = config.quant_config.kv_cache_quant_mode
        if kv_cache_quant_mode != "float8":
            raise ValueError(
                f"{kv_cache_quant_mode=} is unsupported; DeepSeek V4.1 requires "
                "quantization_config.kv_cache_scheme with type='float' and num_bits=8."
            )

        engram_tp_size = int(custom_params.get("engram_tp_size", 1))
        enable_engram_offload = custom_params.get("enable_engram_offload", False)
        world_size = parallel_config.world_size
        if engram_tp_size <= 0 or world_size % engram_tp_size != 0:
            raise ValueError(
                f"engram_tp_size={engram_tp_size} must be positive and divide world_size={world_size}"
            )
        if engram_tp_size > world_size:
            raise ValueError(
                f"engram_tp_size={engram_tp_size} can not be greater than world_size={world_size}"
            )
        if enable_engram_offload and world_size > 1:
            device_count = torch.npu.device_count()
            if world_size <= device_count and engram_tp_size < world_size:
                raise ValueError(
                    f"Got engram_tp_size={engram_tp_size}, "
                    f"world_size={world_size}, device_count={device_count}; "
                    "set engram_tp_size=world_size to keep host storage "
                    "non-redundant."
                )
            if world_size > device_count and engram_tp_size < device_count:
                raise ValueError(
                    f"Got engram_tp_size={engram_tp_size}, "
                    f"world_size={world_size}, device_count={device_count}; "
                    "set engram_tp_size to at least device_count so host "
                    "storage remains non-redundant."
                )

        exe_mode = model_config.exe_mode
        enable_cache_compile = model_config.enable_cache_compile
        enable_superkernel = custom_params.get("enable_superkernel", False)
        unsafe_skip_capture_validation = custom_params.get(
            "unsafe_skip_npugraph_capture_validation", False
        )
        moe_chunk_max_len = custom_params.get("moe_chunk_max_len", 65536)
        with_ckpt = model_config.with_ckpt

        if not isinstance(unsafe_skip_capture_validation, bool):
            raise TypeError(
                "custom_params.unsafe_skip_npugraph_capture_validation must be a boolean"
            )
        if unsafe_skip_capture_validation and exe_mode != "npugraph_ex":
            raise ValueError(
                "custom_params.unsafe_skip_npugraph_capture_validation only supports "
                "exe_mode='npugraph_ex'; "
                f"got exe_mode='{exe_mode}'"
            )
        if enable_superkernel:
            # DeepSeek-V4.1 marks SuperKernel scopes via the npugraph_ex-only
            # torch.npu.super_kernel_scope_begin/end APIs, and SuperKernel
            # fusion under npugraph_ex requires static kernel compile.
            if exe_mode != "npugraph_ex":
                raise ValueError(
                    "custom_params.enable_superkernel only supports "
                    "exe_mode='npugraph_ex'; "
                    f"got exe_mode='{exe_mode}'"
                )
            if not model_config.enable_static_kernel:
                raise ValueError(
                    "custom_params.enable_superkernel requires "
                    "model_config.enable_static_kernel=True"
                )
        if (
            isinstance(moe_chunk_max_len, bool)
            or not isinstance(moe_chunk_max_len, int)
            or moe_chunk_max_len <= 0
        ):
            raise ValueError(f"{moe_chunk_max_len=} should be a positive integer.")
        if not with_ckpt and not model_config.force_eplb:
            raise ValueError(f"{model_config.force_eplb=} must be True if {with_ckpt =}!")

        low_latency_tp = bool(custom_params.get("low_latency_tp", False))
        if low_latency_tp:
            if parallel_config.world_size % 2:
                raise ValueError("low_latency_tp requires an even world_size for MLA/LI rank pairs")
            if exe_mode not in ("eager", "npugraph_ex"):
                raise ValueError("low_latency_tp uses native streams; select eager or npugraph_ex")
            if parallel_config.attn_tp_size <= 1:
                raise ValueError("low_latency_tp requires attn_tp_size > 1")
            if parallel_config.attn_tp_size != parallel_config.world_size:
                raise ValueError("low_latency_tp requires attn_tp_size == world_size")
            # Low-latency TP keeps one identical token layout through the model.
            for tp_name in (
                "moe_tp_size", "o_proj_tp_size", "lmhead_tp_size",
                "embed_tp_size", "dense_tp_size", "shared_tp_size",
            ):
                setattr(parallel_config, tp_name, parallel_config.world_size)
            parallel_config.attn_dp_size = 1
            parallel_config.embed_dp_size = 1
            parallel_config.moe_ep_size = 1
            if config.num_attention_heads % parallel_config.attn_tp_size != 0:
                raise ValueError("num_attention_heads must be divisible by attn_tp_size")
            if config.o_groups % parallel_config.attn_tp_size != 0:
                raise ValueError("o_groups must be divisible by attn_tp_size")
            if config.moe_intermediate_size % parallel_config.moe_tp_size != 0:
                raise ValueError("moe_intermediate_size must be divisible by moe_tp_size")
            if model_config.force_eplb:
                raise ValueError("Basic MoE TP requires force_eplb=False for identical routing on all ranks")
        elif parallel_config.attn_tp_size > 1:
            raise ValueError(f"{parallel_config.attn_tp_size=} is not supported yet! "
                             "Set low_latency_tp=True to enable the low-latency TP path.")
        elif parallel_config.moe_ep_size == 1 and parallel_config.world_size > 1:
            # Prefill runs moe_infer_double_routing, a pure-EP strategy whose
            # moe_ep group is None when moe_ep_size==1; use EP for DP attention.
            raise ValueError(
                f"{parallel_config.moe_ep_size=} is not supported with low_latency_tp=False "
                f"and {parallel_config.world_size=}: prefill MoE double routing is a pure-EP "
                "strategy. Use moe_tp_size=1 (moe_ep_size=world_size) for DP attention."
            )

        megamoe_mode = get_megamoe_mode(infer_config)
        modes = ("native", "ascendc", "prefill_ascendc", "decode_ascendc", "deepgemm")
        if megamoe_mode not in modes:
            raise ValueError(f"kernel_config.megamoe={megamoe_mode!r} must be one of {', '.join(modes)}.")
        if megamoe_mode != "native":
            if parallel_config.moe_ep_size <= 1 or parallel_config.moe_tp_size != 1:
                raise ValueError("MegaMoE requires MoE EP (moe_ep_size > 1 and moe_tp_size == 1).")
            if config.n_routed_experts % parallel_config.moe_ep_size:
                raise ValueError("MegaMoE requires the routed expert count to be divisible by moe_ep_size.")
            if not 0 < config.num_experts_per_tok <= config.n_routed_experts:
                raise ValueError("MegaMoE requires top-k between 1 and the routed expert count.")
            quant_config = getattr(config, "quant_config", None)
            gmm_quant_mode = None if quant_config is None else quant_config.gmm_quant_mode
            # "w4a8float4" is accepted because update_gmm_quant_mode normalizes it
            # to "w4a8mxfloat4" during model construction (MegaMoE only runs there).
            if gmm_quant_mode not in ("w4a8mxfloat4", "w4a8float4"):
                raise ValueError(
                    f"MegaMoE with gmm_quant_mode={gmm_quant_mode} "
                    "is not supported yet."
                )

        dynamo_feat = enable_cache_compile or enable_superkernel
        if exe_mode == "eager" and dynamo_feat:
            raise ValueError(f"{exe_mode=} does not support cache compile or superkernel!")

        if parallel_config.cp_size > 1 and scheduler_config.cp_mini_batch < 1:
            raise ValueError(f"when cp enabled, {scheduler_config.cp_mini_batch=} should be positive")

    def check_model_settings(self):
        # hc_pre/hc_post stay bound for the last-layer / engram-adjacent / first-layer
        # fallback paths not covered by the mega_mhc fusion.
        op_types = ("attn_prologue", "attn_epilogue", "gate_topk", "indexer_prolog_qw", "hc_pre", "hc_post")
        self.update_op_kernel_dict(op_types)

    def update_op_kernel_dict(self, op_types, kernel_overrides=None):
        """Bind requested implementations using kernel_config."""
        auto_import_modules(f"{__package__}.modules.op_impls")
        kernel_config = {
            **self.infer_config.model_config.custom_params.get("kernel_config", {}),
            **(kernel_overrides or {}),
        }
        platform_version = self.infer_config.model_config.platform_version.value.lower()

        for op_type in op_types:
            if op_type in kernel_config:
                kernel_impl = kernel_config[op_type]
                used_kernel = f"{op_type}_{kernel_impl}_{platform_version}"
                if used_kernel not in OpKernel.KERNEL_MAP:
                    raise ValueError(
                        f"Unsupported kernel implementation {used_kernel!r} for {op_type!r}."
                    )
            else:
                # No explicit key: default ascendc; tilelang when enable_tilelang; fall back to native.
                kernel_impl = "tilelang" if kernel_config.get("enable_tilelang") else "ascendc"
                if f"{op_type}_{kernel_impl}_{platform_version}" not in OpKernel.KERNEL_MAP:
                    kernel_impl = "native"
                if f"{op_type}_{kernel_impl}_{platform_version}" not in OpKernel.KERNEL_MAP:
                    raise ValueError(f"No kernel implementation available for {op_type!r}.")
                used_kernel = f"{op_type}_{kernel_impl}_{platform_version}"
            OpKernel.op_impl_apply(op_type, used_kernel)
            self.selected_op_kernels[op_type] = used_kernel
            logger.info("%s use impl %s", op_type, used_kernel)

    def process_weights_after_loading(self):
        """
        Do weight transpose, format cast to NZ, and scale dtype cast after loading weights.
        """
        float_scales_map = [
            "gate_up_proj",
            "q_b_proj",
            "wq_b",
        ]
        float_smooth_scales_map = [
            "down_proj"
        ]
        enable_weight_nz = self.infer_config.model_config.enable_weight_nz
        indexer_prolog_qw_kernel = getattr(self, "selected_op_kernels", {}).get(
            "indexer_prolog_qw", ""
        )
        use_indexer_prolog_qw = indexer_prolog_qw_kernel.startswith(
            "indexer_prolog_qw_ascendc_"
        )

        indexer_weights_stream = None
        for module_name, module in self.named_modules():
            # Create native Q/W resources after kernel selection, before graph capture.
            if (isinstance(module, Attention) and module.low_latency_tp and module.compress_ratio > 0
                    and module.indexer is not None and not use_indexer_prolog_qw):
                if indexer_weights_stream is None:
                    indexer_weights_stream = create_stream("separate_mla_weights")
                module.indexer_weights_stream = indexer_weights_stream
            if (isinstance(module, Indexer)
                    and self.low_latency_tp):
                module.use_fused_prolog_qw = use_indexer_prolog_qw
            if module_name.endswith("compressor.norm"):
                module.weight.data = module.weight.data.to(torch.float32)
            if module_name.endswith("attn.indexer.k_norm"):
                module.weight.data = module.weight.data.to(torch.float32)

            if module_name.startswith("vision_model.") and isinstance(module, nn.Linear):
                if enable_weight_nz:
                    module.weight.data = torch_npu.npu_format_cast(module.weight.data, 29)
                continue

            if "wo_a" in module_name:
                config = self.config
                head_dim_per_group = config.num_attention_heads * config.head_dim // config.o_groups
                module.weight.data = module.weight.data.view(-1, config.o_lora_rank, head_dim_per_group) \
                                                   .transpose(1, 2).contiguous()
                if config.quant_config.mm_quant_mode == "w8a8mxfloat8":
                    scale_data = reshape_mx_scale(module.weight_scale.data)
                    module.weight_scale.data = scale_data.view(-1, config.o_lora_rank, *scale_data.shape[1:]) \
                                                   .transpose(1, 2).contiguous()
                elif config.quant_config.mm_quant_mode == "w8a8hifloat8":
                    scale_data = torch_npu.npu_trans_quant_param(
                        module.weight_scale.data.to(torch.float32).npu())
                    module.weight_scale.data = (
                        scale_data.view(-1, config.o_lora_rank, *scale_data.shape[1:])
                        .transpose(1, 2)[0, 0].contiguous())
                if enable_weight_nz and config.quant_config.mm_quant_mode != "w8a8hifloat8":
                    module.weight.data = torch_npu.npu_format_cast(module.weight.data, 29)
                continue

            quant_method = getattr(module, "quant_method", None)
            scales_dtype = {}
            for scale_name in float_scales_map:
                if scale_name in module_name:
                    scales_dtype["scale_dtype"] = torch.float
                    break

            for smooth_scale_name in float_smooth_scales_map:
                if smooth_scale_name in module_name:
                    scales_dtype["smooth_scale_dtype"] = torch.float
                    break

            is_wq_b_transpose = self.config.num_attention_heads * self.config.head_dim > MATMUL_MAX_AXIS_VALUE
            is_c1a_compressor = (
                module_name.endswith(".compressor.wkv")
                and self.get_submodule(module_name.rsplit(".", 1)[0]).compress_ratio == 1
            )
            is_ffn_gate = module_name.endswith(".ffn.gate")
            is_weight_nz = enable_weight_nz and not (
                ("compressor" in module_name and not is_c1a_compressor)
                or is_ffn_gate
                or (self.megamoe_backend is not None and ".shared_experts." in module_name)
                or (is_wq_b_transpose and "attn.wq_b" in module_name)
                or ("markov_w2" in module_name)
                or ("confidence_head" in module_name)
            )

            is_transpose = False if "compressor" in module_name else True
            # mega_gate requires the weight data without transpose.
            if (is_ffn_gate
                    and isinstance(self.get_submodule(module_name.rsplit(".", 1)[0]), DeepseekV41MegaGateMoE)):
                # Mega Gate consumes contiguous ND [experts, hidden] weights.
                is_transpose = False

            # Indexer prologue kernels consume output-major weights in
            # FRACTAL_NZ.  The K prologue uses the same layout for wk.
            is_indexer_prolog_qw_weight = (
                module_name.endswith("attn.indexer.wk")
                or (
                    use_indexer_prolog_qw
                    and module_name.endswith(("attn.indexer.wq_b", "attn.indexer.weights_proj"))
                )
            )
            is_weight_nz = is_indexer_prolog_qw_weight or is_weight_nz

            is_transpose = is_transpose and not is_indexer_prolog_qw_weight
            if isinstance(quant_method, QuantizeMethodBase):
                extra_kwargs = {}
                if isinstance(quant_method, W4A4MxFp4MoEGMMMethod):
                    extra_kwargs = {
                        "enable_dynamic_graph": self.infer_config.model_config.enable_dynamic_graph,
                        "exe_mode": self.infer_config.model_config.exe_mode,
                    }
                quant_method.process_weights_after_loading(
                    module,
                    is_nz=is_weight_nz,
                    is_transpose=is_transpose,
                    scales_dtype=scales_dtype,
                    **extra_kwargs
                )

            moe_quant_methods = (
                Fp8PerTileMoEGMMMethod,
            )
            if isinstance(quant_method, moe_quant_methods) and self.moe_ep_size > 1:
                all_experts_smooth_scale = module.smooth_scale_1.data.new_empty(
                    module.smooth_scale_1.data.shape[0] * self.moe_ep_size,
                    module.smooth_scale_1.data.shape[1],
                )
                dist.all_gather_into_tensor(
                    all_experts_smooth_scale,
                    module.smooth_scale_1.data,
                    group=self.comm_manager.get_group("moe_ep_group"),
                )
                module.smooth_scale_1.data = all_experts_smooth_scale

        # Engram gate weights are fixed; keep their casts/product out of the
        # inference streams, particularly when they overlap persistent MegaMoE.
        for module in self.modules():
            if isinstance(module, Engram):
                module.prepare_inference_weights()

        self._initialize_attention_projections()

        # Fixed inference weights: gather once, before warm-up and graph capture.
        for module in self.modules():
            needs_full_attn_sink = (
                isinstance(module, Attention)
                and module.use_separate_mla
                and module.is_mla_rank
                and module.attn_tp_size > 1
                and not getattr(module, "split_q_heads", False)
            )
            if needs_full_attn_sink:
                module.full_attn_sink = module.attn_sink.new_empty(module.n_heads)
                dist.all_gather_into_tensor(
                    module.full_attn_sink, module.attn_sink.detach().contiguous(),
                    group=self.comm_manager.get_group(module.attn_group_name),
                )
        # Skip draft model instances (e.g. DSpark passes is_dspark=True and has no shared compressed layers).
        if not self.is_dspark and use_mega_mla(self.infer_config):
            self._initialize_mega_mla()

        if self.megamoe_backend is not None:
            release_layer = (
                getattr(self.megamoe_backend, "release_layer", None)
                if self.disagg_mode == "PREFILL"
                else None
            )
            for module in self.modules():
                if isinstance(module, MoE):
                    self.megamoe_backend.prepare_layer(module)
                    if release_layer is not None:
                        release_layer(module)

        if use_mega_mla_continuous(self.infer_config) and not self.is_dspark:
            from .modules.mega_mla_continuous import initialize_mega_mla_continuous
            initialize_mega_mla_continuous(self)
        if use_attn_post(self.infer_config):
            namespace = getattr(self, "graph_cache_namespace", "dsv41")
            self.graph_cache_namespace = f"{namespace}_attn_post_tp{self.oproj_tp_size}_target_only"
        if self.source_split_heads:
            namespace = getattr(self, "graph_cache_namespace", "dsv41")
            self.graph_cache_namespace = f"{namespace}_qhead_h{self.source_split_heads}"
        if not self.is_dspark:
            self._initialize_mega_modules()
            if prepare_contexts(self) is not None:
                namespace = getattr(self, "graph_cache_namespace", "dsv41")
                self.graph_cache_namespace = f"{namespace}_fused_ar_mhc"

    @staticmethod
    def _repeat_batch(tensor, repeat_num):
        if repeat_num == 1:
            return tensor
        return tensor.repeat(repeat_num, *[1] * (tensor.dim() - 1))

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model

    def update_kv_quant_settings(self):
        self.config.quant_config.set_quant_mode("li_cache_quant_mode", "unquant")

    def update_gmm_quant_mode(self):
        if self.platform_version == PlatformVersion.ASCEND_950 and "w4" in self.config.quant_config.gmm_quant_mode \
            and "mx" not in self.config.quant_config.gmm_quant_mode:
            self.config.quant_config.gmm_quant_mode = \
                self.config.quant_config.gmm_quant_mode.replace("float", "mxfloat")

    def get_parallel_settings(self):
        self.embed_tp_size = self.infer_config.parallel_config.embed_tp_size
        self.attn_dp_size = self.infer_config.parallel_config.attn_dp_size
        self.attn_tp_size = self.infer_config.parallel_config.attn_tp_size
        self.oproj_tp_size = oproj_group_size(self.infer_config)
        self.cp_size = self.infer_config.parallel_config.cp_size
        self.moe_ep_size = self.infer_config.parallel_config.moe_ep_size
        self.moe_tp_size = self.infer_config.parallel_config.moe_tp_size
        self.lmhead_tp_size = self.infer_config.parallel_config.lmhead_tp_size
        self.moe_dp_size = self.infer_config.parallel_config.world_size // self.moe_tp_size
        self.embed_dp_size = self.infer_config.parallel_config.embed_dp_size

    def init_parallel_comm_group(self):
        if self.comm_manager is None:
            raise ValueError("DeepseekV41ForCausalLM requires comm_manager to initialize communication groups.")

        world_size = self.world_size
        platform_version = self.platform_version
        if self.low_latency_tp:
            self.comm_manager.register_group(
                name="separate_mla_pair",
                subgroups=[[rank, rank + 1] for rank in range(0, world_size, 2)],
                allow_physical_reuse=False,
                platform_version=platform_version,
            )
            self.comm_manager.register_group(
                name="separate_mla_tp",
                subgroups=[list(range(0, world_size, 2))],
                platform_version=platform_version,
            )
        self.comm_manager.register_group(
            name="attn_tp_group",
            group_num=self.world_size // self.attn_tp_size,
            group_size=self.attn_tp_size,
            platform_version=platform_version,
        )
        self.comm_manager.register_group(
            name="oproj_tp_group",
            group_num=world_size // self.oproj_tp_size,
            group_size=self.oproj_tp_size,
            platform_version=platform_version,
        )
        self.comm_manager.register_group(
            name="embed_tp_group",
            group_num=self.embed_dp_size,
            group_size=self.embed_tp_size,
            platform_version=platform_version,
        )
        self.comm_manager.register_group(
            name="lmhead_tp_group",
            group_num=world_size // self.lmhead_tp_size,
            group_size=self.lmhead_tp_size,
            platform_version=platform_version,
        )

        self.comm_manager.register_group(
            name="moe_tp_group",
            group_num=self.moe_dp_size,
            group_size=world_size // self.moe_dp_size,
            platform_version=platform_version,
        )

        moe_ep_group_type = None if self.platform_version != PlatformVersion.ASCEND_950 else 0
        # 950 use default group for prefill moe
        self.comm_manager.register_group(
            name="moe_ep_group",
            group_num=self.moe_tp_size,
            group_size=world_size // self.moe_tp_size,
            group_stride=self.moe_tp_size,
            group_type=moe_ep_group_type,
            platform_version=platform_version,
        )

        if self.engram_tp_size > 1 and self.with_engram:
            for layer_id in self.config.engram_layer_ids:
                self.comm_manager.register_group(
                    name=f"engram_tp_group_{layer_id}",
                    group_num=world_size // self.engram_tp_size,
                    group_size=self.engram_tp_size,
                    platform_version=platform_version,
                    # Keep one physical communication domain per Engram layer.
                    allow_physical_reuse=False,
                )

        if not self.low_latency_tp and not self.decode_megamoe:
            # The low-latency TP path uses AllReduce, never MC2 dispatch/combine.
            moe_ep_mc2_group_type = None if self.platform_version != PlatformVersion.ASCEND_950 else 3
            is_full_mesh_v2 = self.platform_version != PlatformVersion.ASCEND_950
            hccl_buffer_size = calc_moe_hccl_buffer_size(
                self.infer_config, self.config, is_full_mesh_v2=is_full_mesh_v2
            )
            self.comm_manager.register_group(
                name="moe_ep_group_mc2",
                group_num=self.moe_tp_size,
                group_size=self.moe_ep_size,
                group_stride=self.moe_tp_size,
                return_name=True,
                allow_physical_reuse=False,
                hccl_buffer_size=hccl_buffer_size,
                group_type=moe_ep_mc2_group_type,
                platform_version=platform_version,
            )
        if self.prefill_megamoe or self.decode_megamoe:
            # MegaMoE path does not support MoE TP yet; check_model_config_before_loading
            # guarantees self.moe_tp_size == 1 before communication groups are built.
            self.comm_manager.register_group(
                name=self.megamoe_ep_group_name,
                group_num=self.moe_tp_size,
                group_size=self.moe_ep_size,
                group_stride=self.moe_tp_size,
                group_type=3 if get_megamoe_mode(self.infer_config) == "deepgemm" else None,
                return_name=True,
                allow_physical_reuse=False,
                platform_version=platform_version,
            )
        self.comm_manager.register_group(
            name="cp_group",
            group_num=world_size // self.cp_size,
            group_size=self.cp_size,
            group_stride=1,
            platform_version=platform_version,
        )

    def gather_cp_last_token_hidden(self, outputs, attn_metadata):
        num_tokens, hidden_size = outputs.shape
        cp_metadata = attn_metadata["cp_metadata"]
        batch_size = cp_metadata["batch_size"]
        half_tokens = num_tokens // 2
        # Local tokens are request major within each half, so a request starts after the segments
        # of the requests before it.
        request_offsets, offset = [], 0
        for segment_len in cp_metadata["segment_lens"]:
            request_offsets.append(offset)
            offset += segment_len

        last_hidden = outputs.new_zeros((batch_size, 1, hidden_size))
        for request in range(batch_size):
            if self.global_rank != cp_metadata["last_segment_rank"][request]:
                continue
            local_offset = request_offsets[request] + cp_metadata["last_kv_len"][request] - 1
            if cp_metadata["last_segment_half"][request] == "next":
                local_offset += half_tokens
            last_hidden[request, 0].copy_(outputs[local_offset])
        # Only the owner rank writes data; sum broadcasts the selected hidden state across the CP group.
        dist.all_reduce(last_hidden, group=self.comm_manager.get_group("cp_group"))
        return last_hidden

    def forward_lm_head(self, outputs, kv_len, is_prefill=True, attn_metadata=None):
        num_tokens, hidden_size = outputs.shape
        seq_used_q = attn_metadata.get("seq_used_q")
        bs = seq_used_q.numel()
        if is_prefill:
            if self.cp_size > 1 and not self.model.enable_ced_prefill_tail:
                outputs = self.gather_cp_last_token_hidden(outputs, attn_metadata)
            else:
                if self.model.enable_ced_prefill_tail:
                    # CED tail outputs hold only the last window tokens; the final token
                    # of each request is the last row of its packed tail block.
                    tail_lens = seq_used_q.clamp(max=self.model.ced_tail_len)
                    gather_index = torch.cumsum(tail_lens, dim=0) - 1
                else:
                    gather_index = kv_len - 1
                gather_index = gather_index.unsqueeze(1).repeat(1, outputs.shape[-1])
                outputs = torch.gather(outputs, 0, gather_index).view(-1, 1, hidden_size)
            q_len = 1 # prefill takes the last token
        else: # combine bs and q_len axes for lm_head
            outputs = outputs.view(num_tokens, 1, hidden_size)
            q_len = num_tokens // bs
        if (self.attn_dp_size == 1) or (self.lmhead_tp_size == 1):
            hidden_states = outputs
        else:
            # allgather: (bs / attn_dp, hidden_size) -> (bs, hidden_size)
            hidden_states = torch.empty_like(outputs).repeat(self.lmhead_tp_size, 1, 1)
            dist.all_gather_into_tensor(hidden_states, outputs, group=self.comm_manager.get_group("lmhead_tp_group"))

        logits = self.lm_head(hidden_states) # (lmhead_tp_size * bs / attn_dp, 1, vocab_size / lmhead_tp_size)
        if self.lmhead_tp_size > 1: # -> (bs / attn_dp, 1, vocab_size)
            if self.attn_dp_size == 1:
                new_logits = torch.empty_like(logits).repeat(self.lmhead_tp_size, 1, 1)
                dist.all_gather_into_tensor(new_logits, logits, group=self.comm_manager.get_group("lmhead_tp_group"))
            else:
                new_logits = torch.empty_like(logits).view(-1)
                dist.all_to_all_single(new_logits, logits.view(-1), \
                        group=self.comm_manager.get_group("lmhead_tp_group"))

            # transpose: (lmhead_tp_size * bs / attn_dp, vocab_size / lmhead_tp_size) -> (bs / attn_dp, vocab_size)
            new_logits = new_logits.reshape(
                self.lmhead_tp_size, bs * q_len, logits.shape[1], -1).permute(1, 2, 0, 3)
            logits = new_logits.reshape(bs * q_len, logits.shape[1], self.config.vocab_size)
        logits = logits.reshape(bs, q_len, -1).float()
        return logits

    def init_cache_dim(self):
        self.cache_dim = get_kv_cache_dim(self.config.head_dim)

    def generate_kernel_metadata(self, attn_metadata):
        enable_metadata_multi_streams = self.enable_multi_streams
        use_continuous = attn_metadata.get("use_mega_mla_continuous", False)
        metadata_stream = attn_metadata.get("metadata_stream")
        metadata_event = attn_metadata.get("metadata_event", self.metadata_event)
        main_stream = torch.npu.current_stream() if enable_metadata_multi_streams else None
        if (attn_metadata["is_prefill"] and self.cp_size > 1
                and not attn_metadata.get("is_ced_prefill_tail", False)):
            # Each zigzag segment runs its own attention call and needs its own tiling metadata.
            target_metadata = [attn_metadata["prev"], attn_metadata["next"]]
        else:
            target_metadata = [attn_metadata]

        record_event(enable_metadata_multi_streams, metadata_event, 0)
        with npu_stream_switch(enable_metadata_multi_streams, metadata_stream):
            wait_event(enable_metadata_multi_streams, metadata_event, 0)
            device = attn_metadata["position_ids"].device
            for cur_metadata in target_metadata:
                win_topk_length = cur_metadata["win_topk_length"]
                ratios = ((0, 2, 1) if attn_metadata["is_prefill"] else
                          getattr(self, "decode_sparse_metadata_ratios", (0, 2, 1)))
                if use_continuous and self.mega_mla_continuous_layers:
                    ratios = (0,)
                for ratio in ratios:
                    attention_type = "win" if ratio == 0 else f"c{ratio}a"
                    cmp_topk_length = cur_metadata["cmp_topk_length_by_ratio"][str(ratio)]
                    head_variants = [(False, self.config.num_attention_heads)]
                    if ratio > 0 and self.source_split_heads and not use_continuous:
                        head_variants.append((True, self.source_split_heads))

                    for is_local_q, num_heads_q in head_variants:
                        if is_local_q:
                            metadata = self._native_mqsmla_entry[1](
                                ori_topk_length=win_topk_length,
                                cmp_topk_length=cmp_topk_length,
                                cu_seqlens_q=cur_metadata["cu_seq_lens_q"],
                                seqused_ori_kv=cur_metadata["actual_seq_k"],
                                seqused_cmp_kv=cur_metadata["compressed_seq_lens"][str(ratio)],
                                num_heads_q=num_heads_q,
                                num_heads_kv=1,
                                head_dim=self.config.head_dim,
                                quant_mode=1,
                                ori_topk=cur_metadata["win_sparse_indices"].shape[-1],
                                cmp_topk=self.config.index_topk,
                                layout_q="TND",
                                layout_kv="PA_BBND",
                                has_ori_kv=True,
                                has_cmp_kv=True,
                            )
                        else:
                            metadata = self.sparse_attn_metadata_ops(
                                ori_topk_length=win_topk_length,
                                cmp_topk_length=cmp_topk_length,
                                cu_seqlens_q=cur_metadata["cu_seq_lens_q"],
                                num_heads_q=num_heads_q,
                                num_heads_kv=1,
                                head_dim=self.config.head_dim,
                                quant_mode=1,
                                layout_q="TND",
                                layout_kv="PA_BBND",
                                has_ori_kv=True,
                                has_cmp_kv=ratio > 0,
                            )
                        metadata = metadata.to(device, non_blocking=True)
                        suffix = f"_h{num_heads_q}" if is_local_q else ""
                        cur_metadata["kernel_metadata"][f"{attention_type}{suffix}_metadata"] = metadata
                        record_stream(enable_metadata_multi_streams, metadata, main_stream)

            # Layer 0 only needs sparse-attention metadata.  Let it start
            # before the independent Indexer metadata is completed.
            record_event(enable_metadata_multi_streams, metadata_event, 1)
            # Each zigzag segment scores the cache on its own lengths, so it needs its own
            # Indexer metadata as well.
            for cur_metadata in target_metadata:
                self._generate_li_kernel_metadata(cur_metadata, main_stream)
            record_event(enable_metadata_multi_streams, metadata_event, 2)
            if attn_metadata.get("use_mega_mla_continuous", False) and self.mega_mla_continuous_layers:
                from .modules.mega_mla_continuous import prepare_source_inputs
                prepare_source_inputs(attn_metadata, self.model.mega_mla_continuous_source_query_shapes,
                                      attn_metadata["cache_slot_mapping"]["win_kv"], metadata_stream, main_stream)
                if self.mega_mla_continuous_metadata_event is not None:
                    self.mega_mla_continuous_metadata_event.record()
                    attn_metadata["mega_mla_continuous_inputs"]["ready_event"] = self.mega_mla_continuous_metadata_event

    def _generate_li_kernel_metadata(self, attn_metadata, main_stream):
        """Generate and publish the fixed V4.1 QLI/QSLI metadata."""
        enable_metadata_multi_streams = self.enable_multi_streams
        position_ids = attn_metadata["position_ids"]
        candidate_topk = self.config.candidate_topk_blocks
        candidate_size = self.config.candidate_block_size
        qli_ratio = 2
        qli_candidate_ratio = 1
        qsli_ratio = 1

        qli_metadata = self.quant_lightning_indexer_metadata_ops(
            cu_seqlens_q=attn_metadata["cu_seq_lens_q"],
            seqused_q=None,
            seqused_k=attn_metadata["compressed_seq_lens"][str(qli_ratio)],
            cmp_residual_k=attn_metadata["compressed_seq_remainders"][str(qli_ratio)],
            batch_size=attn_metadata["actual_seq_k"].shape[0],
            max_seqlen_q=-1,
            max_seqlen_k=-1,
            num_heads_q=self.config.index_n_heads,
            num_heads_k=1,
            head_dim=self.config.index_head_dim,
            topk=self.config.index_topk,
            mask_mode=3,
            cmp_ratio=qli_ratio,
            layout_q="TND",
            layout_k="PA_BBND",
            candidate_topk_blocks=-1,
            candidate_block_size=-1,
        ).to(position_ids.device, non_blocking=True)
        attn_metadata["kernel_metadata"]["c2a_qli_metadata"] = qli_metadata
        record_stream(enable_metadata_multi_streams, qli_metadata, main_stream)

        qli_candidate_metadata = self.quant_lightning_indexer_metadata_ops(
            cu_seqlens_q=attn_metadata["cu_seq_lens_q"],
            seqused_q=None,
            seqused_k=attn_metadata["compressed_seq_lens"][str(qli_candidate_ratio)],
            cmp_residual_k=None,
            batch_size=attn_metadata["actual_seq_k"].shape[0],
            max_seqlen_q=-1,
            max_seqlen_k=-1,
            num_heads_q=self.config.index_n_heads,
            num_heads_k=1,
            head_dim=self.config.index_head_dim,
            topk=self.config.index_topk,
            mask_mode=3,
            cmp_ratio=qli_candidate_ratio,
            layout_q="TND",
            layout_k="PA_BBND",
            candidate_topk_blocks=candidate_topk,
            candidate_block_size=candidate_size,
        ).to(position_ids.device, non_blocking=True)
        attn_metadata["kernel_metadata"]["c1a_qli_candidate_metadata"] = qli_candidate_metadata
        record_stream(enable_metadata_multi_streams, qli_candidate_metadata, main_stream)

        if self.attention_data.use_mega_indexer and not self.is_dspark and not attn_metadata["is_prefill"]:
            return

        candidate_lengths = torch.div(
            position_ids.reshape(-1) + qsli_ratio * candidate_size,
            qsli_ratio * candidate_size,
            rounding_mode="floor",
        ).clamp_min(1).clamp_max(candidate_topk).to(torch.int32).view(-1, 1)
        qsli_metadata = self.quant_sparse_lightning_indexer_metadata_ops(
            candidate_block_length=candidate_lengths,
            cu_seqlens_q=attn_metadata["cu_seq_lens_q"],
            seqused_q=None,
            seqused_k=attn_metadata["compressed_seq_lens"][str(qsli_ratio)],
            cmp_residual_k=None,
            batch_size=attn_metadata["actual_seq_k"].shape[0],
            max_seqlen_q=-1,
            max_seqlen_k=-1,
            num_heads_q=self.config.index_n_heads,
            num_heads_k=1,
            head_dim=self.config.index_head_dim,
            topk=self.config.index_topk,
            quant_mode=1,
            candidate_block_size=candidate_size,
            mask_mode=3,
            cmp_ratio=qsli_ratio,
            layout_q="TND",
            layout_k="PA_BBND",
        ).to(position_ids.device, non_blocking=True)
        attn_metadata["kernel_metadata"]["c1a_qsli_metadata"] = qsli_metadata
        record_stream(enable_metadata_multi_streams, qsli_metadata, main_stream)

    def _initialize_mega_modules(self):
        rope_specs, has_reindex, has_mega = set(), False, False
        for layer in self.model.layers:
            attn, indexer = layer.attn, layer.attn.indexer
            if indexer is not None and indexer.compress_ratio == 1:
                src = indexer.is_candidate_source
                if self.attention_data.use_mega_indexer and (src or indexer.uses_candidates):
                    indexer.fused = FusedIndexer(attn)
                    has_mega = True
                    if src:
                        rope_specs.add(("comp", False))
                    else:
                        has_reindex = True
            if attn.compressor is not None and attn.compressor.use_mega_compressor:
                attn.compressor.prepare_mega_weights()
                has_mega = True
        if has_mega:
            prepare = FusedIndexer.prepare_consumer_metadata if has_reindex else None
            register_decode_backend(self, "mega_compressor_indexer", rope_specs=rope_specs,
                                    prepare=prepare, prepare_resources=self._prepare_mega_resources)

    @staticmethod
    def _prepare_mega_resources(owner, metadata):
        tokens = metadata["position_ids"].numel()
        batch = metadata["seq_used_q"].numel()
        for layer in owner.model.layers:
            attention = layer.attn
            cache = owner.model.kv_cache_by_layer[attention.layer_idx]
            if attention.compressor is not None and attention.compressor.use_mega_compressor:
                attention.compressor.prepare_mega_program(batch, cache)
            if attention.indexer is not None and attention.indexer.fused is not None:
                fused = attention.indexer.fused
                if not fused.indexer.is_candidate_source:
                    fused.prepare_reindex_workspace(tokens, metadata, cache)

    def preprocess_mega_decode_inputs(self, model_inputs, is_prefill=False, **kwargs):
        model_inputs = DeepseekV41ForCausalLM.preprocess_model_inputs(self, model_inputs, is_prefill, **kwargs)
        metadata = model_inputs["attn_metadata"]
        if is_prefill:
            metadata["use_mega_mla_continuous"] = False
            return model_inputs
        from .modules.mega_mla_continuous import QUERY_ROW_ALIGNMENT

        # Position IDs contain one entry per packed query row, including decode padding.
        query_rows = metadata["position_ids"].numel()
        metadata["use_mega_mla_continuous"] = query_rows > 0 and query_rows % QUERY_ROW_ALIGNMENT == 0
        return model_inputs

    def preprocess_model_inputs(self, model_inputs: Dict, is_prefill=False, **kwargs):
        model_inputs = dict(model_inputs)

        attn_metadata = self.attention_data.build_attn_metadata(
            model_inputs.get("input_ids"),
            model_inputs.get("position_ids"),
            model_inputs.get("forward_metadata"),
            batch=model_inputs.get("batch"),
        )
        attn_metadata.update({"metadata_event": self.metadata_event})
        is_decode = not is_prefill and not attn_metadata["is_prefill"]
        contexts = None if self.is_dspark else self.comm_manager.mhc_contexts
        if contexts is not None and is_decode:
            tokens = attn_metadata["position_ids"].numel()
            if tokens not in SUPPORTED_ALL_REDUCE_MHC_TOKENS:
                raise ValueError(
                    f"AllReduceMhcNorm does not support T={tokens}. "
                    f"Only T={SUPPORTED_ALL_REDUCE_MHC_TOKENS} are supported. "
                    "Set kernel_config.fused_ar_mhc to 'native' to disable it."
                )
            attn_metadata["mhc_contexts"] = contexts
        model_inputs["attn_metadata"] = attn_metadata
        model_inputs.pop("batch", None)
        if (is_decode and not self.is_dspark and getattr(self.model, "decode_resource_steps", None)
                and self.infer_config.model_config.exe_mode == "npugraph_ex"
                and model_inputs["forward_metadata"].is_warm_up):
            prepare_decode_resources(self, model_inputs)
        return model_inputs

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        position_ids: torch.LongTensor = None,
        forward_metadata: ForwardMetaData = None,
        attn_metadata: Optional[Dict] = None,
        cur_topk_list: Optional[torch.Tensor] = None,
        visual_embeddings: Optional[torch.Tensor] = None,
        **kwargs
    ):
        is_prefill = forward_metadata.is_prefill
        self.generate_kernel_metadata(attn_metadata)

        # CED prefill tail: precompute the decoder-half metadata (and its attention
        # tiling) so the model can switch to the last sliding_window tokens after the
        # encoder boundary.
        if is_prefill and self.model.enable_ced_prefill_tail:
            if self.cp_size > 1:
                tail_attn_metadata = self.attention_data.build_ced_tail_metadata_cp(attn_metadata)
            else:
                tail_attn_metadata = self.attention_data.build_ced_tail_metadata(attn_metadata)
            tail_attn_metadata["metadata_event"] = self.metadata_event_tail
            self.generate_kernel_metadata(tail_attn_metadata)
            attn_metadata["ced_tail_metadata"] = tail_attn_metadata

        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model(
            input_ids=input_ids,
            position_ids=position_ids,
            attn_metadata=attn_metadata,
            is_prefill=is_prefill,
            cur_topk_list=cur_topk_list,
            visual_embeddings=visual_embeddings,
        ) # (num_tokens, hidden_size)

        auxiliary_hidden_states = None
        if isinstance(outputs, tuple):
            outputs, auxiliary_hidden_states = outputs
            if is_prefill and self.cp_size > 1 and not self.model.enable_ced_prefill_tail:
                auxiliary_hidden_states = self.model.gather_cp_tail(auxiliary_hidden_states, attn_metadata)
        prev_hidden_states = outputs
        if auxiliary_hidden_states is not None:
            prev_hidden_states = {
                "prev_hidden_states": prev_hidden_states,
                "auxiliary_hidden_states": auxiliary_hidden_states,
            }

        logits = self.forward_lm_head(outputs, attn_metadata["actual_seq_q"], is_prefill, attn_metadata)
        return logits, prev_hidden_states

    def prefill(
        self,
        **kwargs
    ):
        logits, prev_hidden_states = self.forward(
            is_prefill=True,
            **kwargs
        )
        return logits, prev_hidden_states

    def main_decode(
        self,
        **kwargs
    ):
        logits, prev_hidden_states = self.forward(
            is_prefill=False,
            **kwargs
        )
        return logits, prev_hidden_states

    def get_cache_info(
        self,
    ) -> ModelCacheInfo:
        layer_infos = []
        for layer_idx in range(len(self.model.layers)):
            layer_infos.append(
                LayerCacheInfo(
                    layer_idx=layer_idx,
                    caches=list(self.model.cache_entries_by_layer[layer_idx]),
                )
            )

        return ModelCacheInfo(
            num_layers=len(layer_infos),
            layer_infos=layer_infos,
            is_mla_backend=True,
        )

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> Set[str]:
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("gate_up_proj", "w1", 0),
            ("gate_up_proj", "w3", 1),
        ]

        repeat_loaded_weights_mapping = [] # (origin_name: repeat_loaded_name)

        # Params for expert weights and weight scales
        # (param_name, weight_name, expert_id, shard_id)
        expert_params_mapping = FusedMoEGMM.make_expert_params_mapping(
            ckpt_gate_proj_name="w1",
            ckpt_down_proj_name="w2",
            ckpt_up_proj_name="w3",
            num_experts=self.config.n_routed_experts)

        params_dict = dict(self.named_parameters())
        params_dict = adapt_safetensors_field(params_dict)
        is_replace_expert_scale_name = any("w13_weight_scale" in key for key in params_dict)
        loaded_params: Set[str] = set()
        dequant_cache = {}
        engram_dequant_cache = {}
        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue
            if ".ffn.shared_experts." in name or ".attn." in name:
                name = name.replace(".scale", ".weight_scale")
                if name.endswith(".weight_scale") and loaded_weight.dtype == torch.float8_e8m0fnu:
                    # Scales are repeated offline; preserve their E8M0 bits when loading.
                    loaded_weight = loaded_weight.view(torch.uint8)
            elif name.endswith(".engram.wkv.scale") and loaded_weight.dtype == torch.float8_e8m0fnu:
                loaded_weight = loaded_weight.view(torch.uint8)

            if self.enable_engram_offload and ".engram.embed." in name:
                base_name, attr = name.rsplit(".", 1)
                if attr in {"weight", "scale"}:
                    engram_dequant_cache.setdefault(base_name, {})[attr] = loaded_weight
                    cached = engram_dequant_cache[base_name]
                    if "weight" in cached and "scale" in cached:
                        param_name = f"{base_name}.weight"
                        if param_name not in params_dict:
                            raise KeyError(
                                f"Engram embedding parameter {param_name} was not found"
                            )
                        param = params_dict[param_name]
                        fp8_weight_loader = getattr(
                            param, "engram_fp8_weight_loader", None
                        )
                        if fp8_weight_loader is None:
                            raise RuntimeError(
                                f"Engram parameter {param_name} has no FP8 weight loader"
                            )
                        fp8_weight_loader(param, cached["weight"], cached["scale"])
                        loaded_params.add(param_name)
                        engram_dequant_cache.pop(base_name)
                    continue

            if name.startswith(("vision.", "aligner.", "image_")):
                param = params_dict.get(name)
                if param is not None:
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, loaded_weight)
                    loaded_params.add(name)
                continue

            for (origin_name, repeat_loaded_name) in repeat_loaded_weights_mapping:
                if origin_name not in name:
                    continue
                if name.replace(origin_name, repeat_loaded_name) not in params_dict:
                    continue
                param = params_dict[name.replace(origin_name, repeat_loaded_name)]
                weight_loader = getattr(param, "weight_loader",
                                            default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded_params.add(name.replace(origin_name, repeat_loaded_name))


            for (param_name, weight_name, shard_id) in stacked_params_mapping:
                # Skip non-stacked layers and experts (experts handled below).
                if weight_name not in name:
                    continue
                # We have mlp.experts[0].gate_proj in the checkpoint.
                # Since we handle the experts below in expert_params_mapping,
                # we need to skip here BEFORE we update the name, otherwise
                # name will be updated to mlp.experts[0].gate_up_proj, which
                # will then be updated below in expert_params_mapping
                # for mlp.experts[0].gate_gate_up_proj, which breaks load.
                if (("ffn.experts." in name) and name not in params_dict):
                    continue
                name = name.replace(weight_name, param_name)
                if name.endswith(".bias") and name not in params_dict:
                    continue
                if self.config.quant_config.mm_quant_mode != "w8a8float8":
                    name = name.replace(".scale", ".weight_scale")

                if name not in params_dict:
                    continue
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                for mapping in expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping
                    if weight_name not in name:
                        continue
                    name = name.replace(weight_name, param_name)
                    if is_replace_expert_scale_name:
                        name = name.replace("w13_scale", "w13_weight_scale").replace("w2_scale", "w2_weight_scale")

                    if name not in params_dict:
                        continue
                    is_gmm_w4mxfloat = ("w4" in self.config.quant_config.gmm_quant_mode and
                                       "mxfloat" in self.config.quant_config.gmm_quant_mode)
                    if is_gmm_w4mxfloat:
                        loaded_weight = loaded_weight.view(torch.uint8)
                    param = params_dict[name]
                    weight_loader = param.weight_loader
                    weight_loader(param,
                                  loaded_weight,
                                  name,
                                  shard_id=shard_id,
                                  expert_id=expert_id)
                    break
                else:
                    # The npu_transpose_batchmatmul op doesn't support the fp8 data type. The weight of wo_a needs
                    # to be converted to bf16.
                    if "wo_a" in name and self.config.quant_config.mm_quant_mode == "w8a8float8":
                        base_name, attr = name.rsplit(".", 1)
                        if base_name not in dequant_cache:
                            dequant_cache[base_name] = {}
                        dequant_cache[base_name][attr] = loaded_weight
                        if "weight" in dequant_cache[base_name] and "scale" in dequant_cache[base_name]:
                            data = dequant_cache.pop(base_name)
                            q_weight = data["weight"]
                            scale = data["scale"]
                            loaded_weight = weight_dequant(q_weight, scale)
                            name = f"{base_name}.weight"

                    if name.endswith(".bias") and name not in params_dict:
                        continue

                    if self.config.quant_config.mm_quant_mode != "w8a8float8":
                        name = name.replace(".scale", ".weight_scale")

                    if name not in params_dict:
                        continue
                    param = params_dict[name]
                    weight_loader = getattr(param, "weight_loader",
                                            default_weight_loader)
                    weight_loader(param, loaded_weight)
            loaded_params.add(name)

        if engram_dequant_cache:
            missing = {
                base_name: sorted({"weight", "scale"} - set(parts))
                for base_name, parts in engram_dequant_cache.items()
            }
            raise ValueError(
                f"Incomplete Engram FP8 checkpoint tensors: {missing}"
            )

        # add checkpoint load check
        weights_not_loaded = set(params_dict.keys()) - loaded_params
        key_weights = {"smooth_scale", "w2_alpha"}
        if weights_not_loaded:
            if all(any(key in name for key in key_weights) for name in weights_not_loaded):
                logger.warning(
                    "Smooth scales were not initialized from checkpoint.")
            else:
                raise ValueError(
                    "Following weights were not initialized from "
                    f"checkpoint: {weights_not_loaded}")
        return loaded_params

    def _initialize_attention_projections(self):
        kernels = self.infer_config.model_config.custom_params.get("kernel_config", {})
        prologue = kernels.get("attn_prologue", "ascendc")
        epilogue = kernels.get("attn_epilogue", "ascendc")
        use_prologue = prologue == "ascendc"
        self.model.use_attn_prologue = use_prologue
        self.model.projection_rope_keys = ()
        use_epilogue = epilogue == "ascendc"
        if not (use_prologue or use_epilogue or use_attn_post(self.infer_config)):
            return
        if use_prologue:
            from .modules.attn_prologue import AttnPrologueBackend

            if self.is_dspark:
                namespace = getattr(self, "graph_cache_namespace", "dsv41")
                self.graph_cache_namespace = f"{namespace}_prologue_shared_rope_v1"
            prologue_batches = {self.batch_size_per_rank}
            if self.is_dspark and self.cp_size > 1 and self.disagg_mode != "DECODE":
                prologue_batches.add(self.infer_config.scheduler_config.cp_mini_batch)
            query_len = (self.config.dspark_block_size if self.is_dspark
                         else 1 + self.infer_config.speculative_config.num_speculative_tokens)
            prologue_tokens = tuple(batch * query_len for batch in sorted(prologue_batches))
        from .modules.attn_epilogue import AttnEpilogueBackend, AttnPostBackend
        role = "draft" if self.is_dspark else "target"
        projection_keys = set()

        for layer in self.model.layers:
            attention = layer.attn
            if not attention.is_mla_rank and not attention.li_on_mla_card:
                continue
            # These layers run a standalone prologue outside fused Mega MLA.
            indexer_layer = (
                not attention.low_latency_tp
                or not attention.compress_ratio
                or (
                    attention.use_separate_mla
                    and (not attention.li_on_mla_card or not attention.is_mla_rank)
                )
            )
            if use_prologue and indexer_layer:
                backend = AttnPrologueBackend(attention, role)
                for tokens in prologue_tokens:
                    backend.prepare(tokens)
                    if attention.li_on_mla_card and not attention.is_mla_rank:
                        backend.staging_buffers(tokens, attention.wq_a.weight.device)
                attention.attn_prologue_backend = backend
                projection_keys.add(attention.attn_prologue_backend.rope_key)
            if not attention.is_mla_rank:
                continue
            if attention.use_attn_post:
                attention.attn_epilogue_backend = AttnPostBackend(attention)
            elif use_epilogue and (attention.low_latency_tp or attention.oproj_tp_size == 1):
                attention.attn_epilogue_backend = AttnEpilogueBackend(attention)
            if attention.attn_epilogue_backend is not None:
                projection_keys.add(attention.attn_epilogue_backend.rope_key)
        self.model.projection_rope_keys = tuple(sorted(projection_keys))
        register_decode_backend(self, f"prologue_{prologue}_epilogue_{epilogue}")

    def offload_weights(self):
        if not self.enable_engram_offload:
            return
        for module in self.modules():
            if hasattr(module, 'engram_offload') and module.engram_offload:
                if hasattr(module, 'offload_weights') and not module._engram_offloaded:
                    module.offload_weights()


class DeepseekV41VisionForCausalLM(DeepseekV41ForCausalLM):
    def init_parallel_comm_group(self):
        super().init_parallel_comm_group()
        self.view_parallel_size = self.attn_tp_size * self.cp_size
        if self.infer_config.disagg_config.disaggregation_mode != "DECODE":
            self.comm_manager.register_group(
                name="view_parallel_group",
                group_num=self.world_size // self.view_parallel_size,
                group_size=self.view_parallel_size,
                platform_version=self.platform_version,
            )

    def __init__(self, config, infer_config, comm_manager=None, prefix=""):
        super().__init__(config, infer_config, comm_manager, prefix=prefix)
        is_decode = infer_config.disagg_config.disaggregation_mode == "DECODE"
        self.vision_model = None if is_decode else DeepseekV41VisionModel(
            config,
            view_parallel_group=comm_manager.get_group("view_parallel_group"),
            view_parallel_rank=comm_manager.get_rank("view_parallel_group"),
            view_parallel_size=self.view_parallel_size,
        )

    def encode_multimodal(self, mm_inputs_list):
        if self.vision_model is None:
            raise RuntimeError(
                "encode_multimodal requires a vision model, but this rank was "
                "built without one."
            )
        return self.vision_model(mm_inputs_list)

    def build_multimodal_warmup_inputs(self, seq_len) -> Optional[Tuple[torch.Tensor, Dict]]:
        if self.vision_model is None:
            return None
        from models.deepseek_v4_1.utils.image_processor import image_token_types
        n_vit_h = n_vit_w = 28
        n_llm_h = n_llm_w = 10
        patches = torch.zeros(
            n_vit_h * n_vit_w,
            3,
            self.config.vision_patch_size,
            self.config.vision_patch_size,
            dtype=torch.bfloat16,
        )
        image_token_id = self.config.image_token_id
        tokens = []
        images = []
        for _ in range(self.view_parallel_size):
            types = image_token_types(n_llm_h, n_llm_w)
            tokens.extend([image_token_id] * types.numel())
            images.append({
                "patches": patches,
                "n_vit_h": n_vit_h,
                "n_vit_w": n_vit_w,
                "types": types,
            })
        if len(tokens) > seq_len:
            return None
        input_ids = torch.tensor(
            tokens + [0] * (seq_len - len(tokens)), dtype=torch.long
        )
        return input_ids, {"images": images}


def adapt_safetensors_field(params_dict: Dict):
    fix_dict = {}
    for k, v in params_dict.items():
        if "model." in k:
            k = k.removeprefix("model.")
        if k.startswith("vision_model."):
            k = k.removeprefix("vision_model.")
        if "e_score_correction_bias" in k:
            k = k.replace("e_score_correction_bias", "bias")
        if "shared_experts.down_proj" in k:
            k = k.replace("shared_experts.down_proj", "shared_experts.w2")
        if "input_layernorm" in k:
            k = k.replace("input_layernorm", "attn_norm")
        if "post_attention_layernorm" in k:
            k = k.replace("post_attention_layernorm", "ffn_norm")
        if "embed_tokens" in k:
            k = k.replace("embed_tokens", "embed")
        if "lm_head" in k:
            k = k.replace("lm_head", "head")
        if ".engram." in k:
            k = k.replace(".multi_head_embedding.", ".embed.")
        fix_dict[k] = v
    return fix_dict
