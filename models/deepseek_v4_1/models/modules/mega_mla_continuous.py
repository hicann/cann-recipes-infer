# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0.
"""Decode attention with local output projection."""

from typing import List, Optional, Tuple

import torch


# Mega MLA Continuous fixes the normalization epsilon internally.
MEGA_MLA_CONTINUOUS_RMS_NORM_EPS = 1e-20
# The dynamic Mega MLA Continuous schedule uses this window page size.
MEGA_MLA_CONTINUOUS_WINDOW_PAGE_SIZE = 128

# The Mega MLA Continuous kernel processes query rows in pairs.
QUERY_ROW_ALIGNMENT = 2

# Retain the small-query profile used by the tested Recipes integration.
DYNAMIC_PROFILE_MAX_QUERY_ROWS = 16
DYNAMIC_PROFILE_MIN_CUBE_CORES = 8

# Gather FA uses one shared KV head and an int32 tiling buffer.
GATHER_FA_KV_HEADS = 1
GATHER_FA_METADATA_WORDS = 2048
GATHER_FA_FP8_WINDOW_FP4_COMPRESSED = 4

# MXFP8 packs consecutive E8M0 weight scales in pairs.
MXFP8_SCALES_PER_PAIR = 2


@torch.library.custom_op("dsv41::prepare_mega_mla_continuous", mutates_args=())
def _prepare_sequence(
    win_idx: torch.Tensor, cu_q: torch.Tensor, used_q: torch.Tensor, win_lengths: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build window ranges and map packed Query rows to requests."""
    row = torch.arange(win_idx.shape[0], dtype=cu_q.dtype, device=win_idx.device)
    # Repeated ends represent empty requests. Rows past the last end are padding.
    request = (row[:, None] >= cu_q[None, 1:]).sum(dim=1).clamp_max(used_q.numel() - 1)
    active = (row < cu_q[request + 1]) & (row - cu_q[request] < used_q[request])
    start = win_idx[:, 0].clamp_min(0)
    # Cached graphs from older runs call the three-input form.
    if win_lengths is None:
        win_lengths = (win_idx >= 0).sum(dim=1, dtype=torch.int32)
    end = start + win_lengths.reshape(-1)
    return request, active, torch.stack((start, end), dim=1)


@_prepare_sequence.register_fake
def _prepare_sequence_fake(win_idx, cu_q, used_q, win_lengths=None):
    tokens = win_idx.shape[0]
    # Each window range contains a start and an exclusive end.
    return (win_idx.new_empty((tokens,), dtype=torch.int64),
            win_idx.new_empty((tokens,), dtype=torch.bool), win_idx.new_empty((tokens, 2)))


@torch.library.custom_op("dsv41::mega_mla_continuous_source_metadata", mutates_args=())
def _source_metadata(
    win_lengths: torch.Tensor, cmp_lengths: torch.Tensor, cu_q: torch.Tensor,
    num_heads_q: int, head_dim: int,
) -> torch.Tensor:
    from cann_ops_transformer_experimental.ops.attention.mixed_quant_sparse_flash_mla_v2 import (
        mixed_quant_sparse_flash_mla_metadata_v2,
    )

    return mixed_quant_sparse_flash_mla_metadata_v2(
        win_lengths, cmp_lengths, cu_seqlens_q=cu_q,
        num_heads_q=num_heads_q, num_heads_kv=GATHER_FA_KV_HEADS, head_dim=head_dim,
        quant_mode=GATHER_FA_FP8_WINDOW_FP4_COMPRESSED,
        layout_q="TND", layout_kv="PA_BBND", has_ori_kv=True, has_cmp_kv=True,
    )


@_source_metadata.register_fake
def _source_metadata_fake(win_lengths, cmp_lengths, cu_q, num_heads_q, head_dim):
    return win_lengths.new_empty((GATHER_FA_METADATA_WORDS,), dtype=torch.int32)


@torch.library.custom_op("dsv41::mega_mla_continuous_source", mutates_args=())
def _source_attention(
    q: torch.Tensor, window: torch.Tensor, compressed: torch.Tensor,
    win_idx: torch.Tensor, cmp_idx: torch.Tensor,
    win_table: torch.Tensor, cmp_table: torch.Tensor,
    cu_q: torch.Tensor, used_q: torch.Tensor, used_win: torch.Tensor,
    win_lengths: torch.Tensor, cmp_lengths: torch.Tensor,
    sink: torch.Tensor, tiling: torch.Tensor, scale: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from cann_ops_transformer_experimental.ops.attention.mixed_quant_sparse_flash_mla_v2 import (
        mixed_quant_sparse_flash_mla_v2,
    )

    out, _, gathered, lengths = mixed_quant_sparse_flash_mla_v2(
        q, quant_mode=GATHER_FA_FP8_WINDOW_FP4_COMPRESSED,
        ori_kv=window.view(torch.uint8), cmp_kv=compressed.view(torch.uint8),
        ori_sparse_indices=win_idx, cmp_sparse_indices=cmp_idx,
        ori_block_table=win_table, cmp_block_table=cmp_table,
        cu_seqlens_q=cu_q, seqused_q=used_q, seqused_ori_kv=used_win,
        # cmp_lengths already bounds each query by its causal compressed KV prefix.
        ori_topk_length=win_lengths, cmp_topk_length=cmp_lengths, sinks=sink,
        metadata=tiling, softmax_scale=scale, layout_q="TND", layout_kv="PA_BBND",
        return_gathered_cmp_kv=True,
    )
    # The gathered rows use the same packed record layout as the compressed cache.
    return out, gathered.view(q.shape[0], cmp_idx.shape[-1], *compressed.shape[-2:]), lengths


@_source_attention.register_fake
def _source_attention_fake(q, window, compressed, win_idx, cmp_idx, win_table, cmp_table,
                           cu_q, used_q, used_win, win_lengths, cmp_lengths,
                           sink, tiling, scale):
    return (torch.empty_like(q),
            cmp_idx.new_empty((q.shape[0], cmp_idx.shape[-1], *compressed.shape[-2:]), dtype=torch.uint8),
            cmp_idx.new_empty((q.shape[0],), dtype=torch.int32))


@torch.library.custom_op("dsv41::mega_mla_continuous", mutates_args=("win_cache",))
def _mega_mla_continuous(
    x: torch.Tensor, gfq: torch.Tensor, gfk: torch.Tensor,
    weights: List[torch.Tensor], scales: List[torch.Tensor],
    win_cache: torch.Tensor, cmp: torch.Tensor, lengths: torch.Tensor,
    ranges: torch.Tensor, sink: torch.Tensor,
    cos: torch.Tensor, sin: torch.Tensor, slots: torch.Tensor,
    win_table: torch.Tensor, cu_q: torch.Tensor, used_q: torch.Tensor, used_win: torch.Tensor,
    woa: torch.Tensor, sa: torch.Tensor, wob: torch.Tensor, sb: torch.Tensor,
    grid: int, dynamic_t: bool = True,
) -> torch.Tensor:
    from ops.mega_mla_continuous import mega_mla_continuous

    query_rows = x.shape[0]
    dynamic_t = (dynamic_t and query_rows <= DYNAMIC_PROFILE_MAX_QUERY_ROWS
                 and grid >= DYNAMIC_PROFILE_MIN_CUBE_CORES)
    query_down_weight, kv_weight, query_up_weight = weights
    query_down_scale, kv_scale, query_up_scale = scales
    return mega_mla_continuous(
        hidden_states=x, hidden_states_scale=None,
        query_norm_weight=gfq, kv_norm_weight=gfk,
        query_down_proj_weight=query_down_weight, kv_proj_weight=kv_weight,
        query_up_proj_weight=query_up_weight,
        query_down_proj_scale=query_down_scale.view(torch.float8_e8m0fnu),
        kv_proj_scale=kv_scale.view(torch.float8_e8m0fnu),
        query_up_proj_scale=query_up_scale.view(torch.float8_e8m0fnu),
        win_kv=win_cache.view(torch.uint8), window_cache_slots=slots,
        win_kv_ranges=ranges, cmp_kv=cmp, seqused_gather_cmp_kv=lengths,
        attn_sink=sink, rope_cos=cos, rope_sin=sin,
        woa=woa, descale_woa=sa.view(torch.float8_e8m0fnu),
        wob=wob, descale_wob=sb.view(torch.float8_e8m0fnu),
        block_table=win_table, cu_seqlens_qo=cu_q, seqused_q=used_q, cache_seqlens=used_win, grid=grid,
        dynamic_t=dynamic_t,
    )


@_mega_mla_continuous.register_fake
def _mega_mla_continuous_fake(
    x, gfq, gfk, weights, scales, win_cache, cmp, lengths, ranges,
    sink, cos, sin, slots, win_table, cu_q, used_q, used_win, woa, sa, wob, sb, grid, dynamic_t=True,
):
    return x.new_empty(x.shape, dtype=torch.bfloat16)


def prepare_source_inputs(metadata, source_query_shapes, slots, stream=None, main_stream=None):
    """Build the per-step window ranges, lengths and Gather FA tiling once."""
    if main_stream is not None:
        inputs = (slots, metadata["cu_seq_lens_q"], metadata["seq_used_q"], metadata["win_sparse_indices"],
                  metadata["win_topk_length"])
        for tensor in inputs:
            tensor.record_stream(stream)
    cu_q = metadata["cu_seq_lens_q"].reshape(-1).int().contiguous()
    used_q = metadata["seq_used_q"].reshape(-1).int().contiguous()
    win_idx = metadata["win_sparse_indices"].reshape(metadata["position_ids"].numel(), -1).int()
    win_lengths = metadata["win_topk_length"]
    request, active, ranges = _prepare_sequence(win_idx, cu_q, used_q, win_lengths)
    inactive = ~active
    win_slots = slots.reshape(-1).int().contiguous()
    source = {}
    for ratio, (num_heads_q, head_dim) in source_query_shapes.items():
        topk = metadata["cmp_topk_length_by_ratio"][ratio]
        used = metadata["compressed_seq_lens"][ratio]
        if main_stream is not None:
            topk.record_stream(stream)
            used.record_stream(stream)
        used = used.reshape(-1).index_select(0, request)
        # Padding rows have no valid compressed KV.
        lengths = torch.minimum(topk, used.masked_fill(inactive, 0).view_as(topk))
        source[ratio] = (lengths, _source_metadata(win_lengths, lengths, cu_q, num_heads_q, head_dim))
    if main_stream is not None:
        for tensor in (cu_q, used_q, ranges, win_slots):
            tensor.record_stream(main_stream)
        for lengths, tiling in source.values():
            lengths.record_stream(main_stream)
            tiling.record_stream(main_stream)
    metadata["mega_mla_continuous_inputs"] = {
        "sequence": (cu_q, used_q, ranges),
        "win_slots": win_slots,
        "source": source,
    }


def _projection_weight(linear, shape):
    from module.quantization.mxfp8 import BLOCK_K

    weight, scale = linear.weight.detach(), linear.weight_scale.detach()
    k, n = shape[-2:]
    values_per_pair = BLOCK_K * MXFP8_SCALES_PER_PAIR
    scale_shape = (*shape[:-2], k // values_per_pair, n, MXFP8_SCALES_PER_PAIR)
    if weight.shape != shape or weight.dtype != torch.float8_e4m3fn:
        raise ValueError(f"Expected E4M3 projection weight {shape}, got {weight.shape} {weight.dtype}")
    if scale.shape != scale_shape or scale.dtype not in (torch.uint8, torch.float8_e8m0fnu):
        raise ValueError(f"Expected E8M0 projection scale {scale_shape}, got {scale.shape} {scale.dtype}")
    return weight, scale.view(torch.uint8)


def _output_projection(linear, shape):
    import torch_npu

    weight, scale = _projection_weight(linear, shape)
    nz = torch_npu.Format.FRACTAL_NZ
    if torch_npu.get_npu_format(weight) != nz:
        weight = torch_npu.npu_format_cast(weight.contiguous(), nz)
    return weight, scale.contiguous()


class MegaMlaContinuousBackend:
    """Shared TP/DP weight binding, source FA and complete Reuse attention."""

    def __init__(self, attention, is_producer):
        self.is_producer = is_producer
        if self.is_producer:
            self.query_shape = (attention.q_num_heads, attention.head_dim)
            self.ratio = attention.compress_ratio
            self.topk = attention.config.index_topk
            self.scale = attention.softmax_scale
            # Register the FA and metadata operators before graph capture.
            import cann_ops_transformer_experimental.ops.attention.mixed_quant_sparse_flash_mla_v2

            sink = attention.full_attn_sink if attention.full_attn_sink is not None else attention.attn_sink
            self.sink = sink.detach().float().reshape(1, -1).contiguous()
            return

        import torch_npu

        config = attention.config
        heads = attention.num_heads_per_rank
        if (attention.mm_quant_mode != "w8a8mxfloat8"
                or config.rms_norm_eps != MEGA_MLA_CONTINUOUS_RMS_NORM_EPS):
            raise ValueError("Mega MLA Continuous requires MXFP8 weights, "
                             f"rms_norm_eps={MEGA_MLA_CONTINUOUS_RMS_NORM_EPS}")

        self.dynamic_t = not attention.infer_config.model_config.enable_static_kernel
        from cannbotdsl import get_platform_info
        self.grid = int(get_platform_info().cube_core_num)
        self.rope_key = "win" if attention.attention_type == "win" else "comp"
        self.rope_head_dim = attention.rope_head_dim
        self.gfq = attention.q_norm.weight.detach().float().unsqueeze(0).contiguous()
        self.gfk = attention.kv_norm.weight.detach().float().unsqueeze(0).contiguous()
        sink = attention.full_attn_sink if attention.full_attn_sink is not None else attention.attn_sink
        if sink.numel() != heads:
            sink = sink.reshape(-1)[attention.attn_tp_rank * heads:(attention.attn_tp_rank + 1) * heads]
        self.sink = sink.detach().float().reshape(1, -1).contiguous()

        import ops.mega_mla_continuous  # Resolve the complete kernel before capture.

        self.weights = []
        self.scales = []
        hidden_size = attention.dim
        head_dim = attention.head_dim
        q_lora_rank = attention.q_lora_rank
        for layer, k, n in ((attention.wq_a, hidden_size, q_lora_rank),
                            (attention.wkv, hidden_size, head_dim),
                            (attention.wq_b, q_lora_rank, attention.q_num_heads * head_dim)):
            weight, scale = _projection_weight(layer, (k, n))
            weight = torch_npu.npu_format_cast(weight, torch_npu.Format.ND)
            if layer is attention.wq_b and attention.q_num_heads != heads:
                rank_width = heads * head_dim
                start = attention.attn_tp_rank * rank_width
                weight = weight[:, start:start + rank_width]
                scale = scale[:, start:start + rank_width]
            weight = weight.transpose(0, 1).contiguous()
            self.weights.append(torch_npu.npu_format_cast(weight, torch_npu.Format.FRACTAL_NZ))
            self.scales.append(scale.transpose(0, 1).contiguous())

        groups = attention.num_groups_per_rank
        output_rank = attention.o_lora_rank
        group_width = heads * head_dim // groups
        woa, sa = _output_projection(attention.wo_a, (groups, group_width, output_rank))
        wob, sb = _output_projection(attention.wo_b, (groups * output_rank, hidden_size))
        self.output_weights = (woa, sa, wob, sb)

    def produce(self, q, metadata, window, compressed, indices):
        from .common_modules import get_cmp_block_table

        step = metadata["mega_mla_continuous_inputs"]
        ready = step.pop("ready_event", None)
        if ready is not None:
            ready.wait()
        tokens = q.shape[0]
        indices = indices.reshape(tokens, GATHER_FA_KV_HEADS, -1).int().contiguous()
        missing_indices = self.topk - indices.shape[-1]
        if missing_indices > 0:
            # The FA sparse-index input uses negative indices for absent entries.
            indices = torch.nn.functional.pad(indices, (0, missing_indices), value=-1)
        ratio = str(self.ratio)
        win_lengths = metadata["win_topk_length"].reshape(tokens, GATHER_FA_KV_HEADS).int().contiguous()
        cmp_lengths, tiling = step["source"][ratio]
        cu_q, used_q, _ = step["sequence"]
        win_indices = metadata["win_sparse_indices"].reshape(tokens, GATHER_FA_KV_HEADS, -1)
        out, gathered, lengths = _source_attention(
            q.contiguous(), window, compressed,
            win_indices.int().contiguous(), indices,
            metadata["block_table"]["win_kv"].int().contiguous(),
            get_cmp_block_table(metadata, self.ratio).int().contiguous(),
            cu_q, used_q,
            metadata["actual_seq_k"].reshape(-1).int().contiguous(),
            win_lengths, cmp_lengths, self.sink.reshape(-1), tiling, self.scale)
        step["compressed"] = (gathered, lengths)
        return out

    def run(self, x, metadata, window):
        step = metadata["mega_mla_continuous_inputs"]
        cu_q, used_q, ranges = step["sequence"]
        if "win_table" not in step:
            step["win_table"] = metadata["block_table"]["win_kv"].int().contiguous()
            step["used_win"] = metadata["actual_seq_k"].reshape(-1).int().contiguous()

        gathered, lengths = step["compressed"]
        if self.rope_key not in step:
            # The model repeats cosine and sine for each rotary pair. The kernel takes one value per pair.
            step[self.rope_key] = tuple(
                value.reshape(-1, self.rope_head_dim)[:, ::2].float().contiguous()
                for value in metadata["cos_sin"][self.rope_key])
        cos, sin = step[self.rope_key]
        return torch.ops.dsv41.mega_mla_continuous(
            x.contiguous(), self.gfq, self.gfk, self.weights, self.scales,
            window, gathered, lengths, ranges, self.sink, cos, sin,
            step["win_slots"], step["win_table"], cu_q, used_q, step["used_win"],
            *self.output_weights, self.grid, self.dynamic_t)

    def warmup(self, x, metadata, window, compressed):
        if self.is_producer:
            q = x.new_zeros((x.shape[0], *self.query_shape))
            indices = torch.zeros((x.shape[0], self.topk), dtype=torch.int32, device=x.device)
            self.produce(q, metadata, window, compressed, indices)
            torch.npu.synchronize()
            return
        self.run(x, metadata, window)
        torch.npu.synchronize()


def warmup_mega_mla_continuous(owner, metadata, query_rows):
    """Compile Gather FA and Mega MLA Continuous variants before graph capture can invoke them."""
    if not owner.mega_mla_continuous_layers:
        return
    if torch.npu.is_current_stream_capturing():
        raise RuntimeError("Mega MLA Continuous warmup must run before graph capture")
    metadata = dict(metadata)
    x = torch.zeros((query_rows, owner.config.hidden_size), dtype=torch.bfloat16,
                    device=metadata["position_ids"].device)
    metadata["cos_sin"] = owner.model.generate_cos_sin(metadata, x)
    # Negative slots let every reuse layer warm up against its live KV layout without writing it.
    slots = x.new_full((query_rows,), -1, dtype=torch.int32)
    prepare_source_inputs(metadata, owner.model.mega_mla_continuous_source_query_shapes, slots)
    for layer_idx in owner.mega_mla_continuous_layers:
        backend = owner.model.layers[layer_idx].attn.mega_mla_continuous_backend
        cache = owner.model.kv_cache_by_layer[layer_idx]
        backend.warmup(x, metadata, cache.win_kv, cache.cmp_cache)


def initialize_mega_mla_continuous(owner):
    if owner.cp_size != 1 or owner.block_size != MEGA_MLA_CONTINUOUS_WINDOW_PAGE_SIZE:
        raise ValueError(
            "Mega MLA Continuous requires cp_size=1 and "
            f"block_size={MEGA_MLA_CONTINUOUS_WINDOW_PAGE_SIZE}"
        )
    active_layers = []
    kv_source = topk_source = None
    exported_group = None
    source_query_shapes = {}
    for layer in owner.model.layers:
        attn = layer.attn
        if attn.is_kv_source:
            kv_source = attn.layer_idx
        if attn.is_index_source:
            topk_source = attn.layer_idx
        if attn.compress_ratio <= 0 or not attn.is_mla_rank:
            continue
        # A KV source or a new index source exports rows for the active KV/TopK pair.
        # Later layers reuse that export until either source changes.
        gather_group = (kv_source, topk_source)
        is_producer = attn.is_kv_source or attn.is_index_source_kv_share
        if is_producer:
            exported_group = gather_group
        elif gather_group != exported_group:
            raise ValueError(f"Mega MLA Continuous layer {attn.layer_idx} requires an earlier Gather FA source "
                             f"for KV/TopK group {gather_group}")
        attn.mega_mla_continuous_backend = MegaMlaContinuousBackend(attn, is_producer)
        if is_producer:
            source_query_shapes[str(attn.compress_ratio)] = attn.mega_mla_continuous_backend.query_shape
        active_layers.append(attn.layer_idx)
        attn.forward = attn.forward_with_mega_decode
    # Prologue peers also need the same per-step V2/fallback decision, even
    # though only MLA ranks own Gather FA and Reuse kernels.
    if not active_layers and not owner.low_latency_tp:
        return
    owner.mega_mla_continuous_layers = tuple(active_layers)
    owner.mega_mla_continuous_metadata_event = (
        torch.npu.Event() if active_layers and owner.enable_multi_streams else None
    )
    owner.model.mega_mla_continuous_source_query_shapes = dict(sorted(source_query_shapes.items()))
    owner.preprocess_model_inputs = owner.preprocess_mega_decode_inputs
    owner.graph_cache_namespace = "dsv41_mega_mla_continuous" + ("_li_mla_colocated" if owner.low_latency_tp else "")
