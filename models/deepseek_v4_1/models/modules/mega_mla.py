# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0.
"""Mega MLA custom operator registration and decode backend adapter for DeepSeek-V4.1."""

from copy import copy
from typing import List, Optional, Tuple

import torch
import torch_npu

from executor.utils.stream_utils import record_stream
from .fused_runtime import get_fused_rope

# Ascend ACL tensor format codes (ND / FRACTAL_NZ).
ACL_FORMAT_ND, ACL_FORMAT_FRACTAL_NZ = 2, 29


@torch.library.custom_op("dsv41::mega_mla", mutates_args=("win_cache",))
def mega_mla(
    x: torch.Tensor, query_norm_weight: torch.Tensor, kv_norm_weight: torch.Tensor,
    weights: List[torch.Tensor], scales: List[torch.Tensor],
    win_cache: torch.Tensor, cmp_cache: torch.Tensor,
    win_idx: torch.Tensor, cmp_idx: torch.Tensor, sink: torch.Tensor,
    cos: torch.Tensor, sin: torch.Tensor, slots: torch.Tensor,
    win_table: torch.Tensor, cmp_table: torch.Tensor,
    cu_q: torch.Tensor, used_q: torch.Tensor, used_cmp: torch.Tensor,
    strategy: str, query_info: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    from ops.mega_mla import AttentionSequenceMetadata, mega_mla

    packed_cmp = cmp_cache.view(torch.uint8)
    window = win_cache.view(torch.uint8)
    scales = [scale.view(torch.float8_e8m0fnu) for scale in scales]
    if query_info is None:
        sequence = dict(cu_seqlens_qo=cu_q, seqused_q=used_q,
                        return_sequence_metadata=True)
    else:
        sequence = dict(sequence_metadata=AttentionSequenceMetadata(
            query_info, x.shape[0], used_q.numel()))
    result = mega_mla(
        x, query_norm_weight, kv_norm_weight, *weights, *scales, window, packed_cmp,
        win_idx, cmp_idx, sink, cos, sin, slots,
        block_table=win_table, extra_block_table=cmp_table,
        extra_cache_seqlens=used_cmp, grid=32,
        cmp_decode_strategy=strategy, **sequence)
    if query_info is None:
        out, metadata = result
        return out, metadata.query_info
    return result, query_info.new_empty(0)


@mega_mla.register_fake
def _mega_mla_fake(x, query_norm_weight, kv_norm_weight, weights, scales, win_cache, cmp_cache,
                   win_idx, cmp_idx, sink, cos, sin, slots, win_table, cmp_table,
                   cu_q, used_q, used_cmp, strategy, query_info=None):
    shape = (x.shape[0], 8) if query_info is None else (0,)
    return x.new_empty((x.shape[0], sink.shape[1], 512)), x.new_empty(shape, dtype=torch.int32)


class MegaMlaBackend:

    def __init__(self, attention, *, strategy):
        from cannbotdsl import get_platform_info

        self.strategy = strategy
        self.heads = attention.num_heads_per_rank
        if self.heads not in (8, 16, 64):
            raise ValueError(f"Mega MLA supports 8, 16 or 64 local Q heads, got {self.heads}")
        if get_platform_info().cube_core_num != 32:
            raise ValueError("The low-latency MLA adapter requires 32 AIC")
        weights, scales = [], []
        for layer in (attention.wq_a, attention.wkv, attention.wq_b):
            weight = torch_npu.npu_format_cast(layer.weight.detach(), ACL_FORMAT_ND)
            scale = layer.weight_scale.detach()
            if scale.dtype not in (torch.uint8, torch.float8_e8m0fnu):
                raise ValueError(f"Mega MLA expects byte-sized E8M0 projection scales, got {scale.dtype}")
            if layer is attention.wq_b and attention.q_num_heads != self.heads:
                start = attention.attn_tp_rank * self.heads * 512
                weight = weight[:, start:start + self.heads * 512]
                scale = scale[:, start:start + self.heads * 512]
            weights.append(torch_npu.npu_format_cast(
                weight.transpose(0, 1).contiguous(), ACL_FORMAT_FRACTAL_NZ))
            scales.append(scale.transpose(0, 1).contiguous().view(torch.uint8))
        self.weights = weights
        self.scales = scales
        self.query_norm_weight = attention.q_norm.weight.detach().float().reshape(1, 1280).contiguous()
        self.kv_norm_weight = attention.kv_norm.weight.detach().float().reshape(1, 512).contiguous()
        sink = attention.full_attn_sink if attention.full_attn_sink is not None else attention.attn_sink
        sink = sink.detach().reshape(-1)
        if sink.numel() != self.heads:
            start = attention.attn_tp_rank * self.heads
            sink = sink[start:start + self.heads]
        self.sink = sink.float().reshape(1, self.heads).contiguous()

    def run(self, attention, x, metadata, cache):
        key = "win" if attention.attention_type == "win" else "comp"
        cos, sin = get_fused_rope(metadata, key, half=True)
        t = x.shape[0]
        win_idx = metadata["win_sparse_indices"][:t].reshape(t, -1)
        slots = metadata["mega_win_slots"].reshape(-1)[:t]
        tables = metadata["block_table"]
        ratio = attention.compress_ratio
        query_info = metadata.get("mega_query_info")
        output, info = torch.ops.dsv41.mega_mla(
            x, self.query_norm_weight, self.kv_norm_weight, self.weights, self.scales,
            cache.win_kv, cache.cmp_cache, win_idx, cache.shared_idx[:t], self.sink, cos[:t], sin[:t], slots,
            tables["win_kv"].int().contiguous(), tables[f"c{ratio}a_cmp_kv"].int().contiguous(),
            metadata["cu_seq_lens_q"].contiguous(), metadata["seq_used_q"].contiguous(),
            metadata["compressed_seq_lens"][str(ratio)].reshape(-1).contiguous(),
            self.strategy, query_info)
        if query_info is None:
            metadata["mega_query_info"] = info
        return output

    @staticmethod
    def prepare_metadata(metadata, enabled, stream, main_stream):
        slots = metadata["cache_slot_mapping"]["win_kv"]
        record_stream(enabled, slots, stream)
        metadata["mega_win_slots"] = slots.int().contiguous()
        record_stream(enabled, metadata["mega_win_slots"], main_stream)
        metadata["mega_query_info"] = None

    @staticmethod
    def warmup(attention, cache, x, metadata):
        if attention.mega_mla_backend is None:
            return
        private = copy(cache)
        private.win_kv = cache.win_kv.clone()
        private.shared_idx = torch.full((x.shape[0], attention.config.index_topk), -1,
                                        dtype=torch.int32, device=x.device)
        attention.mega_mla_backend.run(attention, x, metadata, private)
        torch.npu.synchronize()
