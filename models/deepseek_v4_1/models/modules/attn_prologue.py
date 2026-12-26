# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0.
"""Fused standalone attention prologue custom op and backend adapter for DeepSeek-V4.1."""

from typing import Tuple
import weakref

import torch
import torch_npu

from .common_modules import get_kv_cache_dim

_BACKENDS = weakref.WeakValueDictionary()


def _projection(layer):
    # Recipe weights/scales are [K,N]/[K/64,N,2]; prepare takes [N,K]/[N,K/64,2].
    weight = torch_npu.npu_format_cast(layer.weight.detach(), torch_npu.Format.ND)
    weight = torch_npu.npu_format_cast(weight.t().contiguous(), torch_npu.Format.FRACTAL_NZ)
    scale = layer.weight_scale.detach().view(torch.uint8).transpose(0, 1).contiguous()
    return weight, scale.view(torch.float8_e8m0fnu)


@torch.library.custom_op("dsv41::standalone_attn_prologue", mutates_args=("cache",))
def standalone_attn_prologue(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
    slots: torch.Tensor, cache: torch.Tensor, backend_key: str,
    heads: int, rank: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return _BACKENDS[backend_key, cache.device].execute(x, cos, sin, slots, cache)


@standalone_attn_prologue.register_fake
def _prologue_fake(x, cos, sin, slots, cache, backend_key, heads, rank):
    return (x.new_empty((x.shape[0], rank)),
            x.new_empty((x.shape[0], heads, 512)))


class AttnPrologueBackend:

    def __init__(self, attention, role):
        from ops.attn_prologue.attn_prologue import prepare_attn_prologue

        if (attention.mm_quant_mode != "w8a8mxfloat8"
                or (attention.dim, attention.q_lora_rank, attention.head_dim) != (5120, 1280, 512)
                or attention.q_num_heads not in (16, 64)):
            raise ValueError("Fused attn_prologue requires H16/H64, MXFP8 and H/R/D=5120/1280/512")
        self.win_cache_dim = get_kv_cache_dim(attention.head_dim)
        self.heads = attention.q_num_heads
        self.rank = attention.q_lora_rank
        self.rope_key = "win" if attention.attention_type == "win" else "comp"
        self._prepare = prepare_attn_prologue
        self.norm_eps = attention.eps
        self.rope_width = attention.rope_head_dim
        weights, scales = zip(*(_projection(layer) for layer in (attention.wq_a, attention.wq_b, attention.wkv)))
        self.operands = (
            *weights, *scales,
            attention.q_norm.weight.detach().float().contiguous(),
            attention.kv_norm.weight.detach().float().contiguous(),
        )
        # Include the head count so H16 and H64 persistent graph backends do not collide.
        self.key = f"{role}_layer{attention.layer_idx}_h{self.heads}"
        self._staging = {}
        self.instances = {}
        _BACKENDS[self.key, weights[0].device] = self

    def prepare(self, tokens):
        """Bind weights and allocate persistent scratch without executing Prologue."""
        if tokens not in self.instances:
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError("attn_prologue resources must be prepared before graph capture")
            self.instances[tokens] = self._prepare(
                *self.operands, token_count=tokens, rope_width=self.rope_width)
        return self.instances[tokens]

    def execute(self, x, cos, sin, slots, cache):
        if (cache.element_size() != 1 or cache.shape[-1] != self.win_cache_dim
                or not cache.is_contiguous()):
            raise ValueError(
                "attn_prologue requires contiguous FP8 window KV with BF16 scales, "
                f"{self.win_cache_dim} bytes per row")
        prepared = self.prepare(x.shape[0])
        payload, scales = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
        q, qr, _, _ = prepared.run(
            payload, scales.view(torch.float8_e8m0fnu), sin, cos, slots, cache.view(torch.uint8),
            norm_eps=self.norm_eps,
        )
        return qr, q

    def run(self, x, cos, sin, slots=None, cache=None):
        if cache is None:
            cache, slots = self.staging_buffers(x.shape[0], x.device)
        qr, q = standalone_attn_prologue(
            x, cos, sin, slots, cache, self.key, self.heads, self.rank)
        return cache, qr, q

    def staging_buffers(self, tokens, device):
        if tokens not in self._staging:
            self._staging[tokens] = (
                torch.empty((1, tokens, 1, self.win_cache_dim), dtype=torch.uint8, device=device),
                torch.arange(tokens, dtype=torch.int64, device=device),
            )
        return self._staging[tokens]
