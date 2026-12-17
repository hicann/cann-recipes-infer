# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0.
"""Fused standalone attention prologue custom op and backend adapter for DeepSeek-V4.1."""

from copy import copy
from typing import Tuple
import weakref

import torch
import torch_npu

from .common_modules import get_kv_cache_dim

# Ascend ACL_FORMAT_ND tensor format code used by torch_npu.npu_format_cast.
ACL_FORMAT_ND = 2

# Positional slot indices in NetworkAttnPrologue._prepared.args.
_ARG_X, _ARG_DESCALE_X = 0, 1
_ARG_SIN, _ARG_COS, _ARG_SLOTS = 10, 11, 12
_ARG_KV_CACHE, _ARG_Q_OUT, _ARG_QR_OUT = 13, 14, 21

_BACKENDS = weakref.WeakValueDictionary()


def _bind_input(destination, source, tokens):
    if source.shape == destination.shape and source.stride() == destination.stride():
        return source
    destination[:tokens].copy_(source[:tokens])
    return destination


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
        from ops.attn_prologue import NetworkAttnPrologue

        if (attention.mm_quant_mode != "w8a8mxfloat8"
                or (attention.dim, attention.q_lora_rank, attention.head_dim) != (5120, 1280, 512)
                or attention.q_num_heads != 64):
            raise ValueError("Fused attn_prologue requires H64, MXFP8 and H/R/D=5120/1280/512")
        self.win_cache_dim = get_kv_cache_dim(attention.head_dim)
        self.heads = attention.q_num_heads
        self.rank = attention.q_lora_rank
        self.rope_key = "win" if attention.attention_type == "win" else "comp"
        self.key = f"{role}_layer{attention.layer_idx}"
        projections = (attention.wq_a, attention.wkv, attention.wq_b)
        weights = [
            torch_npu.npu_format_cast(layer.weight.detach(), ACL_FORMAT_ND).contiguous()
            for layer in projections
        ]
        self.template = NetworkAttnPrologue(
            *weights,
            *(layer.weight_scale.detach().view(torch.uint8) for layer in projections),
            attention.q_norm.weight.detach(), attention.kv_norm.weight.detach(),
            attention_type=attention.attention_type, norm_eps=attention.eps,
        )
        self._staging = {}
        self.instances = {}
        self.rope_rows = {}
        _BACKENDS[self.key, weights[0].device] = self

    def execute(self, x, cos, sin, slots, cache):
        if (cache.element_size() != 1 or cache.shape[-1] != self.win_cache_dim
                or not cache.is_contiguous()):
            raise ValueError(
                "attn_prologue requires contiguous FP8 window KV with BF16 scales, "
                f"{self.win_cache_dim} bytes per row")
        payload, scales = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
        scales = scales.view(torch.float8_e8m0fnu)
        tokens = x.shape[0]
        cos = cos.reshape(-1, cos.shape[-1]).contiguous()
        sin = sin.reshape(-1, sin.shape[-1]).contiguous()
        slots = slots.reshape(-1).to(torch.int64)
        key = (tokens, cache.shape)
        prepared = self.instances.get(key)
        if prepared is None:
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError("attn_prologue must be warmed up for this shape/cache before capture")
            instance = copy(self.template)
            instance._rebind(tokens, cache.view(torch.uint8), instance.norm_eps,
                             cos[:tokens], sin[:tokens], slots, payload, scales)
            prepared = instance._prepared
            self.rope_rows[key] = prepared._step["sin"].shape[0]
        state = prepared._step
        args = list(prepared.args)
        args[_ARG_X] = _bind_input(state["x"], payload.view(torch.int8), tokens)
        args[_ARG_DESCALE_X] = _bind_input(state["descale_x"], scales.view(torch.int8), tokens)
        args[_ARG_SIN] = _bind_input(state["sin"], sin, tokens)
        args[_ARG_COS] = _bind_input(state["cos"], cos, tokens)
        args[_ARG_SLOTS] = slots.reshape(tokens, 1).contiguous()
        args[_ARG_KV_CACHE] = cache.view(torch.uint8).view(-1, self.win_cache_dim)
        q = torch.empty_like(prepared.args[_ARG_Q_OUT])
        qr = torch.empty_like(prepared.args[_ARG_QR_OUT])
        args[_ARG_Q_OUT], args[_ARG_QR_OUT] = q, qr
        if prepared._compiled is None:
            prepared._compiled = prepared.launcher.compile_cached(tuple(args))
        prepared._compiled(*args)
        self.instances[key] = prepared
        return qr[:tokens], q.reshape(-1, self.heads, 512)[:tokens]

    def run(self, x, cos, sin, slots, cache, rope_cache=None):
        tokens = x.shape[0]
        rows = self.rope_rows.get((tokens, cache.shape), tokens)
        if rope_cache is not None and rows > tokens:
            # All layers using this table share the zero-padded physical input for this step.
            key = (self.rope_key, rows)
            if key not in rope_cache:
                pad = (0, 0, 0, rows - tokens)
                rope_cache[key] = tuple(torch.nn.functional.pad(t.reshape(tokens, -1), pad) for t in (cos, sin))
            cos, sin = rope_cache[key]
        return standalone_attn_prologue(
            x, cos, sin, slots, cache, self.key, self.heads, self.rank)

    def staging_buffers(self, tokens, device):
        if tokens not in self._staging:
            self._staging[tokens] = (
                torch.empty((1, tokens, 1, self.win_cache_dim), dtype=torch.uint8, device=device),
                torch.arange(tokens, dtype=torch.int64, device=device),
            )
        return self._staging[tokens]

    def run_staged(self, x, cos, sin, rope_cache=None):
        staging, slots = self.staging_buffers(x.shape[0], x.device)
        qr, q = self.run(x, cos, sin, slots, staging, rope_cache)
        return staging.view(x.shape[0], self.win_cache_dim), qr, q

    def warmup_staged(self, tokens, device):
        staging, _ = self.staging_buffers(tokens, device)
        self.warmup(tokens, staging)

    def warmup(self, tokens, cache):
        if (tokens, cache.shape) in self.instances:
            return
        x = torch.zeros((tokens, 5120), dtype=torch.bfloat16, device=cache.device)
        cos = torch.ones((tokens, 1, 1, 64), dtype=torch.float32, device=cache.device)
        sin = torch.zeros_like(cos)
        slots = torch.full((tokens,), -1, dtype=torch.int64, device=cache.device)
        self.run(x, cos, sin, slots, cache)
        torch.npu.synchronize()
