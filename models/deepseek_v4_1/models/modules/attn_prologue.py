# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0.
"""Fused standalone attention prologue custom op and backend adapter for DeepSeek-V4.1."""

from importlib import import_module
import math
import numbers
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


def _bind_prologue_launch(prepared, tokens):
    """Bind one shape outside capture and return the launch and physical RoPE row count."""
    dsl = import_module("ops.attn_prologue.attn_prologue")
    required = ("_validate_cache_inputs", "_runtime_contracts", "compile_cached")
    missing = [name for name in required if not callable(getattr(dsl, name, None))]
    if not callable(getattr(getattr(dsl, "cbd", None), "get_platform_info", None)):
        missing.append("cbd.get_platform_info")
    if not getattr(dsl, "_KERNEL_ARGS", None):
        missing.append("_KERNEL_ARGS")
    missing.extend(name for name in ("_binding", "_operands", "_layout") if not hasattr(prepared, name))
    layout = getattr(prepared, "_layout", {})
    fields = ("x", "dsx", "sin", "cos", "qr", "dqr3d", "dqr2d", "q", "qr_bf16")
    missing.extend(f"_layout.{name}" for name in fields if name not in layout)
    operands = getattr(prepared, "_operands", {})
    supplied = set(fields) | {"index", "cache", "norm_eps"}
    missing.extend(f"_operands.{name}" for name in getattr(dsl, "_KERNEL_ARGS", ())
                   if name not in supplied and name not in operands)
    if missing:
        raise RuntimeError(f"Incompatible DS41 Native Prologue (reference: cannbot-dsl 4d223038), "
                           f"missing: {', '.join(missing)}")
    binding = prepared._binding
    buffers = dict(operands)
    device = buffers["wqa"].device
    for name in ("x", "dsx"):
        shape, dtype = layout[name]
        if shape[0] != tokens:
            buffers[name] = torch.zeros(shape, device=device, dtype=dtype)
    # Only Q and BF16 QR escape this op. Keep the quantized intermediates
    # private to this layer and leave their inactive rows zero-initialized.
    for name in ("qr", "dqr3d"):
        shape, dtype = layout[name]
        buffers[name] = torch.zeros(shape, device=device, dtype=dtype)
    buffers["dqr2d"] = buffers["dqr3d"].view(*layout["dqr2d"][0])

    def bind_input(name, source):
        shape, dtype = layout[name]
        if (source.shape not in (shape, (tokens, *shape[1:]))
                or source.dtype != dtype or source.device != device):
            raise ValueError(f"Unexpected Prologue {name} for T={tokens}: {source.shape}, {source.dtype}")
        if name not in buffers:
            # Shared RoPE is already padded. Only uncached inputs need padding here.
            if source.shape != shape:
                return torch.nn.functional.pad(source, (0, 0, 0, shape[0] - tokens))
            return source.contiguous()
        buffer = buffers[name]
        if source.shape == buffer.shape and source.stride() == buffer.stride():
            return source
        buffer[:tokens].copy_(source[:tokens])
        return buffer

    def launch(payload, scales, sin, cos, slots, cache, eps):
        dsl._validate_cache_inputs(slots, cache, tokens, binding.plan.head_size)
        if cache.device != device or slots.device != device:
            raise ValueError("Prologue cache and slots must be on the weight device")
        # Returned tensors must not alias scratch or the outputs of a later invocation.
        q = torch.empty(layout["q"][0], dtype=torch.bfloat16, device=device)
        qr = torch.empty(layout["qr_bf16"][0], dtype=torch.bfloat16, device=device)
        inputs = dict(
            buffers, x=bind_input("x", payload.view(torch.int8)),
            dsx=bind_input("dsx", scales.view(torch.int8)),
            sin=bind_input("sin", sin), cos=bind_input("cos", cos),
            index=slots.reshape(tokens, 1).contiguous(), cache=cache.view(-1, cache.shape[-1]),
            q=q, qr_bf16=qr, norm_eps=eps,
        )
        args = tuple(inputs[name] for name in dsl._KERNEL_ARGS)
        contracts = dsl._runtime_contracts(args, binding.plan.dynamic_tokens)
        program = dsl.compile_cached(binding, contracts)
        stream = torch.npu.current_stream(device)
        blocks = dsl.cbd.get_platform_info(stream=stream).cube_core_num
        if blocks <= 0:
            raise RuntimeError("No Cube cores available for Prologue")
        program(*args, blocks)
        return qr[:tokens], q[:tokens].view(tokens, binding.plan.head_count, -1)

    return launch, layout["sin"][0][0]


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
        if isinstance(attention.eps, bool) or not isinstance(attention.eps, numbers.Real):
            raise TypeError("Prologue norm_eps must be a real scalar")
        if not 0 < attention.eps < math.inf:
            raise ValueError("Prologue norm_eps must be finite and positive")
        self.norm_eps = float(attention.eps)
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
        self.rope_rows = {}
        _BACKENDS[self.key, weights[0].device] = self

    def prepare(self, tokens):
        """Bind weights and allocate layer-local scratch outside graph capture."""
        if tokens not in self.instances:
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError("attn_prologue resources must be prepared before graph capture")
            prepared = self._prepare(*self.operands, token_count=tokens, rope_width=self.rope_width)
            launch, rows = _bind_prologue_launch(prepared, tokens)
            self.instances[tokens] = launch
            self.rope_rows[tokens] = rows
        return self.instances[tokens]

    def execute(self, x, cos, sin, slots, cache):
        if (cache.element_size() != 1 or cache.shape[-1] != self.win_cache_dim
                or not cache.is_contiguous()):
            raise ValueError(
                "attn_prologue requires contiguous FP8 window KV with BF16 scales, "
                f"{self.win_cache_dim} bytes per row")
        launch = self.prepare(x.shape[0])
        payload, scales = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
        return launch(payload, scales, sin, cos, slots, cache.view(torch.uint8), self.norm_eps)

    def run(self, x, cos, sin, slots, cache, rope_cache=None):
        tokens = x.shape[0]
        rows = self.rope_rows.get(tokens, tokens)
        if rope_cache is not None and rows > tokens:
            # Only layers using the same table in this decode step may share padding.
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
        # Never change dictionary membership while Dynamo traces the peer send.
        if torch.compiler.is_compiling():
            staging, slots = self._staging[x.shape[0]]
        else:
            staging, slots = self.staging_buffers(x.shape[0], x.device)
        qr, q = self.run(x, cos, sin, slots, staging, rope_cache)
        return staging.view(x.shape[0], self.win_cache_dim), qr, q
