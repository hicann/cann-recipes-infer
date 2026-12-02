# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0.
"""Fused attention epilogue backend adapter for DeepSeek-V4.1."""

import torch
import torch_npu

from .fused_runtime import get_fused_rope

# Ascend ACL tensor format codes used by torch_npu.get_npu_format / npu_format_cast.
ACL_FORMAT_ND = 2
ACL_FORMAT_FRACTAL_NZ = 29


class AttnEpilogueBackend:
    def __init__(self, attention):
        from ops.attn_epilogue import attn_epilogue

        groups = attention.num_groups_per_rank
        if (attention.mm_quant_mode != "w8a8mxfloat8" or groups not in (1, 2, 8)
                or attention.head_dim != 512 or attention.o_lora_rank != 1024 or attention.dim != 5120):
            raise ValueError("Attention epilogue requires MXFP8, H8/H16/H64 and head/lora/hidden=512/1024/5120")
        self._attn_epilogue = attn_epilogue
        self.heads = attention.num_heads_per_rank
        self.head_dim = attention.head_dim
        self.rope_head_dim = attention.rope_head_dim
        self.rope_key = "win" if attention.attention_type == "win" else "comp"
        self.woa, self.sa = self._weight(attention.wo_a)
        self.wob, self.sb = self._weight(attention.wo_b)

    @staticmethod
    def _weight(linear):
        weight = linear.weight.detach()
        scale = linear.weight_scale.detach().view(torch.uint8)
        # Non-NZ weights are cast to ND and transposed; MX scales are >= 3D
        # ([..., groups, N, 2] after reshape_mx_scale), so transpose(-3, -2) keeps the pair dim.
        if torch_npu.get_npu_format(weight) != ACL_FORMAT_FRACTAL_NZ:
            if scale.ndim < 3:
                raise ValueError(f"Expected >= 3D packed MX scale, got shape {tuple(scale.shape)}")
            weight = torch_npu.npu_format_cast(weight, ACL_FORMAT_ND).transpose(-2, -1).contiguous()
            scale = scale.transpose(-3, -2)
        return weight, scale.contiguous()

    def run(self, output, metadata, *, rope=None):
        cos, sin = get_fused_rope(metadata, self.rope_key) if rope is None else rope
        # The DSL epilogue takes RoPE sine before cosine.
        return self._attn_epilogue(
            output.to(torch.bfloat16).contiguous(), self.woa, self.wob, self.sa, self.sb, sin, cos)

    def warmup(self, tokens):
        output = torch.full(
            (tokens, self.heads, self.head_dim), 0.01, dtype=torch.bfloat16, device=self.woa.device
        )
        cos = output.new_ones((tokens, self.rope_head_dim), dtype=torch.float32)
        self.run(output, {}, rope=(cos, torch.zeros_like(cos)))
        torch.npu.synchronize()
