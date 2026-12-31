# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0.
"""Fused attention epilogue backend adapter for DeepSeek-V4.1."""

import atexit
from functools import lru_cache

import torch
import torch.distributed as dist
import torch_npu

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
        # Move encoded scale bytes before restoring the E8M0 public ABI dtype.
        # E8M0 layout transforms are not supported by every AICPU fallback.
        scale = linear.weight_scale.detach().view(torch.uint8)
        # Non-NZ weights are cast to ND and transposed; MX scales are >= 3D
        # ([..., groups, N, 2] after reshape_mx_scale), so transpose(-3, -2) keeps the pair dim.
        if torch_npu.get_npu_format(weight) != ACL_FORMAT_FRACTAL_NZ:
            if scale.ndim < 3:
                raise ValueError(f"Expected >= 3D packed MX scale, got shape {tuple(scale.shape)}")
            dtype = weight.dtype
            weight = (torch_npu.npu_format_cast(weight, ACL_FORMAT_ND).view(torch.uint8)
                      .transpose(-2, -1).contiguous().view(dtype))
            scale = scale.transpose(-3, -2)
        return weight, scale.contiguous().view(torch.float8_e8m0fnu)

    def run(self, output, metadata, *, rope=None):
        cos, sin = metadata["projection_rope"][self.rope_key] if rope is None else rope
        # The DSL epilogue takes RoPE sine before cosine.
        return self._attn_epilogue(
            output.to(torch.bfloat16).contiguous(), self.woa, self.wob, self.sa, self.sb, sin, cos)


class _AttnPostContext:
    """Target layers share one Jetty workspace on the existing OProj group."""

    def __init__(self, group):
        self.group = group
        self.workspace = None

    @classmethod
    @lru_cache(maxsize=1)
    def for_group(cls, group):
        return cls(group)

    def get_workspace(self, config):
        if self.workspace is None:
            from cann_ops_transformer_experimental.ops.attention.attention_output_projection_mxfp8 import (
                initialize, shutdown,
            )

            self.workspace = initialize(group=self.group, config=config)

            def close():
                if dist.is_initialized():
                    shutdown(self.workspace[0])

            atexit.register(close)
        return self.workspace


class AttnPostBackend:
    """Full DP attention heads in, locally owned token rows out (ops-transformer #19984)."""

    def __init__(self, attention):
        from cann_ops_transformer_experimental.ops.attention.attention_output_projection_mxfp8 import (
            attention_output_projection_mxfp8, pack_weights,
        )

        if attention.mm_quant_mode != "w8a8mxfloat8":
            raise ValueError("AttnPost requires MXFP8 weights")
        self.rope_key = "win" if attention.attention_type == "win" else "comp"
        self.project = attention_output_projection_mxfp8
        group = attention.comm_manager.get_group("oproj_tp_group")
        self.workspace = _AttnPostContext.for_group(group).get_workspace(attention.config)
        self.weights = pack_weights(*self._weight(attention.wo_a), *self._weight(attention.wo_b))

    @staticmethod
    def _weight(linear):
        # Loader already produced [G,K,N] / [K,N] with paired E8M0 scales.
        weight = linear.weight.detach()
        if torch_npu.get_npu_format(weight) == ACL_FORMAT_FRACTAL_NZ:
            weight = torch_npu.npu_format_cast(weight, ACL_FORMAT_ND)
        return weight.contiguous(), linear.weight_scale.detach().contiguous().view(torch.uint8)

    def run(self, output, metadata, *, rope=None):
        # Reuse the forward cosine and inverse sine across target layers.
        if rope is None:
            cache = metadata["projection_rope"]
            cos, _ = cache[self.rope_key]
            key = self.rope_key + "_neg_sin"
            if key not in cache:
                cache[key] = metadata["cos_sin"][key].reshape_as(cos).float().contiguous()
            neg_sin = cache[key]
        else:
            cos, neg_sin = rope
        return self.project(output.to(torch.bfloat16).contiguous(), cos, neg_sin, self.weights, self.workspace)
