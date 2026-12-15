# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0.
"""mega_attention_bnn: target-model DP decode mHC/Attention/mHC fusion."""

from copy import copy

import torch
import torch_npu


@torch.no_grad()
def prepare_mega_attention_bnn_weights(layer):
    """Preprocessing of mega_attention_bnn operator weights: transpose, types, etc."""
    attention = layer.attn
    if attention.mm_quant_mode != "w8a8mxfloat8":
        raise ValueError("BNN output projection quantization only supports w8a8mxfloat8.")
    weights = {}
    for name, linear in (
        ("wqa", attention.wq_a), ("wqb", attention.wq_b), ("wkv", attention.wkv),
        ("woa", attention.wo_a), ("wob", attention.wo_b),
    ):
        weight, scale = linear.weight, linear.weight_scale
        if name in ("wqa", "wqb", "wkv"):
            nd = torch_npu.npu_format_cast(weight, torch_npu.Format.ND)
            weight = torch_npu.npu_format_cast(
                nd.transpose(0, 1).contiguous(), torch_npu.Format.FRACTAL_NZ)
            scale = scale.transpose(0, 1).contiguous()
        else:
            if torch_npu.get_npu_format(weight) != torch_npu.Format.FRACTAL_NZ:
                weight = torch_npu.npu_format_cast(weight, torch_npu.Format.FRACTAL_NZ)
            scale = scale.contiguous()
        weights[name] = weight
        # Use View to ensure the format requirements are met without changing the stored values.
        weights["descale_" + name] = (
            scale.view(torch.float8_e8m0fnu) if scale.dtype == torch.uint8 else scale)
    weights["norm_weight_qr"] = attention.q_norm.weight.to(torch.float32)
    weights["norm_weight_kv"] = attention.kv_norm.weight.to(torch.float32)
    weights["sinks"] = attention.attn_sink.to(torch.float32)
    weights.update(
        fn=layer.hc_attn_fn,
        mix_scales=layer.hc_attn_scale,
        mix_bases=layer.hc_attn_base,
        rmsnorm_weight=layer.attn_norm.weight,
        mhc2_fn=layer.hc_ffn_fn,
        mhc2_scales=layer.hc_ffn_scale,
        mhc2_bases=layer.hc_ffn_base,
        mhc2_gamma=layer.ffn_norm.weight,
    )
    return weights


@torch.no_grad()
def warmup_mega_attention_bnn(layer, previous, x, metadata, cache):
    """Warm up one caller-validated BNN layer using private activations and KV."""
    from .registry import OpKernel

    tokens = x.shape[0]
    residual = x.new_full((tokens, previous.hc_mult, x.shape[-1]), 0.01)
    initial_mix = x.new_full(
        (tokens, previous.hc_mult), 1.0 / previous.hc_mult, dtype=torch.float32)
    x, post, comb, pre = OpKernel.hc_pre(
        residual, initial_mix, previous.hc_ffn_fn, previous.hc_ffn_scale,
        previous.hc_ffn_base, previous.hc_mult, previous.hc_sinkhorn_iters,
        previous.norm_eps, previous.hc_eps)

    private_metadata = dict(metadata, mega_attention_bnn_inputs={})
    private_cache = copy(cache)
    private_cache.win_kv = cache.win_kv.clone()
    private_cache.shared_idx = x.new_zeros(
        (tokens, layer.attn.config.index_topk), dtype=torch.int32)
    outputs = _mega_attention_bnn_input(
        layer, x, (residual, post, comb, pre), private_metadata,
        private_cache, layer.mega_attention_bnn_weights)
    torch.npu.synchronize()
    del outputs


def _mega_attention_bnn_input(layer, x, pre_mix, metadata, cache, weights):
    """Run DP decode fusion with the layer's prepared weights and shared KV cache."""
    attention = layer.attn
    if attention.mm_quant_mode != "w8a8mxfloat8":
        raise ValueError("BNN output projection quantization only supports w8a8mxfloat8.")

    tokens = x.shape[0]
    inputs = metadata.setdefault("mega_attention_bnn_inputs", {})
    if not inputs:
        # Recipe RoPE is interleaved; the ABI consumes compact FP32 [T,32].
        cos, sin = (value.reshape(-1, 64)[:, ::2].float().contiguous()
                    for value in metadata["cos_sin"]["comp"])
        inputs.update(
            rope_cos=cos, rope_sin=sin, ep_rope_cos=cos, ep_rope_sin=sin,
            cache_index=metadata["cache_slot_mapping"]["win_kv"].reshape(-1).to(torch.int64),
            ori_sparse_indices=metadata["win_sparse_indices"].reshape(tokens, -1).to(torch.int32),
            ori_block_table=metadata["block_table"]["win_kv"].to(torch.int32),
            ori_topk_length=metadata["win_topk_length"].reshape(-1).to(torch.int32),
            cu_seqlens_q=metadata["cu_seq_lens_q"].to(torch.int32),
            seqused_q=metadata["seq_used_q"].to(torch.int32),
        )
    ratio = str(attention.compress_ratio)
    prev_residual, prev_post, prev_comb, prev_pre = pre_mix
    args = dict(
        x=x, residual=prev_residual, previous_mix=prev_pre, post_mix=prev_post,
        comb_res_mix=prev_comb,
        kv_cache=cache.win_kv, cmp_kv=cache.cmp_cache,
        cmp_sparse_indices=cache.shared_idx, metadata=None,
        cmp_block_table=metadata["block_table"][f"c{ratio}a_cmp_kv"].to(torch.int32),
        cmp_topk_length=metadata["cmp_topk_length_by_ratio"][ratio].reshape(-1).to(torch.int32),
        hc_norm_eps=layer.norm_eps, hc_pre_eps=layer.hc_eps,
        sinkhorn_eps=layer.hc_eps, num_sinkhorn_iters=layer.hc_sinkhorn_iters,
        rmsnorm_eps=layer.norm_eps, norm_eps=attention.eps,
        softmax_scale=attention.softmax_scale,
    )
    args.update(weights)
    args.update(inputs)
    # qr_norm is the exported BF16 normalized Q-down, it is not required for FFN computation.
    (_qr_norm, new_residual2, new_post_mix2, new_comb_res_mix2, y_ffn, new_previous_mix2) = (
        torch.ops.bytenn_dsl_ops.mega_attention_dsl_bnn(**args, mhc2_quant_mode=0)
    )
    return y_ffn, new_residual2, new_post_mix2, new_comb_res_mix2, new_previous_mix2
