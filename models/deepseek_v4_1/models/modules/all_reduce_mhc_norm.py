# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0.
"""DSV4.1 low-latency TP adapter for ops-transformer AllReduceMhcNorm."""

from importlib import import_module

import torch
import torch.distributed as dist

from executor.core.config import PlatformVersion

_ALL_REDUCE_MHC_CONTEXT_SHAPE = (258,)
SUPPORTED_ALL_REDUCE_MHC_TOKENS = (6, 8)


def fused_ar_mhc_enabled(custom_params):
    mode = custom_params.get("kernel_config", {}).get("fused_ar_mhc", "native")
    if mode not in ("native", "ascendc"):
        raise ValueError("kernel_config.fused_ar_mhc must be 'native' or 'ascendc'")
    if mode == "ascendc" and custom_params.get("low_latency_tp") is not True:
        raise ValueError("kernel_config.fused_ar_mhc='ascendc' requires low_latency_tp=True")
    return mode == "ascendc"


def _load_adapter():
    return import_module(
        "cann_ops_transformer_experimental.ops.mc2.all_reduce_mhc_norm.all_reduce_mhc_norm"
    )


def prepare_contexts(model):
    """Prepare HCCL-owned communication windows outside graph capture."""
    config = model.infer_config.model_config
    if model.is_dspark or model.disagg_mode == "PREFILL" or not fused_ar_mhc_enabled(config.custom_params):
        return None

    size = model.infer_config.parallel_config.world_size

    adapter = _load_adapter()
    device = model.model.layers[0].hc_attn_fn.device
    manager = model.comm_manager
    contexts = []
    for source in ("oproj_tp_group", "moe_tp_group"):
        ranks = dist.get_process_group_ranks(manager.get_group(source))
        if ranks != list(range(size)):
            raise ValueError(f"AllReduceMhcNorm requires full TP rank order for {source}")
        # URMA owns a prefix of each group's HCCL buffer until group teardown.
        name = f"mhc_{source}"
        manager.register_group(
            name=name, group_num=1, group_size=size, allow_physical_reuse=False,
            return_name=True, platform_version=config.platform_version,
        )
        group = manager.get_group(name)
        with torch.npu.device(device):
            context, _, _, group_size, _ = adapter._prepare_comm_context(group, device)
        # The ops-transformer ABI requires one int32 context with 258 entries.
        if (group_size != size or context.device != device or context.dtype != torch.int32
                or context.shape != _ALL_REDUCE_MHC_CONTEXT_SHAPE):
            raise RuntimeError(f"Invalid AllReduceMhcNorm context for {name}")
        contexts.append(context)
    manager.mhc_contexts = tuple(contexts)
    return manager.mhc_contexts


def fused_mhc_input(context, layer, partial, residual, post, comb, pre, target):
    """Consume one unreduced TP output and prepare the next normalized input."""
    _, z, _, new_post, new_comb, new_pre, norm = torch.ops.cann_ops_transformer.npu_all_reduce_mhc_norm(
        context, partial, residual, comb, post,
        getattr(layer, f"hc_{target}_fn"),
        getattr(layer, f"hc_{target}_scale"),
        getattr(layer, f"hc_{target}_base"),
        pre, getattr(layer, f"{target}_norm").weight,
        layer.infer_config.parallel_config.world_size, layer.hc_mult, layer.hc_sinkhorn_iters,
        layer.norm_eps, layer.hc_eps,
    )
    return norm, z, new_post, new_comb, new_pre
