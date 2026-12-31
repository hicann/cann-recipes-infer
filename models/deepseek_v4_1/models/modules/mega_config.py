# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0.
"""Helper for querying Mega kernel backend switches from inference config."""

from executor.core.config import PlatformVersion

MLA_REUSE_TP_SIZE = 8
ATTN_POST_MAX_GROUP_SIZE = 8


def get_attn_mode(infer_config):
    """attn_mode selects the fused attention path; unset keeps the default native chain."""
    mode = infer_config.model_config.custom_params.get("kernel_config", {}).get("attn_mode")
    if mode is not None and mode not in ("mega_mla", "mega_mla_continuous"):
        raise ValueError(
            f"Unsupported kernel_config.attn_mode {mode!r}; "
            "supported: ('mega_mla', 'mega_mla_continuous')")
    return mode


def use_mega_mla(infer_config):
    """Fused MLA enabled via kernel_config.attn_mode: mega_mla."""
    if get_attn_mode(infer_config) != "mega_mla":
        return False
    model = infer_config.model_config
    if model.platform_version != PlatformVersion.ASCEND_950 or model.exe_mode not in (
            "eager", "npugraph_ex"):
        raise ValueError("attn_mode mega_mla requires Ascend 950 in eager or npugraph_ex mode")
    return True


def use_mega_mla_continuous(infer_config):
    return get_attn_mode(infer_config) == "mega_mla_continuous"


def use_tp8_reuse(infer_config):
    return (
        infer_config.model_config.custom_params.get("low_latency_tp", False)
        and infer_config.parallel_config.attn_tp_size == MLA_REUSE_TP_SIZE
        and use_mega_mla_continuous(infer_config)
    )


def use_mega_compress_index_fusion(infer_config):
    """Fused compressor/indexer kernels only run on the low-latency TP path."""
    return bool(infer_config.model_config.custom_params.get("low_latency_tp", False))


def use_attn_post(infer_config):
    params = infer_config.model_config.custom_params
    backend = params.get("kernel_config", {}).get("attn_post", "native")
    if backend not in ("native", "ascendc"):
        raise ValueError("kernel_config.attn_post must be native or ascendc")
    return backend == "ascendc"


def oproj_group_size(infer_config):
    parallel = infer_config.parallel_config
    if not use_attn_post(infer_config):
        return parallel.o_proj_tp_size
    if parallel.world_size > ATTN_POST_MAX_GROUP_SIZE:
        raise ValueError(
            f"attn_post does not support communication groups larger than {ATTN_POST_MAX_GROUP_SIZE} ranks, "
            f"got world_size={parallel.world_size}"
        )
    if (infer_config.model_config.custom_params.get("low_latency_tp") or parallel.attn_tp_size != 1
            or parallel.cp_size != 1):
        raise ValueError("attn_post requires DP attention and CP1 without low_latency_tp")
    return parallel.world_size
