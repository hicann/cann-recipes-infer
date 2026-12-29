# Copyright (c) 2026. Licensed under the Apache License, Version 2.0.
"""DeepGEMM Mega Gate for DeepSeek-V4.1."""
from typing import Optional

import torch


@torch.library.custom_op("recipes_mega_gate::forward", mutates_args=())
def _mega_gate_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    image_bias: Optional[torch.Tensor],
    image_mask: Optional[torch.Tensor],
    top_k: int,
    routed_scaling_factor: float,
    ep_rank: int,
    scoring_func: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    import deep_gemm

    return deep_gemm.bf16_mega_gate(
        x,
        weight,
        num_topk=top_k,
        use_shared_as_routed=False,
        num_shared_experts=0,
        routed_scaling_factor=routed_scaling_factor,
        ep_rank=ep_rank,
        scoring_func=scoring_func,
        bias=bias,
        image_bias=image_bias,
        image_token_mask=image_mask,
    )


@_mega_gate_gemm.register_fake
def _mega_gate_graph_adaptation(
    x, weight, bias, image_bias, image_mask, top_k, routed_scaling_factor, ep_rank, scoring_func,
):
    # Construct tensors to adapt the Mega Gate operator to graph mode.
    shape = (x.shape[0], top_k)
    return (
        torch.empty(shape, device=x.device, dtype=torch.int64),
        torch.empty(shape, device=x.device, dtype=torch.float32),
    )
