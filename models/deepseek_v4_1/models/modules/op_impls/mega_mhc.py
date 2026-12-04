# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0.
"""MegaMhc adapters for intra-block and cross-block residual boundaries."""

import logging

MEGA_SINKHORN_ITERS = 20
MEGA_HF32 = 1
MEGA_UNQUANTIZED = 0

logger = logging.getLogger(__name__)


def _mega_mhc_input(self, hidden_states, residual, post, comb, prev_pre, target):
    """Fuse previous Post + target Pre + RMSNorm, preserving shifted Pre/Sinkhorn."""
    try:
        from cann_ops_transformer import mega_mhc
    except Exception:
        logger.error("Failed to import cann_ops_transformer.mega_mhc")
        raise

    # Enable Sinkhorn by default, with 20 iterations.
    new_residual, new_post, new_comb, new_pre, y, _, _ = mega_mhc(
        hidden_states,
        residual,
        post.unsqueeze(-1),
        getattr(self, "hc_" + target + "_fn"),
        getattr(self, "hc_" + target + "_scale"),
        getattr(self, "hc_" + target + "_base"),
        getattr(self, target + "_norm").weight,
        comb_res_mix=comb,
        shifted_prev_mix=prev_pre.unsqueeze(-1),
        rms_norm_0_weight=None,
        rms_norm_mid_weight=None,
        rms_norm_eps=self.norm_eps,
        hc_norm_eps=self.norm_eps,
        hc_pre_eps=self.hc_eps,
        hc_mult=self.hc_mult,
        inner_precise=MEGA_HF32,
        sinkhorn_eps=self.hc_eps,
        num_sinkhorn_iters=MEGA_SINKHORN_ITERS,
        output_mode=MEGA_UNQUANTIZED,
    )
    # CANN returns normalized Res coefficients.
    return y, new_residual, new_post.squeeze(-1), new_comb, new_pre.squeeze(-1)
