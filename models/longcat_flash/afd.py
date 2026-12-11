# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from executor.core.engine.execution_engine import ExecutionEngine


def _build_cpu_group_config(cfg, half_world_size):
    """Describe the leader and paired FFN/Attention CPU groups for AFD."""
    group_size = cfg.attn_tp_size * cfg.cp_size
    dp_size = cfg.attn_dp_size
    paired_subgroups = []
    for dp_idx in range(dp_size):
        ffn_ranks = list(range(dp_idx * group_size, (dp_idx + 1) * group_size))
        attention_ranks = [half_world_size + rank for rank in ffn_ranks]
        paired_subgroups.append(ffn_ranks + attention_ranks)
    return {
        "dp_leader_group": (
            [[half_world_size + i * group_size for i in range(dp_size)]]
            if dp_size > 1 else []
        ),
        "tp_cpu_group": paired_subgroups,
    }


class LongcatFlashAfdEngine(ExecutionEngine):
    """Shared lifecycle and topology behavior for LongCat AFD ranks."""

    def __init__(self, infer_config):
        if infer_config.model_config.custom_params.get("enable_prefill_skip", False):
            raise ValueError("enable_prefill_skip cannot be used with LongCat AFD")
        super().__init__(infer_config)
        self.half_world_size = infer_config.parallel_config.world_size // 2
        self.logical_rank_size = self.half_world_size
        self.phase_source_offset = self.half_world_size

        self.cpu_group_config = _build_cpu_group_config(
            infer_config.parallel_config, self.half_world_size,
        )

    def forward_batch(self, batch, prefill_rounds=1):
        # AFD peers must execute matching send/recv counts; timing repeats are unsupported.
        return super().forward_batch(batch, prefill_rounds=1)

    def on_prefill_cache_allocation_failure(self, request, scheduled_tokens):
        raise RuntimeError(
            "LongCat AFD prefill KV cache allocation failed; peer token counts "
            "would diverge and hang in send/recv. "
            f"request_id={request.request_id}, scheduled_tokens={scheduled_tokens}, "
            f"global_rank={self.global_rank}"
        )


class LongcatFlashAttentionEngine(LongcatFlashAfdEngine):
    """Engine for the Attention half of a LongCat AFD deployment."""


def _validate_afd_world_size(world_size):
    """Validate the AFD world size and return the size of one rank half."""
    if world_size % 2 != 0:
        raise ValueError(f"AFD requires even world_size, got {world_size}.")
    return world_size // 2


def apply_parallel_config(config):
    parallel_config = config.parallel_config
    if parallel_config.cp_size != 1:
        raise ValueError(f"AFD does not support cp_size > 1, got {parallel_config.cp_size}.")
    world_size = parallel_config.world_size
    half_world_size = _validate_afd_world_size(world_size)
    for name in ("attn_tp_size", "moe_tp_size", "embed_tp_size", "lmhead_tp_size",
                 "dense_tp_size", "o_proj_tp_size"):
        size = getattr(parallel_config, name)
        if half_world_size % size != 0:
            raise ValueError(
                f"AFD effective world_size={half_world_size} not divisible by {name}={size}."
            )
    parallel_config.attn_dp_size = half_world_size // parallel_config.attn_tp_size
    parallel_config.moe_ep_size = half_world_size // parallel_config.moe_tp_size
    parallel_config.embed_dp_size = half_world_size // parallel_config.embed_tp_size


def get_prompt_dp_rank(config, global_rank):
    half_world_size = config.parallel_config.world_size // 2
    return (global_rank % half_world_size) // config.parallel_config.attn_tp_size


def get_rank_role(config):
    """Return the LongCat AFD role for the current process."""
    if not config.model_config.custom_params.get("enable_afd", False):
        return None
    half_world_size = config.parallel_config.world_size // 2

    return "attention" if config.parallel_config.global_rank >= half_world_size else "ffn"


def create_offline_engine(config):
    role = get_rank_role(config)
    if role is None:
        return None
    if role == "attention":
        return LongcatFlashAttentionEngine(config)

    from .models.ffn import LongcatFlashFfnEngine
    return LongcatFlashFfnEngine(config)
