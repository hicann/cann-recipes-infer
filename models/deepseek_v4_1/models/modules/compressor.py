# coding=utf-8
# Adapted from
# https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/model.py
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Copyright 2023 DeepSeek-AI and The HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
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

""" PyTorch Index model."""
import weakref
from typing import Optional, Dict

import torch
import torch.distributed as dist

from torch import nn

import torch_npu
from executor.core.config import InferenceConfig, CommManager
from executor.utils.stream_utils import record_event
from module.linear import ReplicatedLinear
from .mega_config import use_mega_compress_index_fusion
from .common_modules import (DeepseekV41RMSNorm, gather_cp_segments, get_cp_tmp_cache,
                             has_cp_decode_requests, scatter_cache_rows)


def write_compressed_kv(kv, slot_mapping, cache):
    """Quantize post-RoPE KV into its shared PA cache."""
    torch.ops.custom.kv_compress_epilog_v2(
        cache.view(-1, cache.shape[-1]),
        kv.view(-1, kv.shape[-1]),
        slot_mapping.view(-1),
        quant_group_size=16,
        quant_mode="mxfp4_bf16",
        round_scale=True,
        x_scale=1.0,
    )


# Weak lookup for custom ops; each Compressor keeps its backend and native handles alive.
_COMPRESSOR_BACKENDS = weakref.WeakValueDictionary()


class MegaCompressorBackend:
    """Model-owned native handles; caller resets captured graphs before close."""
    def __init__(self, layer_idx, device):
        self.programs = {}
        self.closed = False
        _COMPRESSOR_BACKENDS[device, layer_idx] = self

    def prepare(self, batch, ratio, slots, eps, device):
        from ops.mega_compressor import THDecodeHost
        if self.closed:
            raise RuntimeError("Mega Compressor backend is closed")
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("Prepare compressor programs before graph capture")
        key = (batch, ratio, slots, eps)
        if key not in self.programs:
            self.programs[key] = THDecodeHost(batch, 0, ratio, slots, eps, device=device).compile()
        return self.programs[key]

    def close(self):
        if self.closed:
            return
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("Reset graphs before closing compressor owner")
        torch.npu.synchronize()
        for program in self.programs.values():
            program.close()
        self.programs.clear()
        self.closed = True


@torch.library.custom_op("dsv41::mega_compressor", mutates_args=("state_cache",))
def mega_compressor(
    x: torch.Tensor, packed_weights: torch.Tensor, gamma: torch.Tensor, state_cache: torch.Tensor,
    state_block_table: torch.Tensor, cu_seqlens: torch.Tensor, seqused: torch.Tensor,
    start_pos: torch.Tensor, norm_eps: float, cmp_ratio: int, layer_idx: int,
) -> torch.Tensor:
    from ops.mega_compressor import DecodePlan
    total, batch, plan = x.shape[0], seqused.numel(), DecodePlan()
    out = x.new_zeros((min(total, total // cmp_ratio + batch), gamma.shape[-1]))
    workspace = torch.empty(plan.workspace_shape(total), device=x.device, dtype=torch.float32)
    args = (x, packed_weights, gamma, state_cache.view(-1, 1024), start_pos,
            state_block_table, workspace, out, cu_seqlens, seqused)
    owner = _COMPRESSOR_BACKENDS.get((x.device, layer_idx))
    if owner is None or owner.closed:
        raise RuntimeError("Mega Compressor requires a live model-owned backend")
    key = (batch, cmp_ratio, state_cache.shape[1], norm_eps)
    program = owner.programs.get(key)
    if program is None:
        program = owner.prepare(batch, cmp_ratio, state_cache.shape[1], norm_eps, x.device)
    program(*args)
    return out


@mega_compressor.register_fake
def _mega_compressor_fake(x, packed_weights, gamma, state_cache, state_block_table, cu_seqlens,
                          seqused, start_pos, norm_eps, cmp_ratio, layer_idx):
    return x.new_empty((min(x.shape[0], x.shape[0] // cmp_ratio + seqused.numel()), gamma.shape[-1]))


# mega_compressor supports batch=1 and batch>=4 directly; split batch=2/3 into per-request calls.
_UNSUPPORTED_PREFILL_BATCH_SIZES = (2, 3)


def mega_compressor_prefill(compressor, prefill_splits=None, **kwargs):
    used = kwargs["seqused"]
    if used.numel() not in _UNSUPPORTED_PREFILL_BATCH_SIZES:
        return compressor(**kwargs)
    x, ratio, cu, starts = kwargs["x"], kwargs["cmp_ratio"], kwargs["cu_seqlens"], kwargs["start_pos"]
    if prefill_splits is not None:
        offsets, counts = prefill_splits
    else:
        offsets = cu.tolist()
        counts = ((starts + used) // ratio - starts // ratio).tolist()
    output = x.new_zeros((min(x.shape[0], x.shape[0] // ratio + used.numel()), kwargs["wkv"].shape[0]))
    cursor = 0
    for req, count in enumerate(counts):
        begin, end = offsets[req:req + 2]
        if begin == end:
            continue
        inputs = {
            **kwargs,
            "x": x[begin:end],
            "cu_seqlens": cu[req:req + 2] - begin,
            "seqused": used[req:req + 1],
            "start_pos": starts[req:req + 1],
            "state_block_table": kwargs["state_block_table"][req:req + 1],
        }
        output[cursor:cursor + count].copy_(compressor(**inputs)[:count])
        cursor += count
    return output


class Compressor(nn.Module):
    def __init__(self, config, infer_config: InferenceConfig, layer_idx: Optional[int] = None, compress_ratio: int = 4,
                rotate: bool = False, head_dim: int = 512, prefix: Optional[str] = "",
                comm_manager: CommManager = None, **kwargs):
        super().__init__()
        self.infer_config = infer_config
        self.dim = config.hidden_size
        self.head_dim = head_dim
        self.rope_head_dim = config.qk_rope_head_dim
        self.nope_head_dim = self.head_dim - config.qk_rope_head_dim
        self.partial_slice = [self.nope_head_dim, self.head_dim]
        self.compress_ratio = compress_ratio
        self.prefix = prefix
        self.layer_idx = layer_idx
        self.cp_size = self.infer_config.parallel_config.cp_size
        self.comm_manager = comm_manager

        self.use_mega_compressor = (use_mega_compress_index_fusion(infer_config)
                                    and self.compress_ratio > 1)
        if self.use_mega_compressor:
            if (config.hidden_size, head_dim) != (5120, 512):
                raise ValueError("Mega Compressor requires hidden_size=5120 and head_dim=512")
            from ops.mega_compressor import mega_compressor as compressor
        else:
            from cann_ops_transformer.ops.ds41 import compressor
        import custom_ops  # Registers the repository's KV quantization writer.
        self.compressor_ops = compressor
        self.mm_quant_mode = (
            config.quant_config.mm_quant_mode
            if config.quant_config is not None
            else "w16a16")

        # wkv and wgate in checkpoint is stored in bf16, stored in fp32 for convenient
        self.wkv = ReplicatedLinear(self.dim,
                                    self.head_dim,
                                    params_dtype=torch.bfloat16,
                                    quant_config=None,
                                    prefix=f"{prefix}.wkv")
        if self.compress_ratio > 1:
            self.wgate = ReplicatedLinear(self.dim,
                                          self.head_dim,
                                          params_dtype=torch.bfloat16,
                                          quant_config=None,
                                          prefix=f"{prefix}.wgate")
        else:
            self.wgate = None

        self.norm = DeepseekV41RMSNorm(self.head_dim, config.rms_norm_eps)
        self._mega_packed_weights = None
        self._mega_gamma = None
        self._mega_backend = None

    def prepare_mega_weights(self):
        """Pack wkv/wgate and convert norm weight once after model weights are loaded."""
        if not self.use_mega_compressor or self._mega_packed_weights is not None:
            return
        from ops.mega_compressor import DecodePlan, pack_weights
        self._mega_packed_weights = pack_weights(self.wkv.weight.detach(), self.wgate.weight.detach(), DecodePlan())
        self._mega_gamma = self.norm.weight.detach().to(torch.bfloat16).contiguous().view(1, self.head_dim)
        self._mega_backend = MegaCompressorBackend(self.layer_idx, self._mega_packed_weights.device)

    def prepare_mega_program(self, batch: int, cache) -> None:
        """Prepare dynamic-T native handles without executing or mutating state_cache."""
        self.prepare_mega_weights()
        self._mega_backend.prepare(
            batch, self.compress_ratio, cache.state_cache.shape[1],
            self.norm.variance_epsilon, cache.state_cache.device,
        )

    def update_compress_cache(
        self,
        kv: torch.Tensor,
        cmp_slot_mapping: torch.Tensor,
        cmp_cache: torch.Tensor,
    ):
        torch.ops.custom.kv_compress_epilog_v2(
            cmp_cache.view(-1, cmp_cache.shape[-1]),
            kv.view(-1, self.head_dim),
            cmp_slot_mapping.view(-1),
            quant_group_size=16,
            quant_mode="mxfp4_bf16",
            round_scale=True,
            x_scale=1.0,
        )

    def compressor_epilog(self, kv: torch.Tensor, attn_metadata: Dict, kv_cache):
        cmp_slot_mapping = attn_metadata['slot_mapping'][f"c{self.compress_ratio}a_cmp_kv"]
        self.update_compress_cache(kv, cmp_slot_mapping, kv_cache.cmp_cache)

    def compressor_prolog(
        self,
        x: torch.Tensor,
        attn_metadata: Dict,
        kv_cache,
        tmp_cache=None,
        latent_ready_events=None,
    ):
        # tmp_cache is set only by the CP path, where attn_metadata is one zigzag segment's metadata.
        ratio_key = f"{self.compress_ratio}"
        cos_sin = attn_metadata["cos_sin"]
        rope_cos, rope_sin = cos_sin[f"c{ratio_key}a"]

        if self.compress_ratio == 1:
            kv = torch.nn.functional.linear(x.view(-1, self.dim), self.wkv.weight)
            if tmp_cache is not None:
                # Slots and rope follow the packed rows the compressor operator emits, while this
                # projection keeps the CP padding of every request, so drop it the same way.
                valid_rows = attn_metadata["valid_rows"]
                kv = torch.nn.functional.pad(
                    kv.index_select(0, valid_rows), (0, 0, 0, kv.shape[0] - valid_rows.numel()))
        else:
            if tmp_cache is not None:
                cu_seqlens = attn_metadata["cu_seq_lens"][ratio_key]
                seq_used_q = attn_metadata["cmp_seq_used_q"][ratio_key]
                start_pos = attn_metadata["start_pos"][ratio_key]
                state_cache = tmp_cache["state_cache_by_layer"][self.layer_idx]["state_cache"]
                state_block_table = attn_metadata["tmp_block_table"][f"c{ratio_key}a_cmp_state"]
            else:
                cu_seqlens = attn_metadata["cu_seq_lens_q"]
                seq_used_q = attn_metadata["seq_used_q"]
                start_pos = attn_metadata["start_pos"]
                state_cache = kv_cache.state_cache
                state_block_table = attn_metadata["block_table"][f"c{ratio_key}a_cmp_state"]
            cmpr_input_kwargs = {
                "x": x.view(-1, self.dim),
                "wkv": self.wkv.weight.detach(),
                "wgate": self.wgate.weight.detach(),
                "seqused": seq_used_q,
                "start_pos": start_pos,
                "cmp_ratio": self.compress_ratio,
                "cu_seqlens": cu_seqlens,
                "state_cache": state_cache.view(*state_cache.shape[:-2], -1),
                "state_block_table": state_block_table[:, 0],
            }
            if not self.use_mega_compressor:
                kv = self.compressor_ops(**cmpr_input_kwargs)
            else:
                for name in ("seqused", "start_pos", "cu_seqlens", "state_block_table"):
                    cmpr_input_kwargs[name] = cmpr_input_kwargs[name].to(torch.int32).contiguous()
                if not attn_metadata["is_prefill"]:
                    if self._mega_packed_weights is None:
                        self.prepare_mega_weights()
                    kv = torch.ops.dsv41.mega_compressor(
                        x=cmpr_input_kwargs["x"], packed_weights=self._mega_packed_weights, gamma=self._mega_gamma,
                        state_cache=cmpr_input_kwargs["state_cache"],
                        state_block_table=cmpr_input_kwargs["state_block_table"],
                        cu_seqlens=cmpr_input_kwargs["cu_seqlens"], seqused=cmpr_input_kwargs["seqused"],
                        start_pos=cmpr_input_kwargs["start_pos"], norm_eps=self.norm.variance_epsilon,
                        cmp_ratio=self.compress_ratio, layer_idx=self.layer_idx)
                else:
                    cmpr_input_kwargs.update(
                        norm_weight=self.norm.weight.detach(), norm_eps=self.norm.variance_epsilon,
                    )
                    splits_by_ratio = attn_metadata.get("mega_compressor_prefill_splits")
                    prefill_splits = (
                        splits_by_ratio.get(self.compress_ratio) if splits_by_ratio is not None else None
                    )
                    kv = mega_compressor_prefill(
                        self.compressor_ops, prefill_splits=prefill_splits, **cmpr_input_kwargs
                    )
                    groups = ((start_pos + seq_used_q) // self.compress_ratio
                              - start_pos // self.compress_ratio).sum()
                    valid = torch.arange(kv.shape[0], device=kv.device) < groups.to(kv.device)
                    kv = kv.masked_fill(~valid[:, None], 0)

        if not self.use_mega_compressor:
            kv = torch_npu.npu_rms_norm(
                kv, self.norm.weight, self.norm.variance_epsilon,
            )[0]
        latent = kv.clone()
        if latent_ready_events is not None:
            record_event(True, latent_ready_events, 1)
        kv_rope_view = kv.view(-1, 1, 1, self.head_dim)
        rope_cos = rope_cos.view(-1, 1, 1, self.rope_head_dim)
        rope_sin = rope_sin.view(-1, 1, 1, self.rope_head_dim)
        torch.ops.cann_ops_transformer.inplace_partial_rotary_mul(
            kv_rope_view,
            rope_cos,
            rope_sin,
            rotary_mode="interleave",
            partial_slice=self.partial_slice,
        )
        return kv, latent

    def forward(
        self,
        x: torch.Tensor,
        attn_metadata: Dict,
        is_prefill: bool,
        kv_cache,
    ):
        if is_prefill and self.cp_size > 1:
            return self.forward_cp(x, attn_metadata, kv_cache)
        kv, latent = self.compressor_prolog(x, attn_metadata, kv_cache)
        self.compressor_epilog(kv, attn_metadata, kv_cache)
        return latent

    def forward_cp(self, x: torch.Tensor, attn_metadata: Dict, kv_cache):
        """Compress the two zigzag segments in turn, then gather the rows of the whole sequence.

        Returns the per-segment latent, which the Indexer turns into index K.
        """
        ratio_key = f"{self.compress_ratio}"
        cp_metadata = attn_metadata["cp_metadata"]
        tmp_cache = get_cp_tmp_cache(attn_metadata, self.compress_ratio)
        segments = x.chunk(2, dim=0)
        remainders = self.gather_remainders(segments, cp_metadata)
        latent_list, kv_list = [], []
        for zigzag_flag, x_seg in zip(("prev", "next"), segments):
            seg_metadata = attn_metadata[zigzag_flag]
            # Written right before the segment that reads it, so no tail state is overwritten.
            self.write_remainder_state(seg_metadata, remainders, tmp_cache)
            kv, latent = self.compressor_prolog(x_seg, seg_metadata, kv_cache, tmp_cache)
            latent_list.append(latent)
            kv_list.append(kv)

        # Quantize this rank's rows before they travel: identity slots keep them contiguous,
        # so the gather moves 320 byte rows instead of 1024 byte bf16 ones and each rank
        # quantizes only its own share.
        scratch = tmp_cache["cmp_scratch"]
        rows = 0
        for kv in kv_list:
            self.update_compress_cache(
                kv,
                torch.arange(rows, rows + kv.shape[0], dtype=torch.int32, device=kv.device),
                scratch,
            )
            rows += kv.shape[0]

        all_kv = gather_cp_segments(
            scratch.view(-1, scratch.shape[-1])[:rows], cp_metadata,
            self.comm_manager.get_group("cp_group"))
        scatter_cache_rows(tmp_cache["cmp_cache"], cp_metadata["slot_mapping_cmp"][ratio_key], all_kv)
        if has_cp_decode_requests(cp_metadata):
            scatter_cache_rows(
                kv_cache.cmp_cache, cp_metadata["slot_mapping_cmp_for_decode"][ratio_key], all_kv)
        if self.compress_ratio > 1:
            self.sync_cp_state(attn_metadata, kv_cache, tmp_cache)
        return latent_list

    def gather_remainders(self, segments, cp_metadata):
        """Collect the last hidden of every segment, which completes the next segment's group.

        One carry token per segment completes a group of at most two.
        """
        if self.compress_ratio <= 1 or not cp_metadata["needs_remainder"]:
            return None
        segment_lens = cp_metadata["segment_lens"]
        tail_index, offset = [], 0
        for segment_len in segment_lens:
            offset += segment_len
            tail_index.append(offset - 1)
        tail_index = torch.tensor(tail_index, dtype=torch.long, device=segments[0].device)
        tails = torch.cat([seg.view(-1, self.dim).index_select(0, tail_index) for seg in segments], dim=0)
        all_tails = gather_cp_segments(tails, cp_metadata, self.comm_manager.get_group("cp_group"))
        return all_tails.view(-1, len(segment_lens), self.dim)

    def write_remainder_state(self, seg_metadata, remainders, tmp_cache):
        """Project the preceding segment's last hidden and write it as this segment's carry."""
        if remainders is None:
            return
        remainder = seg_metadata["remainder"][f"{self.compress_ratio}"]
        if remainder is None:
            return
        source = remainders[seg_metadata["segment_idx"] - 1].index_select(0, remainder["requests"]).float()
        state = torch.cat([
            torch.nn.functional.linear(source, self.wkv.weight.float()),
            torch.nn.functional.linear(source, self.wgate.weight.float()),
        ], dim=-1)
        state_cache = tmp_cache["state_cache_by_layer"][self.layer_idx]["state_cache"]
        scatter_cache_rows(state_cache.flatten(-2), remainder["slots"], state)

    def sync_cp_state(self, attn_metadata: Dict, kv_cache, tmp_cache):
        """Keep the state of the segment holding the last valid token and hand it to decode."""
        cp_group = self.comm_manager.get_group("cp_group")
        cp_size = dist.get_world_size(cp_group)
        cp_metadata = attn_metadata["cp_metadata"]
        state_key = f"c{self.compress_ratio}a_cmp_state"
        state_cache = tmp_cache["state_cache_by_layer"][self.layer_idx]["state_cache"]
        gathered = state_cache.new_empty([state_cache.shape[0] * cp_size, *state_cache.shape[1:]])
        dist.all_gather_into_tensor(gathered, state_cache, group=cp_group)
        # Requests end on different ranks, so every state block takes its own source rank.
        state_blocks = cp_metadata["tmp_block_table"][state_key][:, 0].long()
        source_ranks = torch.tensor(
            cp_metadata["last_segment_rank"], dtype=torch.long, device=state_cache.device)
        state_cache[state_blocks] = gathered.view(cp_size, *state_cache.shape)[source_ranks, state_blocks]

        if attn_metadata["is_warm_up"] or not has_cp_decode_requests(cp_metadata):
            return
        # One persistent state block per owned request, so both sides index by the same requests.
        owned_requests = cp_metadata["owner_request_indices"].to(state_blocks.device)
        dst_block_ids = attn_metadata["block_table"][state_key][owned_requests, 0].long()
        kv_cache.state_cache[dst_block_ids] = state_cache[state_blocks[owned_requests]]
