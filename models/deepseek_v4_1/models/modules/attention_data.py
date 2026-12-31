# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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

""" PyTorch Attention input model."""
import os
import math
import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist
from executor.core.config import InferenceConfig, PlatformVersion
from executor.utils.forward_metadata import BatchStage
from .mega_config import use_mega_compress_index_fusion
from .common_modules import (PACKED_KV_STORAGE_DTYPE, PACKED_KV_COMPUTE_DTYPE, get_kv_cache_dim,
                             gather_cp_segments, has_cp_decode_requests)
from .indexer import MXFP4_VALUES_PER_BYTE, MXFP4_SCALE_GROUP_SIZE


def _engram_decode_prefix_row(ids, prefix_len, image_token_id, engram_pad_id, *, include_last=False):
    # all_token_ids includes the current query token t; Engram needs the
    # tokens immediately before it. n-grams must not span image tokens: an
    # image token and everything farther away is padded out, and a short
    # history is left-padded with engram_pad_id.
    tail = ids[-prefix_len:] if include_last else ids[-prefix_len - 1:-1]
    row, blocked = [], False
    for tid in reversed(tail):
        blocked = blocked or tid == image_token_id
        row.append(engram_pad_id if blocked else tid)
    row.reverse()
    return [engram_pad_id] * (prefix_len - len(tail)) + row


def _decode_history_prefix(config, batch, history, bsz, prefix_len, device):
    """Advance the prefix only through the previous query's committed input tokens."""
    pad = config.engram_pad_id
    image = config.image_token_id
    requests = getattr(batch, "requests", None)
    if not requests or getattr(batch, "is_dummy", False):
        return torch.full((bsz, prefix_len), pad, dtype=torch.long, device=device)

    previous = history.prefix_ids
    if previous is None or len(history.row_pairs) < len(requests):
        # The host is one step behind for ordinary continuing rows. For fresh
        # rows the current seed is already present, just like synchronous decode.
        continuing = {row for row, _ in history.row_pairs}
        values = [
            _engram_decode_prefix_row(req.get_all_token_ids(), prefix_len, image, pad,
                                      include_last=row in continuing)
            if previous is None or row not in continuing else [pad] * prefix_len
            for row, req in enumerate(requests)
        ]
        values.extend([[pad] * prefix_len] * (bsz - len(values)))
        host = torch.tensor(values, dtype=torch.long, device="cpu")
        upload = getattr(history, "upload", None)
        prefix = upload(host, device) if upload else host.to(device, non_blocking=True)
        if previous is None:
            return prefix
    elif history.rows is not None:
        prefix = previous.new_full((bsz, prefix_len), pad)

    # Fused DSpark commits the seed and accepted drafts, excluding the
    # replacement/bonus token, which is the seed for the next round.
    inputs = history.input_ids
    if history.previous_rows is not None:
        previous = previous.index_select(0, history.previous_rows)
        inputs = inputs.index_select(0, history.previous_rows)
    offsets = torch.arange(1, prefix_len + 1, device=device).unsqueeze(0)
    indices = history.accepted_num.reshape(-1, 1) + offsets
    tail = torch.cat((previous, inputs), dim=1).gather(1, indices)
    if image is not None:
        last_image = torch.where(tail == image, offsets, 0).amax(dim=1, keepdim=True)
        tail = tail.masked_fill(offsets <= last_image, pad)
    if history.rows is None:
        # The continuing requests still occupy the same leading rows.
        missing = bsz - tail.shape[0]
        return F.pad(tail, (0, 0, 0, missing), value=pad) if missing else tail
    return prefix.index_copy_(0, history.rows, tail)


def build_engram_hash_inputs(config, input_ids, is_prefill,
                             actual_seq_lengths_q, batch, padded_seq_lengths=None, decode_history=None):
    """Build the hash inputs consumed by models.modules.engram.

    Returns (prefix_input_ids, ngram_shift_mask, hash_input_ids,
    hash_select_indices); decode builds
    prefix_input_ids [bsz, ngram_size-1] from the cached request
    histories, prefill builds ngram_shift_mask [total_tokens,
    ngram_size] (True = the token at that shift is usable) over the
    packed input before CP splits it. When a range needs history,
    hash_select_indices keeps only its query rows after hashing.

    CP pads every request at its own tail, so padded_seq_lengths gives the row
    stride of each request while actual_seq_lengths_q gives its valid span.
    """
    prefix_input_ids = None
    ngram_shift_mask = None
    hash_input_ids = input_ids
    hash_select_indices = None
    prefix_len = max(0, int(config.engram_max_ngram_size) - 1)
    if prefix_len:
        if is_prefill:
            hash_seq_lens = [int(seq_len) for seq_len in actual_seq_lengths_q.tolist()]
            requests = getattr(batch, "requests", None) or []
            ranges = [request.get_prefill_range() for request in requests]
            if any(start > 0 for start, _ in ranges):
                # Only the preceding N-1 tokens can contribute to a query's n-grams.
                sequences = []
                query_indices = []
                offset = 0
                for request, (start, end) in zip(requests, ranges):
                    history_len = min(start, prefix_len)
                    ids = request.input_ids[start - history_len:end].to(input_ids.device)
                    sequences.append(ids)
                    query_indices.append(torch.arange(
                        offset + history_len, offset + ids.numel(), device=input_ids.device,
                    ))
                    offset += ids.numel()
                hash_input_ids = torch.cat(sequences)
                hash_select_indices = torch.cat(query_indices)
                hash_seq_lens = [ids.numel() for ids in sequences]

            # Packed prefill tokens must not borrow history across a request
            # boundary or an image token.
            total_tokens = hash_input_ids.reshape(-1).numel()
            ngram_shift_mask = torch.zeros(
                total_tokens,
                prefix_len + 1,
                dtype=torch.bool,
                device=input_ids.device,
            )
            flat_ids = hash_input_ids.reshape(-1)
            image_token_id = config.image_token_id
            strides = padded_seq_lengths if padded_seq_lengths is not None else hash_seq_lens
            offset = 0
            for seq_len, stride in zip(hash_seq_lens, strides):
                local_pos = torch.arange(seq_len, device=input_ids.device)
                order = torch.arange(prefix_len + 1, device=input_ids.device)
                image_mask = flat_ids[offset:offset + seq_len] == image_token_id
                distance_from_blocker = local_pos - torch.cummax(
                    local_pos.masked_fill(~image_mask, -1), 0
                ).values
                # A shift is valid only if it stays after the nearest blocker.
                ngram_shift_mask[offset:offset + seq_len] = (
                    distance_from_blocker[:, None] > order[None, :]
                )
                offset += stride
        elif decode_history is not None:
            prefix_input_ids = _decode_history_prefix(
                config, batch, decode_history, actual_seq_lengths_q.shape[0], prefix_len, input_ids.device
            )
        else:
            bsz = actual_seq_lengths_q.shape[0]
            requests = getattr(batch, "requests", None) if batch is not None else None
            if requests is not None:
                histories = [request.get_all_token_ids() for request in requests]
            else:
                histories = []
            histories = histories[:bsz] + [[]] * max(0, bsz - len(histories))
            image_token_id = config.image_token_id
            engram_pad_id = config.engram_pad_id
            prefix_input_ids = torch.tensor(
                [
                    _engram_decode_prefix_row(ids, prefix_len, image_token_id, engram_pad_id)
                    for ids in histories
                ],
                dtype=torch.long, device=input_ids.device)
    return prefix_input_ids, ngram_shift_mask, hash_input_ids, hash_select_indices


class AttnMetaData(nn.Module):
    def __init__(self, config, comm_manager, infer_config: InferenceConfig, is_dspark=False):
        super().__init__()
        self.config = config
        self.infer_config = infer_config
        self.comm_manager = comm_manager
        self.is_online = (
            infer_config.disagg_config.disaggregation_mode in ("PREFILL", "DECODE")
        )
        self.block_size = self.infer_config.scheduler_config.block_size
        self.next_n = self.infer_config.model_config.next_n
        self.slot_mapping_pad_value = -1
        self.position_ids_pad_value = 1
        self.platform_version = self.infer_config.model_config.platform_version

        # The draft model consumes what prefill CP hands over, so it never splits segments itself.
        self.cp_size = 1 if is_dspark else self.infer_config.parallel_config.cp_size
        self.is_dspark = is_dspark
        self.local_rank = int(os.getenv("LOCAL_RANK", "0"))
        self.rank_offset = int(os.getenv("RANK_OFFSET", "0"))
        self.global_rank = self.local_rank + self.rank_offset
        self.window_size = config.sliding_window
        # Compression ratios with a compressed cache, e.g. [2, 1] for C2A and C1A.
        self.cmp_ratios = [ratio for ratio in dict.fromkeys(config.compress_ratios) if ratio > 0]
        self.candidate_block_size = config.candidate_block_size
        # Only the source layers a QSLI consumer reads need the combined layout.
        self.qsli_ratios = {
            config.compress_ratios[layer] for layer in config.kv_source_layers
            if layer >= config.candidate_source_layer
        }
        self.enable_multi_streams = self.infer_config.model_config.custom_params.get("enable_multi_streams", False)
        self.low_latency_tp = bool(
            self.infer_config.model_config.custom_params.get("low_latency_tp", False)
        )
        self.use_mega_compressor = use_mega_compress_index_fusion(infer_config)
        self.use_mega_indexer = use_mega_compress_index_fusion(infer_config)
        self.metadata_stream = torch.npu.Stream() if self.enable_multi_streams else None
        self.shared_expert_stream = torch.npu.Stream() if self.enable_multi_streams else None
        self.moe_events = {}
        if self.enable_multi_streams:
            self.moe_events = {
                "shared_expert": [torch.npu.Event() for _ in range(2)],
                "shared_expert_internal": [torch.npu.Event()],
                "shared_pipeline": [torch.npu.Event()],
                "moe_gmm1": [torch.npu.Event()],
            }
        self.attention_events = {}
        if self.low_latency_tp:
            # Decoder layers execute serially, so every Attention instance can
            # reuse these event pools after its record/wait pairs complete.
            self.attention_events = {
                "separate_mla": [torch.npu.Event() for _ in range(6)],
                "compressor": [torch.npu.Event() for _ in range(3)],
                "indexer_weights": [torch.npu.Event() for _ in range(2)],
            }
        self.mm_quant_mode = (
            config.quant_config.mm_quant_mode
            if config.quant_config is not None
            else "w16a16"
        )
        self.update_kv_quant_settings()
        self.update_gmm_quant_mode()
        self.init_cache_dim()

    def update_kv_quant_settings(self):
        self.config.quant_config.set_quant_mode("li_cache_quant_mode", "unquant")

    def update_gmm_quant_mode(self):
        if self.platform_version == PlatformVersion.ASCEND_950 and \
            "w4" in self.config.quant_config.gmm_quant_mode and "mx" not in self.config.quant_config.gmm_quant_mode:
            self.config.quant_config.gmm_quant_mode = \
                self.config.quant_config.gmm_quant_mode.replace("float", "mxfloat")

    def init_cache_dim(self):
        self.cache_dim = get_kv_cache_dim(self.config.head_dim)
        self.cmp_cache_dim = get_kv_cache_dim(self.config.head_dim, is_compressed=True)

    def get_cmp_kv_dtype(self):
        return PACKED_KV_STORAGE_DTYPE

    def get_win_kv_cache_dtype(self):
        return PACKED_KV_COMPUTE_DTYPE

    def create_cache(self, block_num, dim, dtype, device):
        return torch.zeros((block_num, self.block_size, 1, dim), dtype=dtype, device=device)

    def create_state_cache(self, state_block_num, state_block_size, cache_dim, device):
        # RingCache layout: one block per request, kv and score state per row.
        return torch.zeros(
            (state_block_num, state_block_size, 2, cache_dim),
            dtype=torch.float32,
            device=device,
        )

    def get_state_block_size(self, ratio):
        """Mirror the block size of the RingCache state entry the model registers for this ratio."""
        return self.next_n + ratio

    def build_cp_tmp_block_table(self, batch_size, block_num_per_batch, device):
        block_ids = torch.arange(
            batch_size * block_num_per_batch,
            dtype=torch.int32,
            device=device,
        ).view(batch_size, block_num_per_batch)
        return block_ids + 1

    def verify_schedule_statecache(self, owned_request_num, schedule_block_table, ratio):
        state_key = f"c{ratio}a_cmp_state"
        if state_key not in schedule_block_table:
            raise KeyError(f"Missing scheduled state block table: {state_key}.")

        # RingCache holds one state block per request, and only the owner rank allocates it.
        block_ids = schedule_block_table[state_key]
        schedule_block_num = torch.unique(block_ids[block_ids != 0]).numel()
        if schedule_block_num != owned_request_num:
            raise ValueError(
                f"Invalid {state_key} block allocation for CP prefill decode cache update: "
                f"scheduled block num {int(schedule_block_num)} must be equal to "
                f"owned request num {owned_request_num}."
            )

    def build_cp_tmp_state_cache_by_layer(
        self,
        ratio,
        state_block_num,
        device,
    ):
        tmp_state_cache_by_layer = {}
        compress_ratios = self.config.compress_ratios
        for layer_idx in self.config.kv_source_layers:
            if compress_ratios[layer_idx] != ratio:
                continue
            tmp_state_cache_by_layer[layer_idx] = {
                "state_cache": self.create_state_cache(
                    state_block_num, self.get_state_block_size(ratio), self.config.head_dim, device),
            }
        return tmp_state_cache_by_layer

    def build_cp_prefill_tmp_cache(self, input_ids, attn_metadata):
        """Allocate full-length temporary compressed KV/state cache for CP prefill."""
        batch_size = attn_metadata["start_pos"].numel()
        # Requests are split independently, so each one is padded to its own segment length.
        padded_token_nums = [
            seg_len * self.cp_size * 2 for seg_len in attn_metadata["cp_metadata"]["segment_lens"]
        ]
        device = input_ids.device
        cmp_kv_dtype = self.get_cmp_kv_dtype()
        indexer_cache_dim = self.config.index_head_dim // MXFP4_VALUES_PER_BYTE
        indexer_cache_scale_dim = self.config.index_head_dim // MXFP4_SCALE_GROUP_SIZE

        # One cache per ratio: source layer groups run one after another on the main stream,
        # so a later group of the same ratio only overwrites rows its predecessors already consumed.
        tmp_cache = {}
        tmp_block_table = {}
        for ratio in self.cmp_ratios:
            # Every request gets the same number of blocks, sized for the longest one.
            cmp_block_num_per_batch = max(
                math.ceil(math.ceil(padded_token_num / ratio) / self.block_size)
                for padded_token_num in padded_token_nums
            )
            cmp_block_num = cmp_block_num_per_batch * batch_size + 1

            # Rows are quantized into a scratch buffer before they travel, so the gather moves
            # quantized bytes. Identity slots keep this rank's rows contiguous in the scratch.
            # Both segments emit the padded row count the compressor metadata uses, so size the
            # scratch by that same expression.
            segment_tokens = sum(attn_metadata["cp_metadata"]["segment_lens"])
            scratch_rows = 2 * min(segment_tokens, segment_tokens // ratio + batch_size)
            scratch_block_num = math.ceil(scratch_rows / self.block_size)

            ratio_cache = {
                "cmp_cache": self.create_cache(cmp_block_num, self.cmp_cache_dim, cmp_kv_dtype, device),
                "cmp_scratch": self.create_cache(
                    scratch_block_num, self.cmp_cache_dim, cmp_kv_dtype, device),
                "indexer_cache": self.create_cache(cmp_block_num, indexer_cache_dim, torch.uint8, device),
                "indexer_cache_scale": self.create_cache(
                    cmp_block_num, indexer_cache_scale_dim, torch.uint8, device),
                "indexer_scratch": self.create_cache(
                    scratch_block_num, indexer_cache_dim, torch.uint8, device),
                "indexer_scratch_scale": self.create_cache(
                    scratch_block_num, indexer_cache_scale_dim, torch.uint8, device),
            }
            tmp_block_table[f"c{ratio}a_cmp_kv"] = self.build_cp_tmp_block_table(
                batch_size, cmp_block_num_per_batch, device)

            if ratio in self.qsli_ratios:
                # QSLI reads the same rows in candidate-sized groups: one entry holds the K of
                # candidate_block_size positions followed by their scales.
                rows_per_block = (self.block_size * ratio) // self.candidate_block_size
                qsli_block_num_per_batch = max(
                    math.ceil(math.ceil(math.ceil(padded_token_num / ratio)
                                        / self.candidate_block_size) / rows_per_block)
                    for padded_token_num in padded_token_nums
                )
                ratio_cache["qsli_cache"] = torch.zeros(
                    (qsli_block_num_per_batch * batch_size + 1, rows_per_block, 1,
                     self.candidate_block_size * (indexer_cache_dim + indexer_cache_scale_dim)),
                    dtype=torch.uint8, device=device)
                # Where each request starts in either cache, so the repack can walk both.
                ratio_cache["qsli_layout"] = (
                    cmp_block_num_per_batch, qsli_block_num_per_batch, rows_per_block)
                tmp_block_table[f"c{ratio}a_qsli_combined_kv"] = self.build_cp_tmp_block_table(
                    batch_size, qsli_block_num_per_batch, device)

            if ratio > 1:
                # One RingCache state block per request, plus the null block.
                state_block_num = batch_size + 1
                ratio_cache["state_cache_by_layer"] = self.build_cp_tmp_state_cache_by_layer(
                    ratio, state_block_num, device)
                tmp_block_table[f"c{ratio}a_cmp_state"] = self.build_cp_tmp_block_table(batch_size, 1, device)

            tmp_cache[str(ratio)] = ratio_cache
            if (ratio > 1 and has_cp_decode_requests(attn_metadata["cp_metadata"])
                    and not attn_metadata["is_warm_up"]):
                self.verify_schedule_statecache(
                    attn_metadata["cp_metadata"]["owner_request_indices"].numel(),
                    attn_metadata["block_table"],
                    ratio,
                )

        attn_metadata["cp_metadata"]["tmp_block_table"] = tmp_block_table
        return tmp_cache

    def pad_tensor_tnd(self, ori_tensor, total_len, pad_value):
        new_tensor = torch.full((total_len,), pad_value, dtype=ori_tensor.dtype, device=ori_tensor.device)
        new_tensor[:len(ori_tensor)] = ori_tensor
        return new_tensor

    def generate_win_topk_ids(self, position_ids, topk=128, replay_start=None):
        """Generate causal sliding-window token indices for each query token.
        ``replay_start`` (optional, per-token) clamps the window lower bound from 0 to
        ``replay_start``, implementing SWA Bounded Replay for the CED tail. When None,
        the window is ``[max(0, p - topk + 1), p]``.
        """
        position_ids = position_ids.reshape(-1)
        offsets = torch.arange(
            topk,
            dtype=position_ids.dtype,
            device=position_ids.device,
        )
        if replay_start is None:
            valid_len = torch.clamp(position_ids + 1, max=topk)
        else:
            valid_len = torch.clamp(position_ids - replay_start.reshape(-1) + 1, max=topk)
        window_start = position_ids - valid_len + 1
        topk_ids = window_start.unsqueeze(1) + offsets.unsqueeze(0)
        valid_mask = offsets.unsqueeze(0) < valid_len.unsqueeze(1)
        return torch.where(valid_mask, topk_ids, torch.full_like(topk_ids, -1))

    def generate_compressed_position_ids(
        self,
        attn_metadata,
        ratio
    ):
        """
        TND padding format, put all pads values at the back.

        Padding example with batch_size 3, max_seq_len 3, kv_len [2, 3, 1], pad value 1
        TND padding format: [0, 1, 0, 1, 2, 0, 1, 1, 1]
        BNSD padding format: [0, 1, 1, 0, 1, 2, 0, 1, 1]
        """
        start_pos = attn_metadata["start_pos"] // ratio
        bsz = start_pos.shape[0]
        end_pos = (attn_metadata["start_pos"] + attn_metadata["seq_used_q"]) // ratio
        compressed_len = end_pos - start_pos
        offsets = torch.nn.functional.pad(torch.cumsum(compressed_len, dim=0, dtype=torch.int32), (1, 0))[:-1]
        expanded_starts = torch.repeat_interleave(start_pos, compressed_len)
        expanded_offsets = torch.repeat_interleave(offsets, compressed_len)
        flat_range = torch.arange(compressed_len.sum(), dtype=torch.int32, device="npu")
        compressed_ids = flat_range - expanded_offsets + expanded_starts
        max_len = min(attn_metadata["cu_seq_lens_q"][-1], attn_metadata["cu_seq_lens_q"][-1] // ratio + bsz)
        position_ids_cmp = self.pad_tensor_tnd(compressed_ids, max_len, self.position_ids_pad_value)
        return compressed_len, position_ids_cmp

    def generate_compressed_position_ids_bsnd(
        self,
        attn_metadata,
        ratio
    ):
        """
        Padding example with batch_size 3, max_seq_len 3, kv_len [2, 3, 1], pad value 1
        BNSD padding format: [0, 1, 1, 0, 1, 2, 0, 1, 1]
        """
        start_pos = attn_metadata["start_pos"] // ratio
        bsz = start_pos.shape[0]
        end_pos = (attn_metadata["start_pos"] + attn_metadata["seq_used_q"]) // ratio
        compressed_len = end_pos - start_pos
        seq_len = 1 + self.infer_config.model_config.next_n

        max_len = (seq_len + ratio - 1) // ratio
        idx = torch.arange(max_len, dtype=torch.int32, device="npu").expand(bsz, max_len)
        mask = idx < compressed_len.unsqueeze(1)
        idx = idx + start_pos.unsqueeze(1)
        position_ids_cmp = torch.where(mask, idx, self.position_ids_pad_value)
        return mask, position_ids_cmp

    def get_slot_mapping_from_block_table_bsnd(
        self,
        mask,
        position_ids_cmp,
        block_table
    ):
        bsz, seq_len = position_ids_cmp.shape
        row_indices = torch.arange(bsz, dtype=torch.int32, device="npu").view(-1, 1)
        # slot mapping without padding
        block_idx = position_ids_cmp // self.block_size
        block_offset = position_ids_cmp % self.block_size

        slot_mapping = block_table[row_indices, block_idx] * self.block_size + block_offset
        slot_mapping = slot_mapping.view(bsz, seq_len)
        return torch.where(mask, slot_mapping, self.slot_mapping_pad_value)

    def get_slot_mapping_from_block_table(
        self,
        q_len,
        position_ids,
        block_table
    ):
        bsz = q_len.shape[0]
        position_ids = position_ids.view(-1)
        row_indices = torch.repeat_interleave(torch.arange(bsz, dtype=q_len.dtype, device=q_len.device), q_len)
        # slot mapping without padding
        pad_length = position_ids.shape[0] - row_indices.shape[0]
        if pad_length > 0:
            indices = position_ids[:(-pad_length)]
        else:
            indices = position_ids
        slot_mapping = (
            block_table[row_indices, indices // self.block_size] * self.block_size
            + indices % self.block_size
        )
        return self.pad_tensor_tnd(
            slot_mapping.view(-1).to(torch.int32), position_ids.shape[0], self.slot_mapping_pad_value
            )

    def _decode_slots(self, positions, table, block_size, rows, valid, *, dtype=torch.long):
        """Mask padding before indexing so it cannot alias the final cache page."""
        if rows is None:
            # A uniform C2A batch reserves one extra slot per row at the TND tail.
            bsz = table.shape[0]
            positions = positions[:-bsz].view(bsz, -1)
        pages = positions // block_size
        in_bounds = (pages >= 0) & (pages < table.shape[1])
        pages = pages.clamp(0, table.shape[1] - 1)
        if rows is None:
            page_ids = table.gather(1, pages.long())
        else:
            in_bounds = in_bounds & valid
            page_ids = table[rows, pages]
        slots = page_ids.to(dtype) * block_size + positions % block_size
        slots = torch.where(in_bounds & (page_ids > 0), slots, self.slot_mapping_pad_value)
        if rows is None:
            return F.pad(slots.flatten(), (0, bsz), value=self.slot_mapping_pad_value)
        return slots

    def _prepare_zos_cmp_metadata(self, metadata):
        """Pack C2A rows at fixed decode capacity without reading the row count on the host."""
        starts = metadata["start_pos"]
        total_q = metadata["position_ids"].numel()
        bsz = starts.numel()
        width = total_q // bsz
        first = starts // 2
        if width % 2 == 0:
            # Each fixed-width decode row (including padding) produces width / 2
            # compressed positions regardless of its start parity. No row map is needed.
            offsets = torch.arange(width // 2, device=starts.device, dtype=starts.dtype)
            positions = (first[:, None] + offsets).flatten()
            positions = F.pad(positions, (0, bsz), value=self.position_ids_pad_value)
            row_map = (None, None)
        else:
            capacity = min(total_q, total_q // 2 + bsz)
            counts = (starts + metadata["seq_used_q"]) // 2 - first
            ends = counts.cumsum(0)
            flat = torch.arange(capacity, device=starts.device)
            rows = torch.bucketize(flat, ends, right=True)
            valid = rows < bsz
            rows = rows.clamp_max(bsz - 1)
            positions = (flat - (ends - counts)[rows] + first[rows]).int()
            positions = positions.masked_fill(~valid, self.position_ids_pad_value)
            row_map = (rows, valid)
        metadata["position_ids_c"] = {"2": positions * 2}
        metadata["slot_mapping"]["c2a_cmp_kv"] = self._decode_slots(
            positions, metadata["block_table"]["c2a_cmp_kv"], self.block_size, *row_map, dtype=torch.int32
        )
        return row_map

    def get_cmp_metadata(self, attn_metadata, is_prefill):
        attn_metadata['position_ids_c'] = {}
        # 1. position_ids
        position_ids_func = self.generate_compressed_position_ids
        mask, position_ids_cmp = position_ids_func(attn_metadata, 2)
        attn_metadata['position_ids_c'].update(
            {str(2): position_ids_cmp * 2}
        )
        # 2. block_table
        kv_block_table = attn_metadata["block_table"][f"c2a_cmp_kv"]

        slot_mapping_func = self.get_slot_mapping_from_block_table
        attn_metadata["slot_mapping"][f"c2a_cmp_kv"] = slot_mapping_func(
            mask,
            position_ids_cmp,
            kv_block_table,
        )

    def build_prefill_full_kv_metadata(self, input_ids, actual_seq_lengths_q, starts=None):
        actual_seq_lengths_q = actual_seq_lengths_q.view(-1)
        starts = starts.view(-1) if starts is not None else torch.zeros_like(actual_seq_lengths_q)
        ends = starts + actual_seq_lengths_q
        first_blocks = (starts - self.window_size + 1).clamp_min(0) // self.block_size
        last_blocks = (ends - 1) // self.block_size + 1
        block_nums = last_blocks - first_blocks
        full_block_num = int(block_nums.sum().item())
        max_block_num_per_batch = int(last_blocks.max().item()) if last_blocks.numel() > 0 else 0
        bsz = actual_seq_lengths_q.shape[0]

        full_block_table = torch.zeros(
            (bsz, max_block_num_per_batch),
            dtype=torch.int32,
            device=input_ids.device,
        )
        slot_mappings = []
        next_block_id = 1
        for batch_idx, (start, end, first, block_num) in enumerate(zip(
                starts.tolist(), ends.tolist(), first_blocks.tolist(), block_nums.tolist())):
            if block_num == 0:
                continue

            block_ids = torch.arange(
                next_block_id,
                next_block_id + block_num,
                dtype=torch.int32,
                device=input_ids.device,
            )
            full_block_table[batch_idx, first:first + block_num] = block_ids

            local_position_ids = torch.arange(
                start, end,
                dtype=torch.int64,
                device=input_ids.device,
            )
            block_indices = local_position_ids // self.block_size
            position_offsets = local_position_ids % self.block_size
            cur_slot_mapping = (
                block_ids[block_indices - first].to(position_offsets.dtype) * self.block_size + position_offsets
            )
            slot_mappings.append(cur_slot_mapping.to(torch.int64))
            next_block_id += block_num

        full_slot_mapping = torch.cat(slot_mappings, dim=0) if slot_mappings else torch.empty(
            (0,),
            dtype=torch.int64,
            device=input_ids.device,
        )

        # Temporary full-length Win KV cache used during prefill.
        full_kv_cache = torch.zeros(
            (
                full_block_num + 1,
                self.block_size,
                1,
                self.cache_dim,
            ),
            dtype=self.get_win_kv_cache_dtype(),
            device=input_ids.device,
        )
        return full_kv_cache, full_block_table, full_slot_mapping

    def build_prefix_cache_transfer_metadata(self, win_block_table, full_block_table, start_pos, input_ids):
        """Build valid source and destination indices for Prefix-to-Suffix copying."""
        source_indices = []
        destination_indices = []
        block_size = self.block_size
        tail_size = self.window_size - 1

        for row, prefix_len in enumerate(start_pos.view(-1).tolist()):
            tail_start = max(0, prefix_len - tail_size)
            if tail_start >= prefix_len:
                continue

            positions = torch.arange(
                tail_start,
                prefix_len,
                dtype=torch.int32,
                device=input_ids.device,
            )
            block_indices = positions.to(torch.long) // block_size
            offsets = positions % block_size
            source_blocks = win_block_table[row].gather(0, block_indices)
            destination_blocks = full_block_table[row].gather(0, block_indices)
            source_indices.append(source_blocks * block_size + offsets)
            destination_indices.append(destination_blocks * block_size + offsets)

        if source_indices:
            source_indices = torch.cat(source_indices, dim=0)
            destination_indices = torch.cat(destination_indices, dim=0)
        else:
            source_indices = torch.empty((0,), dtype=torch.int32, device=input_ids.device)
            destination_indices = torch.empty((0,), dtype=torch.int32, device=input_ids.device)

        return {
            "src_indices": source_indices,
            "dst_indices": destination_indices.reshape(-1, 1),
        }

    def build_suffix_win_reuse_mapping(
        self,
        win_block_table,
        start_pos,
        actual_seq_lengths_q,
        cu_seq_lens_q,
        input_ids,
    ):
        """Route the suffix final window into the prefix-owned physical pages."""
        slots = torch.full(
            (int(actual_seq_lengths_q.sum().item()),),
            -1,
            dtype=torch.long,
            device=input_ids.device,
        )
        reuse_enabled = torch.zeros(slots.shape, dtype=torch.bool, device=input_ids.device)
        block_size = self.block_size
        window_size = self.window_size

        for row, prefix_len in enumerate(start_pos.view(-1).tolist()):
            query_len = int(actual_seq_lengths_q[row].item())
            end_pos = prefix_len + query_len
            if prefix_len < window_size:
                continue
            tail_len = min(window_size, end_pos)
            tail_start = end_pos - tail_len
            source_start = prefix_len - tail_len
            source_first = source_start // block_size
            destination_first = tail_start // block_size
            destination_last = (end_pos - 1) // block_size
            destination_block_num = destination_last - destination_first + 1
            source_last = source_first + destination_block_num - 1
            if source_last >= win_block_table.shape[1]:
                raise ValueError(
                    "Prefix block table is too short for suffix tail reuse: "
                    f"source_last={source_last}, table_width={win_block_table.shape[1]}, row={row}"
                )

            positions = torch.arange(
                tail_start, end_pos, dtype=torch.long, device=input_ids.device
            )
            destination_block_indices = positions // block_size
            source_blocks = win_block_table[row, source_first:source_last + 1]
            if bool((source_blocks <= 0).any().item()):
                raise ValueError(
                    "Prefix block table has an unallocated page needed by suffix tail reuse: "
                    f"source=({source_first}, {source_last}), row={row}"
                )
            reuse_slots = (
                source_blocks[destination_block_indices - destination_first] * block_size
                + positions % block_size
            )
            packed_start = int(cu_seq_lens_q[row].item())
            packed_end = int(cu_seq_lens_q[row + 1].item())
            query_slots = torch.full(
                (query_len,), -1, dtype=torch.long, device=input_ids.device
            )
            query_slots[tail_start - prefix_len:] = reuse_slots
            slots[packed_start:packed_end] = query_slots
            reuse_enabled[packed_start:packed_end] = True

        return slots, reuse_enabled

    def build_attn_metadata(self, input_ids, position_ids, forward_metadata, batch):
        is_prefill = forward_metadata.is_prefill

        metadata_get = forward_metadata.get if hasattr(forward_metadata, "get") else \
            lambda key: getattr(forward_metadata, key)
        batch_stage = metadata_get("batch_stage") if is_prefill else BatchStage.DECODE

        zos_decode = not is_prefill and getattr(forward_metadata, "zos_active", False)
        actual_seq_lengths_q = metadata_get("actual_seq_lengths_q")
        actual_seq_lengths_cu_q = metadata_get("actual_seq_lengths_cu_q")
        bsz = actual_seq_lengths_q.shape[0]
        is_cp_prefill = is_prefill and self.cp_size > 1

        padded_lens = None
        if is_cp_prefill:
            padded_lens = [
                seg_len * self.cp_size * 2 for seg_len in self.get_cp_segment_lens(metadata_get("cp_metadata"))
            ]

        engram_prefix_ids, engram_shift_mask = None, None
        engram_input_ids, engram_select_indices = input_ids, None
        if not self.is_dspark:
            engram_prefix_ids, engram_shift_mask, engram_input_ids, engram_select_indices = build_engram_hash_inputs(
                self.config, input_ids, is_prefill,
                actual_seq_lengths_q, batch, padded_lens,
                decode_history=metadata_get("decode_history") if zos_decode else None,
            )

        if is_cp_prefill:
            # Rebuild the position ids of every request: real positions for its valid tokens,
            # then a constant for the CP padding that follows them.
            padded_position_ids = []
            for seq_len, padded_len in zip(actual_seq_lengths_q.tolist(), padded_lens):
                padded_position_ids.append(
                    torch.arange(seq_len, dtype=position_ids.dtype, device=position_ids.device))
                padded_position_ids.append(
                    torch.full((padded_len - seq_len,), self.position_ids_pad_value,
                               dtype=position_ids.dtype, device=position_ids.device))
            position_ids = torch.cat(padded_position_ids)
            actual_seq_lengths_q = torch.tensor(
                padded_lens, dtype=actual_seq_lengths_q.dtype, device=actual_seq_lengths_q.device)
            actual_seq_lengths_cu_q = actual_seq_lengths_q.cumsum(dim=0)

        cu_seq_lens_q = torch.cat(
            [torch.zeros_like(actual_seq_lengths_cu_q[:1]), actual_seq_lengths_cu_q],
            dim=0,
        )

        full_kv_cache, full_block_table, full_slot_mapping = None, None, None
        if is_prefill:
            if batch_stage == BatchStage.SUFFIX:
                start_pos = (metadata_get("actual_seq_lengths_kv") - actual_seq_lengths_q).to(torch.int32)
            else:
                start_pos = torch.zeros([bsz], device=input_ids.device, dtype=torch.int32)
            full_kv_cache, full_block_table, full_slot_mapping = self.build_prefill_full_kv_metadata(
                input_ids, actual_seq_lengths_q, start_pos)
        else:
            start_pos = metadata_get("kv_len") - self.infer_config.model_config.next_n
            if zos_decode:
                # Padded rows have kv_len=0 and must not produce negative RoPE indices.
                start_pos = start_pos.clamp_min(0)

        if not self.is_dspark:
            engram_metadata = {
                "prefix_input_ids": engram_prefix_ids,
                "shift_mask": engram_shift_mask,
                "actual_seq_lengths": actual_seq_lengths_q.to(
                    device=input_ids.device,
                    dtype=torch.int32,
                ),
                "hash_input_ids": engram_input_ids,
                "hash_select_indices": engram_select_indices,
            }
        else:
            engram_metadata = {}

        if is_cp_prefill:
            attn_metadata = {
                "is_prefill": is_prefill,
                "is_warm_up": forward_metadata.is_warm_up,
                "batch_size_per_rank": self.infer_config.scheduler_config.batch_size_per_dp_rank,
                "slot_mapping": metadata_get("slot_mapping"),
                "block_table": metadata_get("block_table"),
                "position_ids": position_ids, # padded
                "kv_len": metadata_get("actual_seq_lengths_q").to(torch.int32),
                "start_pos": start_pos.to(torch.int32),
                "actual_seq_q": actual_seq_lengths_q.to(torch.int32),
                "actual_seq_k": actual_seq_lengths_q.to(torch.int32),
                "cu_seq_lens_q": cu_seq_lens_q.to(torch.int32),
                "seq_used_q": metadata_get("actual_seq_lengths_q").to(torch.int32),
                "engram": engram_metadata,
                "kernel_metadata": {},
            }
        else:
            attn_metadata = {
                "is_prefill": is_prefill,
                "batch_size_per_rank": self.infer_config.scheduler_config.batch_size_per_dp_rank,
                "slot_mapping": metadata_get("slot_mapping"),
                "block_table": metadata_get("block_table"),
                "position_ids": position_ids,
                "kv_len": actual_seq_lengths_cu_q.to(torch.int32) if is_prefill else position_ids + 1,
                "start_pos": start_pos.to(torch.int32),
                "actual_seq_q": actual_seq_lengths_cu_q.to(torch.int32),
                "actual_seq_k": metadata_get("actual_seq_lengths_kv").to(torch.int32),
                "cu_seq_lens_q": cu_seq_lens_q.to(torch.int32),
                "seq_used_q": actual_seq_lengths_q.to(torch.int32),
                "engram":engram_metadata,
                "kernel_metadata": {},
            }
        # Prefill CP builds these per segment instead.
        if not is_cp_prefill:
            win_topk_ids = self.generate_win_topk_ids(
                position_ids, topk=self.window_size)
            attn_metadata["win_topk_ids"] = win_topk_ids
            attn_metadata["win_sparse_indices"] = win_topk_ids.unsqueeze(1).int()
            attn_metadata["win_topk_length"] = (win_topk_ids >= 0).sum(dim=-1, dtype=torch.int32).unsqueeze(1)
        # Offline ZOS packs a fixed query width per row, including padding.
        attn_metadata["max_seqlen_q"] = (
            position_ids.numel() // bsz if zos_decode else int(actual_seq_lengths_q.max().item())
        )
        c2_rows = None
        if not self.is_dspark:
            if zos_decode:
                c2_rows = self._prepare_zos_cmp_metadata(attn_metadata)
            else:
                self.get_cmp_metadata(attn_metadata, is_prefill)
        attn_metadata["shared_expert_stream"] = self.shared_expert_stream
        attn_metadata["metadata_stream"] = self.metadata_stream
        attn_metadata["moe_events"] = self.moe_events
        attn_metadata["attention_events"] = self.attention_events

        if is_prefill:
            if not self.is_dspark:
                attn_metadata["batch_stage"] = batch_stage
            attn_metadata["block_table"].update({"full_kv": full_block_table})
            attn_metadata["slot_mapping"].update({"full_kv": full_slot_mapping})
            attn_metadata["full_kv_cache"] = full_kv_cache
            if batch_stage == BatchStage.SUFFIX:
                attn_metadata["prefix_cache_transfer"] = self.build_prefix_cache_transfer_metadata(
                    attn_metadata["block_table"]["win_kv"],
                    full_block_table,
                    start_pos,
                    input_ids,
                )
                reuse_slots, reuse_enabled = self.build_suffix_win_reuse_mapping(
                    attn_metadata["block_table"]["win_kv"],
                    start_pos,
                    actual_seq_lengths_q,
                    cu_seq_lens_q,
                    input_ids,
                )
                attn_metadata["suffix_win_reuse_slots"] = reuse_slots
                original_win_slots = attn_metadata["slot_mapping"]["win_kv"]
                attn_metadata["slot_mapping"]["win_kv"] = torch.where(
                    reuse_enabled, reuse_slots, original_win_slots
                )
            if not is_cp_prefill and self.use_mega_compressor and actual_seq_lengths_q.numel() in (2, 3):
                offsets = cu_seq_lens_q.tolist()
                attn_metadata["mega_compressor_prefill_splits"] = {
                    r: (offsets, ((start_pos + actual_seq_lengths_q) // r - start_pos // r).tolist())
                    for r in self.cmp_ratios
                    if r > 1
                }

        if is_cp_prefill:
            attn_metadata = self.get_cp_metadata(
                input_ids,
                attn_metadata,
                metadata_get("cp_metadata"),
            )
            for zigzag_flag in ["prev", "next"]:
                seg_metadata = attn_metadata.get(zigzag_flag)
                if seg_metadata is None:
                    raise KeyError(f"Missing CP attention metadata for {zigzag_flag}.")
                self._add_compressed_seq_metadata(seg_metadata)
                self._add_cp_segment_topk_metadata(seg_metadata, input_ids.device)
        else:
            self._add_compressed_seq_metadata(attn_metadata)

        if not self.is_dspark:
            attn_metadata["indexer_slot_mapping"] = self._prepare_indexer_slot_mapping(
                attn_metadata, input_ids.device, c2_rows
            )
        attn_metadata["cache_slot_mapping"] = self._prepare_cache_slot_mapping(attn_metadata)
        if not is_cp_prefill:
            attn_metadata["cmp_topk_length_by_ratio"] = self._prepare_cmp_topk_lengths(
                attn_metadata, input_ids.device
            )
        return attn_metadata

    def build_ced_tail_metadata(self, attn_metadata):
        """Derive the decoder-half (CED) metadata for SWA Bounded Replay (non-CP).

        Queries are narrowed to the last ``sliding_window`` tokens of every request;
        the compressed (global) KV fields keep the full sequence length. The window
        KV is served by the persistent sliding-window cache (``win_kv``), so the
        temporary ``full_kv`` fields are dropped. ``kernel_metadata`` is left empty
        and must be regenerated by the caller.
        """
        cu = attn_metadata["cu_seq_lens_q"]  # [bsz+1] int32
        lens = (cu[1:] - cu[:-1]).long()
        tail_lens = lens.clamp(max=self.window_size)
        device = attn_metadata["position_ids"].device

        position_ids = self._ced_tail_global_position_ids(lens, tail_lens, device)
        replay_start = lens - tail_lens
        # Packed row indices of the tail tokens (used to slice hidden states and slots).
        tail_idx = torch.cat(
            [
                torch.arange(
                    cu[i] + lens[i] - tail_lens[i],
                    cu[i] + lens[i],
                    dtype=torch.long,
                    device=device,
                )
                for i in range(lens.numel())
            ],
            dim=0,
        )
        replay_start_per_token = torch.repeat_interleave(
            replay_start.to(device), tail_lens.to(device)
        )
        win_topk_ids = self.generate_win_topk_ids(
            position_ids, topk=self.window_size, replay_start=replay_start_per_token
        )

        tail = self._build_ced_tail_common(
            attn_metadata, lens, tail_lens, position_ids, win_topk_ids, device)
        tail["ced_tail_idx"] = tail_idx

        # The window cache is written with only the tail rows; slice its slot mapping.
        tail.pop("full_kv_cache", None)
        tail["block_table"] = {
            k: v for k, v in attn_metadata["block_table"].items() if k != "full_kv"
        }
        win_slots = attn_metadata["slot_mapping"]["win_kv"].reshape(-1)[tail_idx]
        valid_win = win_slots.long() >= self.block_size
        tail["slot_mapping"] = {
            k: (win_slots if k == "win_kv" else v)
            for k, v in attn_metadata["slot_mapping"].items() if k != "full_kv"
        }
        tail["cache_slot_mapping"] = {
            k: (win_slots.long().masked_fill(~valid_win, -1) if k == "win_kv" else v)
            for k, v in attn_metadata["cache_slot_mapping"].items() if k != "full_kv"
        }
        return tail

    def build_ced_tail_metadata_cp(self, attn_metadata):
        """CED decoder-half metadata for CP prefill (SWA Bounded Replay).

        The tail is gathered to every rank and replayed redundantly, so its window
        KV lives in a per-rank scratch buffer indexed by *local* tail positions,
        while the compressed KV keeps the full sequence from the CP temporary cache.
        RoPE uses the *global* tail positions. ``kernel_metadata`` is left empty and
        must be regenerated by the caller.
        """
        lens = attn_metadata["kv_len"].long()  # [bsz] full sequence lengths (CP keeps them here)
        tail_lens = lens.clamp(max=self.window_size)
        device = attn_metadata["position_ids"].device

        position_ids = self._ced_tail_global_position_ids(lens, tail_lens, device)
        # Local tail positions for the window cache and window indices.
        local_positions = torch.cat(
            [
                torch.arange(tail_lens[i], dtype=torch.long, device=device)
                for i in range(lens.numel())
            ],
            dim=0,
        )
        win_topk_ids = self.generate_win_topk_ids(local_positions, topk=self.window_size)

        tail = self._build_ced_tail_common(
            attn_metadata, lens, tail_lens, position_ids, win_topk_ids, device)

        # CP keeps compressed_seq_lens per segment, not on the top-level metadata;
        # rebuild them from the full-length actual_seq_k for the tail indexer.
        self._add_compressed_seq_metadata(tail)
        tail["tmp_block_table"] = attn_metadata["cp_metadata"]["tmp_block_table"]

        # Per-rank scratch window buffer indexed by local tail positions.
        tail_kv_cache, tail_block_table, tail_slot_mapping = self.build_prefill_full_kv_metadata(
            position_ids, tail_lens)
        tail["full_kv_cache"] = tail_kv_cache
        tail["block_table"] = {
            k: v for k, v in attn_metadata["block_table"].items() if k != "full_kv"
        }
        tail["block_table"]["full_kv"] = tail_block_table
        tail["slot_mapping"] = {
            k: v for k, v in attn_metadata["slot_mapping"].items() if k != "full_kv"
        }
        tail["slot_mapping"]["full_kv"] = tail_slot_mapping
        tail["cache_slot_mapping"] = {
            k: v for k, v in attn_metadata["cache_slot_mapping"].items() if k != "full_kv"
        }
        tail["cache_slot_mapping"]["full_kv"] = self._prepare_cache_slot_mapping(tail)["full_kv"]

        # Precompute the packed row/slot indices used to scatter the tail window into
        # the persistent decode cache, so the per-layer writer stays host-sync free.
        cp_metadata = attn_metadata["cp_metadata"]
        if has_cp_decode_requests(cp_metadata):
            owner = cp_metadata["owner_request_indices"].long()
            tl_owner = tail_lens[owner]
            offsets = torch.cumsum(tail_lens, dim=0) - tail_lens
            off_owner = offsets[owner]
            arange_all = torch.arange(int(tl_owner.sum()), device=device)
            owner_cum = torch.repeat_interleave(
                torch.cumsum(tl_owner, dim=0) - tl_owner, tl_owner)
            row_local = arange_all - owner_cum
            tail["ced_tail_decode_row_idx"] = (
                torch.repeat_interleave(off_owner, tl_owner) + row_local)
            tail["ced_tail_decode_slot_idx"] = (
                torch.repeat_interleave(owner * self.window_size, tl_owner) + row_local)
        else:
            tail["ced_tail_decode_row_idx"] = None
            tail["ced_tail_decode_slot_idx"] = None
        return tail

    def _ced_tail_global_position_ids(self, lens, tail_lens, device):
        """Global tail positions [seq_len - tail_len, seq_len) of every request, for RoPE."""
        return torch.cat(
            [
                torch.arange(lens[i] - tail_lens[i], lens[i], dtype=torch.long, device=device)
                for i in range(lens.numel())
            ],
            dim=0,
        )

    def _build_ced_tail_common(self, attn_metadata, lens, tail_lens, position_ids, win_topk_ids, device):
        """Fill the query-side tail metadata fields shared by the non-CP and CP variants."""
        bsz = lens.numel()
        # new cu_seq_lens_q for tailed seqs
        tail_cu = torch.cat(
            [
                torch.zeros(1, dtype=torch.int32, device=device),
                torch.cumsum(tail_lens, dim=0).to(torch.int32),
            ],
            dim=0,
        )
        tail = dict(attn_metadata)
        tail["is_ced_prefill_tail"] = True
        tail["position_ids"] = position_ids
        tail["kv_len"] = tail_cu
        tail["cu_seq_lens_q"] = tail_cu
        tail["actual_seq_q"] = tail_lens.to(torch.int32)
        tail["seq_used_q"] = tail_lens.to(torch.int32)
        tail["win_topk_ids"] = win_topk_ids
        tail["win_sparse_indices"] = win_topk_ids.unsqueeze(1).int()
        tail["win_topk_length"] = (win_topk_ids >= 0).sum(dim=-1, dtype=torch.int32).unsqueeze(1)
        tail["max_seqlen_q"] = int(tail_lens.max().item()) if bsz else 0
        tail["cmp_topk_length_by_ratio"] = self._prepare_cmp_topk_lengths(tail, device)
        tail["kernel_metadata"] = {}
        return tail

    def _prepare_indexer_slot_mapping(self, attn_metadata, device, c2_rows=None):
        """Build flattened int64 cache-write slots for Indexer cache updates."""
        indexer_slots = {
            key: slots.view(-1).to(device=device, dtype=torch.int64)
            for key, slots in attn_metadata["slot_mapping"].items()
            if key.startswith("c") and key.endswith("a_cmp_kv")
        }

        # QSLI stores one candidate-sized group of K values and scales in each
        # cache element.  Its cache manager therefore has a different block
        # size from the split QLI cache and needs slots based on compressed
        # positions rather than the ordinary token positions.
        keys = attn_metadata["slot_mapping"].keys()
        if self.use_mega_indexer:
            keys = dict.fromkeys((*keys, *attn_metadata["block_table"]))
        for key in keys:
            if not (key.startswith("c") and key.endswith("a_qsli_combined_kv")):
                continue
            if self.use_mega_indexer and key == "c1a_qsli_combined_kv":
                # Shared token-level slots: prefill write_prologue_k(storage_mode=1) splits 8 tokens/record.
                table = attn_metadata["block_table"][key]
                positions = attn_metadata["position_ids"].contiguous().view(-1).to(torch.int64)
                cu = attn_metadata["cu_seq_lens_q"].to(torch.int64)
                rows = torch.arange(positions.numel(), device=positions.device, dtype=torch.int64)
                requests = torch.bucketize(rows, cu[1:].contiguous(), right=True).clamp_max(table.shape[0] - 1)
                raw_pages = positions.clamp_min(0) // self.block_size
                pages = table[requests, raw_pages.clamp_max(table.shape[1] - 1)].to(torch.int64)
                slots = pages * self.block_size + positions.remainder(self.block_size)
                valid = ((indexer_slots["c1a_cmp_kv"] >= 0) & (rows < cu[-1]) & (positions >= 0)
                         & (raw_pages < table.shape[1]) & (pages >= 0))
                indexer_slots[key] = torch.where(valid, slots, self.slot_mapping_pad_value).to(torch.int64).contiguous()
                continue
            try:
                ratio = int(key[1:key.index("a_")])
            except (ValueError, IndexError):
                continue
            position_ids_cmp = attn_metadata.get("position_ids_c", {}).get(str(ratio))
            block_table = attn_metadata["block_table"].get(key)
            if position_ids_cmp is None or block_table is None:
                indexer_slots[key] = attn_metadata["slot_mapping"][key].view(-1).to(
                    device=device, dtype=torch.int64
                )
                continue

            combined_block_size = (
                self.block_size * ratio
            ) // int(getattr(self.config, "candidate_block_size", 8))
            if c2_rows is not None and ratio == 2:
                indexer_slots[key] = self._decode_slots(position_ids_cmp, block_table, combined_block_size, *c2_rows)
                continue

            start_pos = attn_metadata["start_pos"] // ratio
            end_pos = (attn_metadata["start_pos"] + attn_metadata["seq_used_q"]) // ratio
            compressed_len = (end_pos - start_pos).to(torch.int32)
            valid_token_count = int(compressed_len.sum().item())
            valid_positions = position_ids_cmp[:valid_token_count]
            row_indices = torch.repeat_interleave(
                torch.arange(
                    compressed_len.numel(), dtype=torch.int32, device=position_ids_cmp.device
                ),
                compressed_len,
            )
            block_indices = valid_positions // combined_block_size
            block_offsets = valid_positions % combined_block_size
            block_ids = block_table[row_indices, block_indices]
            slots = block_ids * combined_block_size + block_offsets
            indexer_slots[key] = self.pad_tensor_tnd(
                slots.to(torch.int64), position_ids_cmp.numel(), self.slot_mapping_pad_value
            ).to(device=device, dtype=torch.int64)

        return indexer_slots

    def _prepare_cache_slot_mapping(self, attn_metadata):
        """Normalize cache-write slots after window and CP metadata updates."""
        cache_slot_mapping = {}
        for key in ("win_kv", "full_kv"):
            slot_mapping = attn_metadata["slot_mapping"].get(key)
            if slot_mapping is None:
                continue
            slots = slot_mapping.reshape(-1).long()
            valid = slots >= self.block_size
            cache_slot_mapping[key] = slots.masked_fill(~valid, -1)
        return cache_slot_mapping

    def _add_cp_segment_topk_metadata(self, seg_metadata, device):
        """Build per-segment window indices and top-k lengths for the two CP attention calls."""
        # Kernel metadata is built per segment and reads the positions under this key.
        seg_metadata["position_ids"] = seg_metadata["position_ids_cur"]
        win_topk_ids = self.generate_win_topk_ids(seg_metadata["position_ids_cur"], topk=self.window_size)
        seg_metadata["win_sparse_indices"] = win_topk_ids.unsqueeze(1).int()
        seg_metadata["win_topk_length"] = (win_topk_ids >= 0).sum(dim=-1, dtype=torch.int32).unsqueeze(1)
        seg_metadata["cmp_topk_length_by_ratio"] = self._prepare_cmp_topk_lengths(seg_metadata, device)

    def _prepare_cmp_topk_lengths(self, attn_metadata, device):
        """Compute valid compressed top-k lengths for every query once per step."""
        positions = attn_metadata["position_ids"].reshape(-1).to(device=device)
        lengths = {"0": torch.zeros_like(attn_metadata["win_topk_length"])}
        for ratio in dict.fromkeys(self.config.compress_ratios):
            if ratio <= 0:
                continue
            valid_length = (positions + 1) // ratio
            lengths[str(ratio)] = (
                valid_length.clamp_max(self.config.index_topk)
                .to(torch.int32)
                .view(-1, 1)
            )
        return lengths

    def _add_compressed_seq_metadata(self, attn_metadata):
        actual_seq_k = attn_metadata["actual_seq_k"]
        compressed_seq_lens = {}
        compressed_seq_remainders = {}
        for ratio in dict.fromkeys(self.config.compress_ratios):
            if ratio < 1:
                continue
            ratio_key = f"{ratio}"
            compressed_seq_lens[ratio_key] = actual_seq_k // ratio
            compressed_seq_remainders[ratio_key] = actual_seq_k % ratio
        attn_metadata["compressed_seq_lens"] = compressed_seq_lens
        attn_metadata["compressed_seq_remainders"] = compressed_seq_remainders

    def gather_cp_rows(self, local_rows, cp_metadata):
        """All-gather one value per compressed row and restore the segment order."""
        return gather_cp_segments(
            local_rows.unsqueeze(-1), cp_metadata, self.comm_manager.get_group("cp_group")).squeeze(-1)

    def get_cp_segment_lens(self, cp_metadata):
        """Zigzag segment length of every request, as the framework computed it."""
        prev_cu = cp_metadata.actual_seq_q_prev
        return torch.diff(prev_cu, prepend=prev_cu.new_zeros(1)).tolist()

    def build_cp_slot_mapping(self, block_table, block_positions, valid_lens):
        """Slots for per-request blocks that keep their padding at the end of each block.

        CP pads inside every request, so the packed helper, which expects all padding at the end
        of the batch, does not apply here.
        """
        mappings = []
        for row, (positions, valid_len) in enumerate(zip(block_positions, valid_lens)):
            valid_positions = positions[:valid_len]
            slots = (
                block_table[row, valid_positions // self.block_size] * self.block_size
                + valid_positions % self.block_size
            ).to(torch.int32)
            mappings.append(self.pad_tensor_tnd(slots, positions.shape[0], self.slot_mapping_pad_value))
        return torch.cat(mappings, dim=0)

    def get_cp_metadata(self, input_ids, attn_metadata, cp_metadata):
        if self.is_online:
            raise NotImplementedError("Prefill CP is only implemented for offline inference.")
        attn_metadata_ori = attn_metadata
        # Process sequence with long padding

        batch_size = attn_metadata_ori["start_pos"].numel()
        kv_len = attn_metadata_ori["kv_len"]
        cp_input_dict = {}
        position_ids = attn_metadata_ori["position_ids"]
        cp_segment_num = self.cp_size * 2 # zigzag
        # Each request is split on its own, so segment lengths differ between requests.
        segment_lens = self.get_cp_segment_lens(cp_metadata)

        # Split list for hidden_states, position_ids and input_ids, request major:
        # all segments of request 0, then all segments of request 1, and so on.
        split_list_hidden = [seg_len for seg_len in segment_lens for _ in range(cp_segment_num)]
        cp_input_dict.update({"split_list": split_list_hidden})
        split_position_ids = list(position_ids.split(split_list_hidden, dim=-1))

        # generate zigzag gather index
        zigzag_idx = list(range(self.global_rank, self.global_rank + batch_size * cp_segment_num, cp_segment_num)) + \
                    list(range(cp_segment_num - self.global_rank - 1, batch_size * cp_segment_num, cp_segment_num))
        cp_input_dict.update({"zigzag_idx": zigzag_idx})

        reverse_index = torch.tensor(
            list(range(0, cp_segment_num, 2)) + list(range(cp_segment_num - 1, 0, -2)),
            device="npu",
        )
        cp_input_dict.update({"reverse_index": reverse_index})

        # Valid token count of every segment of every request, shaped [batch, cp_segment_num].
        seg_len_col = torch.tensor(segment_lens, dtype=torch.int32, device="npu").view(-1, 1)
        bounds = torch.arange(cp_segment_num + 1, dtype=torch.int32, device="npu").view(1, -1) * seg_len_col
        kv_len_col = kv_len.to(torch.int32).view(-1, 1)
        split_kv_len = torch.minimum(bounds[:, 1:], kv_len_col) - torch.minimum(bounds[:, :-1], kv_len_col)
        split_kv_len_list = split_kv_len.tolist()
        last_segment_idx = [sum(1 for n in row if n > 0) - 1 for row in split_kv_len_list]
        last_kv_len = [split_kv_len_list[b][last_segment_idx[b]] for b in range(batch_size)]
        last_segment_rank, last_segment_half = [], []
        for segment_idx in last_segment_idx:
            rank, half = self.get_zigzag_idx(segment_idx, cp_segment_num)
            last_segment_rank.append(rank)
            last_segment_half.append(half)
        cp_input_dict.update({
            "segment_lens": segment_lens,
            "batch_size": batch_size,
            # When a segment length is not a multiple of the ratio, later segments start mid group.
            "needs_remainder": any(
                seg_len % ratio for seg_len in segment_lens for ratio in self.cmp_ratios if ratio > 1),
            # Per request: the last segment with kv_len > 0, and the rank and local half it sits in.
            "last_segment_idx": last_segment_idx,
            "last_segment_half": last_segment_half,
            "last_segment_rank": last_segment_rank,
            "last_kv_len": last_kv_len,
            "decode_token_indices": cp_metadata.persistent_valid_indices,
            "owner_request_indices": cp_metadata.output_request_indices,
        })

        # Window handed to decode: the last window_size valid slots of every request, padded at the
        # tail with the null slot when a request holds fewer tokens than one window.
        win_kv_slot_mapping = attn_metadata["slot_mapping"]["win_kv"]
        last_win_slots, offset = [], 0
        for seq_len in kv_len.tolist():
            req_slots = win_kv_slot_mapping[offset:offset + seq_len]
            offset += seq_len
            if seq_len < self.window_size:
                req_slots = F.pad(
                    req_slots, (0, self.window_size - seq_len), value=self.slot_mapping_pad_value)
            last_win_slots.append(req_slots[-self.window_size:])
        cp_input_dict["slot_mapping_last_win"] = torch.cat(last_win_slots, dim=0)

        for ratio in self.cmp_ratios:
            block_table_key = f"c{ratio}a_cmp_kv"
            block_table = attn_metadata_ori["block_table"][block_table_key]
            need_blocks = max(
                math.ceil(math.ceil(seg_len * cp_segment_num / ratio) / self.block_size)
                for seg_len in segment_lens
            )
            pad_blocks = need_blocks - block_table.shape[-1]
            if pad_blocks > 0:
                attn_metadata_ori["block_table"][block_table_key] = F.pad(
                    block_table, (0, pad_blocks), value=0)

        attn_metadata["cp_metadata"] = cp_input_dict
        attn_metadata["prev"] = {}
        attn_metadata["next"] = {}
        attn_metadata["cp_metadata"]["cp_tmp_cache"] = self.build_cp_prefill_tmp_cache(
            input_ids,
            attn_metadata,
        )

        for zigzag_flag in ["prev", "next"]:
            segment_idx = self.global_rank if zigzag_flag == "prev" else 2 * self.cp_size - 1 - self.global_rank

            # This segment of every request, in the request major order the local tokens follow.
            flat_idx = [b * cp_segment_num + segment_idx for b in range(batch_size)]
            cur_segment_lens = [split_list_hidden[i] for i in flat_idx]
            cur_kv_len = [split_kv_len_list[b][segment_idx] for b in range(batch_size)]

            # Rows of this segment that hold a valid token, in the packed order the
            # compressor emits. Requests sit one segment length apart in the input.
            valid_rows, row_offset = [], 0
            for segment_len, kv_len_b in zip(cur_segment_lens, cur_kv_len):
                valid_rows.append(torch.arange(
                    row_offset, row_offset + kv_len_b, dtype=torch.long, device="npu"))
                row_offset += segment_len

            attn_metadata[zigzag_flag].update({
                "is_start": segment_idx == 0, # if current segment is the start
                "segment_idx": segment_idx,
                "cur_kv_len": cur_kv_len,
                "segment_lens": cur_segment_lens,
                "valid_rows": torch.cat(valid_rows, dim=0),
                "block_table": attn_metadata_ori["block_table"],
                "full_kv_cache": attn_metadata_ori["full_kv_cache"],
                "tmp_block_table": attn_metadata["cp_metadata"]["tmp_block_table"],
                "kernel_metadata": {}
            })
            attn_metadata[zigzag_flag].update({
                "position_ids_cur": torch.cat([split_position_ids[i] for i in flat_idx], dim=-1),
            })

            # Slots of the window that ends in the previous segment of the same request, followed
            # by the slots of the segment itself. Valid tokens sit at the front of each request
            # block, so the two are built together and split afterwards.
            if segment_idx == 0:
                kv_blocks = [split_position_ids[i] for i in flat_idx]
                block_valid_lens = cur_kv_len
            else:
                kv_blocks = [
                    torch.cat([split_position_ids[i - 1][-self.window_size:], split_position_ids[i]], dim=-1)
                    for i in flat_idx
                ]
                # A segment with valid tokens always follows a fully valid segment, so its whole
                # leading window is valid. A segment without them reads nothing and writes nothing.
                block_valid_lens = [
                    self.window_size + cur_kv_len[b] if cur_kv_len[b] > 0 else 0
                    for b in range(batch_size)
                ]
            block_slots = self.build_cp_slot_mapping(
                attn_metadata_ori["block_table"]["full_kv"], kv_blocks, block_valid_lens)
            pre_win_slots, seg_slots, offset = [], [], 0
            for cur_len in cur_segment_lens:
                if segment_idx > 0:
                    pre_win_slots.append(block_slots[offset:offset + self.window_size])
                    offset += self.window_size
                seg_slots.append(block_slots[offset:offset + cur_len])
                offset += cur_len

            # Both halves are sized per request by the framework.
            actual_seq_k = cp_metadata.kv_len_prev if zigzag_flag == "prev" else cp_metadata.kv_len_next
            actual_seq_q = (
                cp_metadata.actual_seq_q_prev if zigzag_flag == "prev" else cp_metadata.actual_seq_q_next)
            attn_metadata[zigzag_flag].update({
                "slot_mapping_seg": torch.cat(seg_slots, dim=0),
                "slot_mapping_pre_win": torch.cat(pre_win_slots, dim=0) if pre_win_slots else None,
                "actual_seq_k": actual_seq_k.to(torch.int32),
                "cu_seq_lens_q": F.pad(actual_seq_q.to(torch.int32), (1, 0)),
            })

        # metadata for compressor
        slot_mapping_cmp_dict = {}
        slot_mapping_cmp_for_decode_dict = {}

        for ratio in self.cmp_ratios:
            slot_mapping_cmp_list = []
            slot_mapping_cmp_for_decode_list = []
            cmp_request_ids_list = []

            for zigzag_flag in ["prev", "next"]:
                segment_idx = self.global_rank if zigzag_flag == "prev" else 2 * self.cp_size - 1 - self.global_rank

                # Calculate cu_seq_lens, seq_used_q, start_pos, cmp_position_ids, slot_mapping for compressor
                # The slot_mapping of all segments should be concatenated for epilog of the full compressed sequence
                res_dict = self.get_cmp_param(
                    segment_idx, attn_metadata_ori, segment_lens, split_kv_len_list)
                attn_metadata[zigzag_flag].update(res_dict)

                # One compressor call covers the whole batch, so all segments emit the same row
                # count; the rows a segment does not fill carry the -1 slot and are dropped.
                slot_mapping_cmp_list.append(attn_metadata[zigzag_flag]["slot_mapping_cmp"][f"{ratio}"])
                slot_mapping_cmp_for_decode_list.append(
                    attn_metadata[zigzag_flag]["slot_mapping_cmp_for_decode"][f"{ratio}"])
                cmp_request_ids_list.append(attn_metadata[zigzag_flag]["cmp_request_ids"][f"{ratio}"])

            # gather slot_mapping_cmp of all segments, and each of them has the same length
            cur_slot_mapping_cmp = torch.cat(slot_mapping_cmp_list, dim=0)
            cur_slot_mapping_cmp_for_decode = torch.cat(slot_mapping_cmp_for_decode_list, dim=0)
            all_slot_mapping_cmp_for_decode = self.gather_cp_rows(
                cur_slot_mapping_cmp_for_decode, cp_input_dict)
            # Every rank holds the mapping of all requests, but may only write its own.
            all_request_ids = self.gather_cp_rows(torch.cat(cmp_request_ids_list, dim=0), cp_input_dict)
            owned = torch.zeros([batch_size], dtype=torch.bool, device=all_request_ids.device)
            owner_request_indices = cp_metadata.output_request_indices
            if owner_request_indices is not None and owner_request_indices.numel() > 0:
                owned[owner_request_indices] = True
            keep = (all_request_ids >= 0) & owned[all_request_ids.clamp_min(0).long()]
            slot_mapping_cmp_for_decode_dict[f"{ratio}"] = torch.where(
                keep, all_slot_mapping_cmp_for_decode,
                torch.full_like(all_slot_mapping_cmp_for_decode, self.slot_mapping_pad_value))

            slot_mapping_cmp_dict[f"{ratio}"] = self.gather_cp_rows(cur_slot_mapping_cmp, cp_input_dict)
        attn_metadata["cp_metadata"].update({
            "slot_mapping_cmp": slot_mapping_cmp_dict,
            "slot_mapping_cmp_for_decode": slot_mapping_cmp_for_decode_dict,
        })
        return attn_metadata

    def get_cmp_param(
        self,
        segment_idx,
        attn_metadata,
        segment_lens,
        split_kv_len_list,
    ):
        batch_size = len(segment_lens)

        # cu_seq_lens, seq_used_q, start_pos and cmp_position_ids for compressor
        cu_seq_lens_dict = {}
        seq_used_q_dict = {}
        start_pos_dict = {}
        position_ids_cmp_for_rope_dict = {}
        slot_mapping_cmp_dict = {}
        slot_mapping_used_cmp_dict = {}
        request_ids_dict = {}
        remainder_dict = {}

        # Segment start in the coordinates of its own request.
        segment_starts = [segment_len * segment_idx for segment_len in segment_lens]
        cur_kv_len = torch.tensor(
            [split_kv_len_list[b][segment_idx] for b in range(batch_size)], dtype=torch.int32, device="npu")
        cur_segment_lens = torch.tensor(segment_lens, dtype=torch.int32, device="npu")
        for ratio in self.cmp_ratios:
            # The segment is fed as is; a group it starts inside is completed from the state cache.
            seq_used_q_dict[f"{ratio}"] = cur_kv_len
            cu_seq_lens = F.pad(cur_segment_lens.cumsum(dim=0).to(torch.int32), (1, 0))
            cu_seq_lens_dict[f"{ratio}"] = cu_seq_lens
            if ratio > 1:
                remainder_dict[f"{ratio}"] = self.get_remainder_param(
                    attn_metadata, ratio, segment_idx, segment_starts, split_kv_len_list)

            start_pos = torch.tensor(segment_starts, dtype=torch.int32, device="npu")
            start_pos_dict[f"{ratio}"] = start_pos

            # position_ids_cmp and slot_mapping for compressor rope and epilog, both in tnd padding format
            compressed_len, position_ids_cmp = self.generate_compressed_position_ids(
                {"start_pos": start_pos, "seq_used_q": cur_kv_len, "cu_seq_lens_q": cu_seq_lens}, ratio
            )
            block_table_tmp = attn_metadata["cp_metadata"]["tmp_block_table"][f"c{ratio}a_cmp_kv"]
            if has_cp_decode_requests(attn_metadata["cp_metadata"]):
                block_table_used = attn_metadata['block_table'][f'c{ratio}a_cmp_kv']
                # get_cp_metadata already widened the scheduled table to the temporary one.
                # Copy before the in-place all-reduce, otherwise the reduction would write
                # other owners' block ids into the scheduled block table.
                block_table_used = block_table_used[:, :block_table_tmp.shape[-1]].clone()
            else:
                block_table_used = torch.zeros_like(block_table_tmp)

            # Persistent blocks live on the owner rank only, so the owner's block table is
            # shared with every rank and each rank builds the mapping of its own segments.
            # The sum relies on the scheduler leaving the rows of requests a rank does not
            # own at zero, which is how it allocates the persistent caches.
            dist.all_reduce(
                block_table_used,
                group=self.comm_manager.get_group("cp_group"),
            )
            slot_mapping_used_cmp_dict[f"{ratio}"] = self.get_slot_mapping_from_block_table(
                compressed_len, position_ids_cmp, block_table_used)
            # Block ids of different owners are not comparable, so the request each row belongs
            # to travels with the mapping and selects the rows a rank may write.
            request_ids_dict[f"{ratio}"] = self.pad_tensor_tnd(
                torch.repeat_interleave(
                    torch.arange(batch_size, dtype=torch.int32, device="npu"),
                    compressed_len.to(torch.int64),
                ),
                position_ids_cmp.shape[0],
                self.slot_mapping_pad_value,
            )
            slot_mapping_cmp_dict[f"{ratio}"] = self.get_slot_mapping_from_block_table(
                compressed_len, position_ids_cmp, block_table_tmp)
            position_ids_cmp_for_rope_dict[f"{ratio}"] = position_ids_cmp * ratio

        res_dict = {
            "cu_seq_lens": cu_seq_lens_dict,
            "cmp_seq_used_q": seq_used_q_dict,
            "start_pos": start_pos_dict,
            "position_ids_cmp_for_rope": position_ids_cmp_for_rope_dict,
            "slot_mapping_cmp": slot_mapping_cmp_dict, # tnd padding
            "slot_mapping_cmp_for_decode": slot_mapping_used_cmp_dict,
            "cmp_request_ids": request_ids_dict, # the request every compressed row belongs to
            "remainder": remainder_dict, # None per ratio unless the segment starts inside a group
        }
        return res_dict

    def get_remainder_param(self, attn_metadata, ratio, segment_idx, segment_starts, split_kv_len_list):
        """Requests whose segment starts inside a compression group, and their state cache slots."""
        # A segment without valid tokens is skipped: writing it would overwrite the tail state.
        requests = [
            b for b, start in enumerate(segment_starts)
            if start % ratio and split_kv_len_list[b][segment_idx] > 0
        ]
        if not requests:
            return None
        state_block_table = attn_metadata["cp_metadata"]["tmp_block_table"][f"c{ratio}a_cmp_state"]
        device = state_block_table.device
        request_index = torch.tensor(requests, dtype=torch.long, device=device)
        # The RingCache row of a token is its own position taken modulo the block size.
        block_size = self.get_state_block_size(ratio)
        rows = torch.tensor(
            [(segment_starts[b] - 1) % block_size for b in requests], dtype=torch.long, device=device)
        return {
            "requests": request_index,
            "slots": state_block_table[:, 0].index_select(0, request_index).long() * block_size + rows,
        }

    def get_zigzag_idx(self, origin_idx, cp_segment_num):
        midpoint = cp_segment_num // 2 - 1
        if origin_idx <= midpoint:
            return origin_idx, "prev"
        else:
            return midpoint + 1 - (origin_idx - midpoint), "next"
