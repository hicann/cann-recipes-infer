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

"""ExecutionEngine for model inference."""

import logging
import os
from itertools import accumulate
from typing import Any, Dict, Optional, Set

import torch
import torch_npu

from executor.core.config import InferenceConfig, PlatformVersion
from executor.utils import get_default_group
from executor.utils.forward_metadata import (
    BatchStage, DecodeHistory, PrefillCPMetaData, set_forward_metadata, get_forward_metadata,
)
from executor.utils.profiler_context import ProfilerManager, ProfilerPhase
from executor.core.model_worker import DSparkWorker, ModelWorker, MTPWorker
from executor.core.mm_processor_registry import get_mm_processor
from executor.core.kv_cache import KVCacheManager, ModelCacheInfo, create_single_type_managers
from executor.core.kv_cache.cache_utils import allocate_cache_tensors, calculate_block_num, \
    prepare_block_tables, prepare_slot_mapping, validate_cache_info
from ..forward_data_info import Batch, MMEncodeBatch, Request
from .mm_embedding_store import MMEmbeddingStore
from .sampler import Sampler
from .zos_pipeline import ZosPipeline

torch.npu.config.allow_internal_format = True
logger = logging.getLogger(__name__)


class ExecutionEngine:

    def __init__(self, infer_config: InferenceConfig):
        """Initialize engine with configuration.

        Args:
            infer_config: Inference configuration.
        """
        self.infer_config = infer_config
        self.device = None
        self.tokenizer = None
        self.mm_processor = None
        self.eos_token_ids = set()
        self.hf_config = None
        self.hf_generation_config = None
        self.kvcache_manager = None
        self.mm_embedding_store = None
        self.enable_mm_encode = False
        self.comm_manager = None
        self.max_new_tokens = self.infer_config.scheduler_config.max_new_tokens
        self.input_truncated_len = self.infer_config.data_config.input_truncated_len
        self.temperature = self.infer_config.data_config.temperature
        self.block_size = self.infer_config.scheduler_config.block_size
        speculative_config = self.infer_config.speculative_config
        self.next_n = self.infer_config.model_config.next_n
        # PD roles hold only their own KV and do not need an offline draft-token buffer.
        self.is_online = (
            infer_config.disagg_config.disaggregation_mode in ("PREFILL", "DECODE")
        )
        self.enable_prefill_skip = infer_config.model_config.custom_params.get("enable_prefill_skip", False)
        if type(self.enable_prefill_skip) is not bool:
            raise ValueError("enable_prefill_skip must be a YAML boolean")
        if self.enable_prefill_skip and infer_config.model_config.model_name != "deepseek_v4_1":
            raise ValueError(
                "enable_prefill_skip currently only supports model_name='deepseek_v4_1'."
            )
        self.force_eplb = bool(infer_config.model_config.force_eplb)
        if self.enable_prefill_skip and self.is_online:
            raise ValueError("enable_prefill_skip only supports offline inference.")
        if (self.enable_prefill_skip and infer_config.parallel_config.attn_tp_size == 1
                and infer_config.parallel_config.moe_ep_size > 1 and not self.force_eplb):
            raise ValueError("enable_prefill_skip requires force_eplb=True for EP inference")
        if self.enable_prefill_skip:
            logger.warning("enable_prefill_skip enabled; results are for offline decode profiling only")
        if self.is_online:
            # no chunk so max_prefill_tokens is the max len of kv
            self.max_total_len = self.infer_config.scheduler_config.max_prefill_tokens + self.max_new_tokens
            if speculative_config.uses_method("dspark"):
                # The final decode step still verifies K tokens and writes the next K draft positions.
                self.max_total_len += 2 * self.next_n
        else:
            # Reserve extra KV cache for offline speculative decoding.
            self.max_total_len = self.input_truncated_len + self.max_new_tokens * (self.next_n + 1) + self.next_n
        self.block_table_max_len = int((self.max_total_len + self.block_size - 1) / self.block_size)
        self.exe_mode = self.infer_config.model_config.exe_mode

        # Distributed info
        self.local_rank = self.infer_config.parallel_config.local_rank
        self.global_rank = self.infer_config.parallel_config.global_rank
        self.world_size = self.infer_config.parallel_config.world_size
        self.enable_fused_decode = speculative_config.enable_drafter_fused_decode
        self.enable_af_step_mark = infer_config.model_config.custom_params.get(
            "enable_autofuse", False)
        self._init_device()

        # AFD configuration
        self.produces_results = True
        # Subclasses may disable draft creation before calling this initializer.
        self.enable_draft_worker = getattr(self, "enable_draft_worker", True)
        self.phase_leader_enabled = True
        self.logical_rank_size = None
        self.phase_source_offset = 0
        self.cpu_group_config = None

        # Initialize workers
        self.main_worker = ModelWorker(self.infer_config, self.device)
        self.draft_worker = None
        if self.next_n > 0 and self.enable_draft_worker:
            if speculative_config.method == MTPWorker.method:
                worker_cls = MTPWorker
            elif speculative_config.method == DSparkWorker.method:
                worker_cls = DSparkWorker
            else:
                raise ValueError(
                    f"Unsupported speculative method: {speculative_config.method!r}. "
                    f"Supported methods: {MTPWorker.method}, {DSparkWorker.method}."
                )
            self.draft_worker = worker_cls(
                self.infer_config,
                self.device,
            )

        self.zos = None
        if infer_config.scheduler_config.zos_enabled:
            if ZosPipeline.supported(self):
                self.zos = ZosPipeline(self)
                sampler = self.draft_worker.sampler if self.draft_worker else self.sampler
                sampler.cache_parameters = True
                sampler.parameter_upload = self.zos.transfer.upload
                logger.info("ZOS enabled for %s decode, mode=%s, AutoFuse=%s",
                            "fused DSpark" if self.draft_worker else "ordinary", self.exe_mode,
                            self.enable_af_step_mark)
            else:
                logger.warning("ZOS requires offline CP1 without AFD and either ordinary or fused DSpark decode. "
                               "Using synchronous execution.")

        # Profiling configuration
        self.enable_profiler = self.infer_config.model_config.enable_profiler
        self.output_path = os.path.join(os.getenv("WORK_DIR", "."), os.getenv("RES_PATH", ""))
        self.profiler = ProfilerManager(
                self.enable_profiler,
                self.output_path,
                self.infer_config.model_config.profiler_config,
            )

    def _init_device(self):
        """Initialize NPU device and the dist process group.

        CommManager is built later by ModelWorker.init(); model constructors
        register their own business communication groups after it is available.
        """
        logger.info("Set execution using npu index: %s, global: %s", self.local_rank, self.global_rank)
        self.device = torch.device("%s:%s" % ("npu", self.local_rank))
        torch.npu.set_device(self.device)

        if torch.npu.is_available() and self.world_size > 1:
            default_pg = get_default_group()
            if default_pg is None:
                pg_options = None
                if self.infer_config.model_config.platform_version.is_ascend_950():
                    device_name = PlatformVersion.get_device_name().upper()
                    if "950DT" in device_name:
                        pg_options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
                        pg_options.hccl_config = {"hccl_op_expansion_mode": 5}
                    elif "950PR" in device_name:
                        pg_options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
                        pg_options.hccl_config = {"hccl_op_expansion_mode": 6}
                torch.distributed.init_process_group(
                    backend="hccl",
                    world_size=self.world_size,
                    rank=self.global_rank,
                    pg_options=pg_options,
                )

        # Initialize sampler after device is set
        self.sampler = Sampler(self.device)

    def init(
        self,
        config_cls,
        main_model_cls,
        mtp_model_cls=None,
        draft_config_cls=None,
        *,
        draft_model_cls=None,
    ):
        """Bring the engine to ready: load the model (and draft model if any),
        build the comm_manager, set up tokenizer + KV cache.
        """
        if draft_model_cls is None:
            draft_model_cls = mtp_model_cls
        logger.info("Loading main model...")
        # Primary worker creates the process-wide comm_manager (sized from
        # hf_config); secondary workers (e.g. MTP) reuse it.
        self.main_worker.init(main_model_cls, config_cls)
        self.comm_manager = self.main_worker.comm_manager
        cache_info = self.main_worker.get_cache_info()

        if self.draft_worker is not None:
            speculative_method = self.draft_worker.method
            if draft_model_cls is not None:
                logger.info("Loading %s speculative model...", speculative_method)
                self.draft_worker.init(
                    draft_model_cls,
                    draft_config_cls or config_cls,
                    comm_manager=self.comm_manager,
                )
                cache_info_spec = self.draft_worker.get_cache_info()
                if cache_info and cache_info_spec:
                    # Support page attention
                    cache_info = cache_info.merge(cache_info_spec)
                self.draft_worker.configure_main_model(self.main_worker.model)
                self.draft_worker.share_weights_from_main_model(self.main_worker.model)
            else:
                model_name = self.infer_config.model_config.model_name
                raise ValueError(
                    f"speculative method {speculative_method!r} is enabled, but "
                    f"{model_name!r} does not provide its draft implementation"
                )

        self.hf_config = self.main_worker.hf_config
        self.hf_generation_config = self.main_worker.hf_generation_config
        self.tokenizer = self.hf_config.tokenizer
        self.mm_processor = get_mm_processor(
            self.infer_config.model_config.model_name,
            self.infer_config.model_config.model_path,
            self.tokenizer,
            input_truncated_len=None if self.is_online else self.input_truncated_len,
        )
        self.enable_mm_encode = (
            self.mm_processor is not None
            and self.infer_config.disagg_config.disaggregation_mode != "DECODE"
        )
        if self.enable_mm_encode:
            self.mm_embedding_store = MMEmbeddingStore()
        self.eos_token_ids = self._collect_eos_token_ids()

        # Initialize KV cache
        if cache_info is not None:
            # Support page attention management
            logging.info("Initializing KV cache with PageAttention management.")
            self._init_cache_manager(cache_info)
        else:
            # Not support page attention
            self.main_worker.init_kvcache()
            if self.draft_worker is not None:
                self.draft_worker.init_kvcache()

    @staticmethod
    def _normalize_eos_token_ids(eos_token_id: Any) -> Set[int]:
        if eos_token_id is None:
            return set()
        if isinstance(eos_token_id, int):
            return {eos_token_id}
        if isinstance(eos_token_id, list):
            return {int(token_id) for token_id in eos_token_id}
        raise TypeError(f"Unsupported eos_token_id type: {type(eos_token_id)}")

    def _collect_eos_token_ids(self) -> Set[int]:
        """Collect all token ids that should stop generation.

        HF configs may define multiple generation stop ids while tokenizer.eos_token_id
        usually represents only the tokenizer's default EOS token. Keep the tokenizer
        object unchanged and maintain the runtime stop set in the engine.
        """
        hf_config_eos = self._normalize_eos_token_ids(getattr(self.hf_config, "eos_token_id", None))
        generation_config_eos = self._normalize_eos_token_ids(
            getattr(self.hf_generation_config, "eos_token_id", None)
        )
        tokenizer_eos = self._normalize_eos_token_ids(getattr(self.tokenizer, "eos_token_id", None))
        return hf_config_eos | generation_config_eos | tokenizer_eos

    def _init_cache_manager(self, cache_info: ModelCacheInfo):
        validate_cache_info(cache_info)
        # Mamba entries carry their own next_n, so check the model agrees with the
        # speculation depth the engine was configured with. CP is rejected up front
        # because a recurrent state has no defined split and merge across CP ranks.
        cp_size = self.infer_config.parallel_config.cp_size
        for layer_info in cache_info.layer_infos:
            for cache in layer_info.caches:
                if not cache.needs_block or cache.attn_type != "Mamba":
                    continue
                if cp_size > 1:
                    raise NotImplementedError(
                        "Context parallel does not support Mamba state cache yet: "
                        f"cache {cache.cache_name} in layer {layer_info.layer_idx}, cp_size={cp_size}."
                    )
                if cache.next_n != self.next_n:
                    raise ValueError(
                        f"cache {cache.cache_name} in layer {layer_info.layer_idx} declares "
                        f"next_n={cache.next_n}, but the engine is configured with "
                        f"next_n={self.next_n}."
                    )
        # Offload models may still need model-owned HBM workspace, for example
        # selected KV buffers. Reserve that budget before sizing framework KV
        # blocks, then initialize the workspace after KV cache tensors exist.
        offload_workspace_npu_bytes = self._get_offload_workspace_npu_bytes()
        block_num_by_type = calculate_block_num(
            infer_config=self.infer_config,
            cache_info=cache_info,
            offline_max_len=self.max_total_len if not self.is_online else None,
            tp_group=self.comm_manager.get_group("attn_tp_group"),
            extra_reserved_memory_bytes=offload_workspace_npu_bytes,
        )
        allocate_cache_tensors(
            device=self.device,
            cache_info=cache_info,
            block_num_by_type=block_num_by_type,
        )

        single_type_managers = create_single_type_managers(
            cache_info=cache_info,
            block_num_by_type=block_num_by_type,
            max_model_len=self.max_total_len,
        )
        self.kvcache_manager = KVCacheManager(
            max_model_len=self.max_total_len,
            single_type_managers=single_type_managers,
            cache_info=cache_info,
        )
        if self.draft_worker is not None:
            self.draft_worker.kvcache_manager = self.kvcache_manager
        self._init_offload_workspace()

    def _get_offload_workspace_npu_bytes(self) -> int:
        memory_infos = [self.main_worker.get_offload_workspace_memory_info()]
        if self.draft_worker is not None:
            memory_infos.append(
                self.draft_worker.get_offload_workspace_memory_info()
            )

        total_npu_bytes = 0
        for memory_info in memory_infos:
            if memory_info is None:
                continue
            total_npu_bytes += memory_info.npu_bytes
            for item in memory_info.items:
                logger.info(
                    "Offload workspace memory: name=%s location=%s bytes=%s",
                    item.name,
                    item.location,
                    item.bytes,
                )
        if total_npu_bytes > 0:
            logger.info("Reserve offload workspace NPU memory: %s bytes", total_npu_bytes)
        return total_npu_bytes

    def _init_offload_workspace(self):
        self.main_worker.init_offload_workspace()
        if self.draft_worker is not None:
            self.draft_worker.init_offload_workspace()

    @property
    def model(self):
        """Get the main model."""
        return self.main_worker.model if self.main_worker else None

    @property
    def draft_model(self):
        """Get the configured speculative draft model."""
        return self.draft_worker.model if self.draft_worker else None

    @property
    def mtp_model(self):
        """Compatibility alias for callers of the former MTP-only engine API."""
        return self.draft_model

    def _build_model_inputs(
        self,
        input_ids: torch.Tensor,
        is_prefill: bool,
        seq_lens: torch.Tensor = None,
        batch: Batch = None,
        request_offset: int = 0,
        *,
        host_positions: Optional[list[int]] = None,
        host_to_device=None,
        table_cache=None,
        decode_history: Optional[DecodeHistory] = None,
    ):
        """Build model inputs and set forward metadata."""
        attention_mask = getattr(self, "_attention_mask", None) if decode_history is not None else None
        if attention_mask is None:
            attention_mask = ~torch.tril(torch.ones((2048, 2048), dtype=torch.bool, device=self.device))
            if decode_history is not None:
                self._attention_mask = attention_mask
        prompt_tokens = int(seq_lens.sum().item()) if is_prefill and seq_lens is not None else 0
        cp_metadata = None
        layout = None

        if is_prefill:
            batch_stage = batch.batch_stage if batch is not None else BatchStage.PREFILL
            prefill_ranges = (
                [request.get_prefill_range() for request in batch.requests]
                if batch is not None
                else [(0, int(seq_len)) for seq_len in seq_lens.tolist()]
            )
            position_ids = torch.cat(
                [torch.arange(start, end, dtype=torch.int64, device=self.device)
                 for start, end in prefill_ranges]
            )
            actual_seq_lengths_kv = torch.tensor(
                [end for _, end in prefill_ranges], dtype=torch.int64, device=self.device
            )
            actual_seq_lengths_q = actual_seq_lengths_kv.clone()
            if batch_stage == BatchStage.SUFFIX:
                actual_seq_lengths_q = seq_lens.to(self.device)
            actual_seq_lengths_cu_kv = actual_seq_lengths_kv.cumsum(0)
            actual_seq_lengths_cu_q = actual_seq_lengths_q.cumsum(0)
            actual_seq_lengths_cu_list_kv = None
            actual_seq_lengths_cu_list_q = None
            kv_len_list = []
            cache_seq_len = self.input_truncated_len + self.max_new_tokens
            for req_idx, (start_pos, end_pos) in enumerate(prefill_ranges):
                request = batch.requests[req_idx] if batch is not None else None
                slot_idx = (
                    request.legacy_cache_slot
                    if request is not None and request.legacy_cache_slot >= 0
                    else request_offset + req_idx
                )
                start = slot_idx * cache_seq_len
                kv_len_list.append(
                    torch.arange(start + start_pos, start + end_pos, dtype=torch.int64, device=self.device)
                )
            kv_len = torch.cat(kv_len_list) if kv_len_list else torch.empty(0, dtype=torch.long, device=self.device)
        else:
            worker = self.draft_worker
            draft_inputs = worker.get_main_model_inputs(input_ids, batch) if worker else None
            if draft_inputs is not None:
                input_ids, kv_len, position_ids, seq_len = draft_inputs
                # Pad to batch_size_per_dp_rank. kv_len is [actual_bs];
                # input_ids / position_ids are [actual_bs * seq_len].
                # _pad_batch works on dim-0, so only kv_len can use it directly;
                # the others need a seq_len multiplier.
                actual_bs = kv_len.shape[0]
                target_bs = self.infer_config.scheduler_config.batch_size_per_dp_rank
                if actual_bs < target_bs:
                    pad_bs = target_bs - actual_bs
                    pad_tokens = pad_bs * seq_len
                    input_ids = torch.cat([
                        input_ids,
                        torch.zeros(pad_tokens, dtype=input_ids.dtype, device=input_ids.device),
                    ])
                    position_ids = torch.cat([
                        position_ids,
                        torch.zeros(pad_tokens, dtype=position_ids.dtype, device=position_ids.device),
                    ])
                kv_len = self._pad_batch(kv_len)
                batch_size = kv_len.shape[0]
            else:
                input_ids = self._pad_batch(input_ids)
                if host_positions is None:
                    kv_len = self._pad_batch(get_forward_metadata().kv_len.to(self.device) + 1)
                else:
                    kv_len = host_to_device(torch.tensor(host_positions, dtype=torch.long))
                position_ids = kv_len.clone()
                batch_size, seq_len = input_ids.shape[0], 1
            actual_seq_lengths_kv = kv_len + 1
            if decode_history is not None and worker is not None:
                layout = self.zos.query_layout(batch_size, seq_len)
                actual_seq_lengths_q = layout.lengths
                actual_seq_lengths_cu_q = layout.cumulative
            else:
                actual_seq_lengths_q = torch.full((batch_size,), seq_len, dtype=torch.long, device=self.device)
                actual_seq_lengths_cu_q = actual_seq_lengths_q.cumsum(0)
            actual_seq_lengths_cu_kv = actual_seq_lengths_kv.cumsum(0)
            actual_seq_lengths_cu_list_kv = None
            actual_seq_lengths_cu_list_q = None
            actual_seq_lengths_list_kv = None
            actual_seq_lengths_list_q = None
            # npugraph_ex special handling
            if self.exe_mode == "npugraph_ex":
                if decode_history is not None:
                    # Device-dependent speculative KV lengths stay on device.
                    actual_seq_lengths_list_q = [seq_len] * batch_size
                    actual_seq_lengths_cu_list_q = list(accumulate(actual_seq_lengths_list_q))
                    if host_positions is not None:
                        actual_seq_lengths_list_kv = [pos + 1 for pos in host_positions]
                        actual_seq_lengths_cu_list_kv = list(accumulate(actual_seq_lengths_list_kv))
                else:
                    actual_seq_lengths_cu_list_kv = actual_seq_lengths_cu_kv.detach().cpu().numpy().tolist()
                    actual_seq_lengths_cu_list_q = actual_seq_lengths_cu_q.detach().cpu().numpy().tolist()
                    actual_seq_lengths_list_kv = actual_seq_lengths_kv.detach().cpu().numpy().tolist()
                    actual_seq_lengths_list_q = actual_seq_lengths_q.detach().cpu().numpy().tolist()
        if self.kvcache_manager:
            # Get block_table and slot_mapping
            batch_size = actual_seq_lengths_cu_q.shape[0]
            block_table_max_lens = self.kvcache_manager.get_block_table_max_lens(self.max_total_len)
            block_tables = prepare_block_tables(batch.requests if batch else None, self.kvcache_manager,
                                                block_table_max_lens, device=self.device, batch_size=batch_size,
                                                is_prefill=is_prefill, host_to_device=host_to_device,
                                                table_cache=table_cache, layout=layout)
            slot_mapping = prepare_slot_mapping(
                position_ids,
                actual_seq_lengths_cu_q,
                self.kvcache_manager,
                block_tables,
                layout=layout,
            )
        else:
            block_tables = None
            slot_mapping = None
        if is_prefill and self.infer_config.parallel_config.cp_size > 1:
            input_ids, position_ids, cp_metadata = self._apply_prefill_cp(
                input_ids=input_ids,
                position_ids=position_ids,
                actual_seq_lengths_kv=actual_seq_lengths_kv,
                block_table=block_tables,
                slot_mapping=slot_mapping,
                batch=batch,
            )
        set_forward_metadata(
            is_prefill=is_prefill,
            kv_len=kv_len,
            actual_seq_lengths_kv=actual_seq_lengths_kv,
            actual_seq_lengths_q=actual_seq_lengths_q,
            actual_seq_lengths_cu_kv=actual_seq_lengths_cu_kv,
            actual_seq_lengths_cu_q=actual_seq_lengths_cu_q,
            actual_seq_lengths_cu_list_kv=actual_seq_lengths_cu_list_kv if not is_prefill else None,
            actual_seq_lengths_cu_list_q=actual_seq_lengths_cu_list_q if not is_prefill else None,
            actual_seq_lengths_list_kv=actual_seq_lengths_list_kv if not is_prefill else None,
            actual_seq_lengths_list_q=actual_seq_lengths_list_q if not is_prefill else None,
            attention_mask=attention_mask,
            prompt_tokens=prompt_tokens,
            block_table=block_tables,
            slot_mapping=slot_mapping,
            cp_metadata=cp_metadata,
            zos_active=decode_history is not None,
            decode_history=decode_history,
            batch_stage=batch_stage if is_prefill else BatchStage.DECODE,
        )
        model_inputs = {
            "input_ids": input_ids.contiguous(),
            "position_ids": position_ids,
            "forward_metadata": get_forward_metadata(),
            "batch": batch,
        }
        if is_prefill and not self.kvcache_manager:
            model_inputs.update({
                "request_offset": request_offset,
            })
        return model_inputs

    def _prepare_stage_visual_embeddings(self, batch: Batch) -> Optional[torch.Tensor]:
        if self.mm_embedding_store is None or batch.is_dummy:
            return None

        request_ids = [request.request_id for request in batch.requests]
        if batch.batch_stage == BatchStage.PREFILL and not batch.is_prefix_cache_build:
            return self.mm_embedding_store.pop_many(request_ids)

        embeddings = self.mm_embedding_store.get_many(request_ids)
        stage_embeddings = []
        for request, embedding in zip(batch.requests, embeddings):
            start, end = request.get_prefill_range()
            input_ids = request.input_ids.reshape(-1)
            image_mask = input_ids == self.hf_config.image_token_id
            stage_image_mask = image_mask[start:end]
            if not stage_image_mask.any():
                continue
            image_ordinals = image_mask.long().cumsum(0) - 1
            stage_ordinals = image_ordinals[start:end][stage_image_mask]
            stage_embeddings.append(
                embedding.index_select(0, stage_ordinals.to(embedding.device))
            )

        if batch.batch_stage == BatchStage.SUFFIX:
            self.mm_embedding_store.pop_many(request_ids)

        if not stage_embeddings:
            return None
        return stage_embeddings[0] if len(stage_embeddings) == 1 else torch.cat(stage_embeddings, dim=0)

    def _apply_prefill_cp(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        actual_seq_lengths_kv: torch.Tensor,
        block_table: Optional[Dict[str, torch.Tensor]],
        slot_mapping: Optional[Dict[str, torch.Tensor]],
        batch: Optional[Batch] = None,
    ):
        """Pad packed prefill TND input and slice it in PCP head-tail style."""
        parallel_config = self.infer_config.parallel_config
        cp_size = parallel_config.cp_size
        if self.exe_mode not in ["eager", "ge_graph", "npugraph_ex"]:
            raise ValueError(f"Prefill CP does not support exe_mode={self.exe_mode}.")
        if self.world_size != cp_size:
            raise ValueError(
                f"Prefill CP currently follows the legacy constraint world_size == cp_size, "
                f"got world_size={self.world_size}, cp_size={cp_size}."
            )
        if parallel_config.attn_tp_size != 1:
            raise ValueError(
                f"Phase1 prefill CP does not support attn_tp_size={parallel_config.attn_tp_size}."
            )

        actual_seq_lengths_kv = actual_seq_lengths_kv.to(self.device)
        batch_size = actual_seq_lengths_kv.numel()
        if batch_size == 0:
            raise ValueError("Prefill CP requires at least one local request per rank in Phase1.")

        # If a model has a minimum CP segment length requirement, define it as
        # a model-side cp_segment_min_len attribute.
        cp_segment_min_len = getattr(self.main_worker.model, "cp_segment_min_len", None)
        if cp_segment_min_len is not None:
            cp_segment_min_len = int(cp_segment_min_len)
            if cp_segment_min_len <= 0:
                raise ValueError(f"cp_segment_min_len must be positive, got {cp_segment_min_len}.")

        cp_segment_num = cp_size * 2
        cp_rank = self.global_rank % cp_size
        seq_lens = [int(seq_len) for seq_len in actual_seq_lengths_kv.detach().cpu().tolist()]
        starts = [0]
        padded_starts = [0]
        padded_seq_lens = []
        padded_input_ids = []
        padded_position_ids = []
        for seq_len in seq_lens:
            starts.append(starts[-1] + seq_len)
            segment_len = (seq_len + cp_segment_num - 1) // cp_segment_num
            if cp_segment_min_len is not None:
                segment_len = max(segment_len, cp_segment_min_len)
            padded_seq_len = segment_len * cp_segment_num
            padded_seq_lens.append(padded_seq_len)
            padded_starts.append(padded_starts[-1] + padded_seq_len)
        compute_slot_mapping = {} if slot_mapping is not None else None
        full_block_table_len = max(
            (padded_seq_len + self.block_size - 1) // self.block_size
            for padded_seq_len in padded_seq_lens
        )
        if slot_mapping is not None:
            compute_cache_len = full_block_table_len * self.block_size
            for cache_type in slot_mapping:
                mapping_list = []
                for req_idx, padded_seq_len in enumerate(padded_seq_lens):
                    start = req_idx * compute_cache_len
                    mapping_list.append(
                        torch.arange(
                            start,
                            start + padded_seq_len,
                            dtype=slot_mapping[cache_type].dtype,
                            device=self.device,
                        )
                    )
                compute_slot_mapping[cache_type] = (
                    torch.cat(mapping_list) if mapping_list else slot_mapping[cache_type].new_empty(0)
                )

        for seq_len, padded_seq_len, seq_start in zip(seq_lens, padded_seq_lens, starts[:-1]):
            real_ids = input_ids[seq_start:seq_start + seq_len]
            pad_len = padded_seq_len - seq_len
            if pad_len > 0:
                real_ids = torch.cat([
                    real_ids,
                    torch.zeros(pad_len, dtype=input_ids.dtype, device=input_ids.device),
                ])
            padded_input_ids.append(real_ids)
            padded_position_ids.append(
                torch.arange(padded_seq_len, dtype=position_ids.dtype, device=position_ids.device)
            )

        input_ids = torch.cat(padded_input_ids) if padded_input_ids else input_ids.new_empty(0)
        position_ids = torch.cat(padded_position_ids) if padded_position_ids else position_ids.new_empty(0)

        if block_table is not None:
            block_table_for_compute = {
                cache_type: torch.arange(
                    0,
                    len(seq_lens) * full_block_table_len,
                    dtype=table.dtype,
                    device=self.device,
                ).reshape(len(seq_lens), full_block_table_len)
                for cache_type, table in block_table.items()
            }
        else:
            block_table_for_compute = None

        prev_lens = []
        next_lens = []
        kv_len_prev = []
        kv_len_next = []
        global_valid_indices_list = []

        def get_rank_local_indices(rank):
            # Zigzag CP assigns each rank one head segment and one mirrored
            # tail segment from every padded request.
            rank_prev_indices = []
            rank_next_indices = []
            for padded_seq_start, padded_seq_len in zip(padded_starts[:-1], padded_seq_lens):
                segment_len = padded_seq_len // cp_segment_num if padded_seq_len > 0 else 0
                prev_start = rank * segment_len
                next_segment = cp_segment_num - rank - 1
                next_start = next_segment * segment_len
                rank_prev_indices.extend(
                    range(padded_seq_start + prev_start, padded_seq_start + prev_start + segment_len)
                )
                rank_next_indices.extend(
                    range(padded_seq_start + next_start, padded_seq_start + next_start + segment_len)
                )
            return rank_prev_indices, rank_next_indices

        for seq_len, padded_seq_len, padded_seq_start in zip(seq_lens, padded_seq_lens, padded_starts[:-1]):
            segment_len = padded_seq_len // cp_segment_num if padded_seq_len > 0 else 0

            prev_lens.append(segment_len)
            next_lens.append(segment_len)

            kv_len_prev.append((cp_rank + 1) * segment_len)
            kv_len_next.append((cp_segment_num - cp_rank) * segment_len)

            global_valid_indices_list.extend(range(padded_seq_start, padded_seq_start + seq_len))

        local_owner_valid_indices = []
        owner_request_indices = []
        local_owner_valid_padded = []
        requests = batch.requests if batch is not None else []
        for req_idx in range(batch_size):
            request_cp_rank = requests[req_idx].cp_rank if req_idx < len(requests) else req_idx % cp_size
            if request_cp_rank == cp_rank:
                owner_request_indices.append(req_idx)
                local_owner_valid_indices.extend(range(starts[req_idx], starts[req_idx + 1]))
                local_owner_valid_padded.extend(
                    range(padded_starts[req_idx], padded_starts[req_idx] + seq_lens[req_idx])
                )
        local_owner_request_indices = torch.tensor(owner_request_indices, dtype=torch.long, device=self.device)
        local_owner_valid_indices = torch.tensor(local_owner_valid_indices, dtype=torch.long, device=self.device)
        local_owner_valid_padded = torch.tensor(local_owner_valid_padded, dtype=torch.long, device=self.device)
        if slot_mapping is not None:
            local_owner_slot_mapping = {
                cache_type: torch.index_select(mapping, 0, local_owner_valid_indices)
                for cache_type, mapping in slot_mapping.items()
            }
        else:
            local_owner_slot_mapping = None
        if self.infer_config.disagg_config.disaggregation_mode == "PREFILL":
            persistent_valid_indices = torch.tensor(global_valid_indices_list, dtype=torch.long, device=self.device)
            persistent_slot_mapping = slot_mapping
            output_request_indices = (
                torch.arange(batch_size, dtype=torch.long, device=self.device)
                if cp_rank == 0 else torch.empty(0, dtype=torch.long, device=self.device)
            )
        else:
            persistent_valid_indices = local_owner_valid_padded
            persistent_slot_mapping = local_owner_slot_mapping
            output_request_indices = local_owner_request_indices

        local_prev_indices, local_next_indices = get_rank_local_indices(cp_rank)

        all_rank_local_indices = []
        for rank in range(cp_size):
            rank_prev_indices, rank_next_indices = get_rank_local_indices(rank)
            all_rank_local_indices.extend(rank_prev_indices + rank_next_indices)

        local_indices = torch.tensor(
            local_prev_indices + local_next_indices,
            dtype=torch.long,
            device=self.device,
        )
        restore_indices = torch.tensor(
            sorted(range(len(all_rank_local_indices)), key=all_rank_local_indices.__getitem__),
            dtype=torch.long,
            device=self.device,
        )
        prev_lens_tensor = torch.tensor(prev_lens, dtype=actual_seq_lengths_kv.dtype, device=self.device)
        next_lens_tensor = torch.tensor(next_lens, dtype=actual_seq_lengths_kv.dtype, device=self.device)
        kv_len_prev_tensor = torch.tensor(kv_len_prev, dtype=actual_seq_lengths_kv.dtype, device=self.device)
        kv_len_next_tensor = torch.tensor(kv_len_next, dtype=actual_seq_lengths_kv.dtype, device=self.device)
        cp_metadata = PrefillCPMetaData(
            enabled=True,
            cp_size=cp_size,
            global_padded_token_num=padded_starts[-1],
            local_token_num=local_indices.numel(),
            local_indices=local_indices,
            restore_indices=restore_indices,
            global_valid_indices=torch.tensor(global_valid_indices_list, dtype=torch.long, device=self.device),
            global_slot_mapping=compute_slot_mapping,
            global_block_table=block_table_for_compute,
            persistent_valid_indices=persistent_valid_indices,
            persistent_slot_mapping=persistent_slot_mapping,
            output_request_indices=output_request_indices,
            actual_seq_q_prev=prev_lens_tensor.cumsum(dim=0),
            actual_seq_q_next=next_lens_tensor.cumsum(dim=0),
            kv_len_prev=kv_len_prev_tensor,
            kv_len_next=kv_len_next_tensor,
            local_prev_token_num=sum(prev_lens),
            local_next_token_num=sum(next_lens),
        )
        return input_ids, position_ids, cp_metadata

    def _pad_batch(self, tensor: torch.Tensor, pad_value: int = 0) -> torch.Tensor:
        """Pad the batch dimension of a tensor to configured decode batch size."""
        target_batch = self.infer_config.scheduler_config.batch_size_per_dp_rank
        if tensor.size(0) >= target_batch:
            return tensor
        pad_rows = target_batch - tensor.size(0)
        pad_shape = (pad_rows, *tensor.shape[1:])
        return torch.cat([
            tensor,
            torch.full(pad_shape, pad_value, dtype=tensor.dtype, device=tensor.device),
        ], dim=0)

    def _prepare_draft_next_tokens(self, next_tokens: torch.Tensor, model_inputs: Dict[str, Any],
                                   is_prefill: bool) -> torch.Tensor:
        """Expand owner-local prefill CP samples to the global request order for draft inference."""
        if not is_prefill:
            return next_tokens
        forward_metadata = model_inputs.get("forward_metadata")
        cp_metadata = getattr(forward_metadata, "cp_metadata", None)
        if cp_metadata is None or not cp_metadata.enabled:
            return next_tokens

        global_batch_size = forward_metadata.actual_seq_lengths_kv.numel()
        local_next_tokens = next_tokens.to(self.device).contiguous()
        output_indices = cp_metadata.output_request_indices.to(self.device)
        if local_next_tokens.shape[0] != output_indices.numel():
            raise RuntimeError(
                "CP draft next_tokens must match output_request_indices before global restore, "
                f"got next_tokens={local_next_tokens.shape[0]}, indices={output_indices.numel()}."
            )
        draft_next_tokens = local_next_tokens.new_zeros(
            (global_batch_size,) + tuple(local_next_tokens.shape[1:])
        )
        if output_indices.numel() > 0:
            draft_next_tokens.index_copy_(0, output_indices, local_next_tokens)
        torch.distributed.all_reduce(
            draft_next_tokens,
            op=torch.distributed.ReduceOp.SUM,
            group=self.comm_manager.get_group("cp_group"),
        )
        return draft_next_tokens

    def _get_warmup_shape(self):
        """Calculate warm-up input shapes based on current packed prefill/decode config."""
        if self.infer_config.parallel_config.cp_size > 1 and self.infer_config.scheduler_config.cp_mini_batch >= 1:
            prefill_batch_size = self.infer_config.scheduler_config.cp_mini_batch
        else:
            prefill_batch_size = self.infer_config.scheduler_config.batch_size_per_dp_rank
        decode_batch_size = self.infer_config.scheduler_config.batch_size_per_dp_rank
        seq_len = self.input_truncated_len

        max_prefill_tokens = self.infer_config.scheduler_config.max_prefill_tokens
        if max_prefill_tokens > 0:
            seq_len = min(seq_len, max_prefill_tokens)
            prefill_batch_size = max(1, max_prefill_tokens // seq_len)
            if (
                self.infer_config.parallel_config.cp_size > 1
                and self.infer_config.scheduler_config.cp_mini_batch >= 1
            ):
                prefill_batch_size = min(
                    prefill_batch_size,
                    self.infer_config.scheduler_config.cp_mini_batch,
                )

        return prefill_batch_size, decode_batch_size, seq_len

    def warm_up(self):
        """Warm up one prefill and decode step for the main and configured draft models.

        Draft prefill follows the same backend-specific path used by runtime requests.
        Triggers graph compilation during decode if graph mode enabled.
        """
        logger.info("Starting warm-up...")

        # 1. Get warm-up shape info from config
        prefill_batch_size, decode_batch_size, seq_len = self._get_warmup_shape()

        if self.infer_config.disagg_config.disaggregation_mode in ["NONE", "PREFILL"]:
            # 2. Execute ONE prefill step with dummy inputs (packed sequence format)
            logger.info("Warm-up: executing model prefill step...")
            dummy_seq_lens = torch.tensor([seq_len] * prefill_batch_size, dtype=torch.long, device=self.device)
            if not hasattr(self.hf_config, "vocab_size") or self.hf_config.vocab_size is None:
                raise ValueError(
                    "hf_config is missing 'vocab_size', which is required to generate dummy input_ids "
                    "for the warmup phase. Please check that the model's config.json contains a valid "
                    "vocab_size field."
                )
            # Only the first request gets visual embeddings, so the filler must not contain
            # image tokens.
            vocab_limit = getattr(self.hf_config, "image_token_id", self.hf_config.vocab_size)
            dummy_input_ids = torch.randint(
                0, vocab_limit,
                (prefill_batch_size * seq_len,), dtype=torch.long, device=self.device,
            )
            warmup_request = None
            build_multimodal_warmup_inputs = getattr(
                self.main_worker.model,
                "build_multimodal_warmup_inputs",
                None,
            )
            if self.enable_mm_encode and callable(build_multimodal_warmup_inputs):
                multimodal_inputs = build_multimodal_warmup_inputs(seq_len)
                if multimodal_inputs is not None:
                    warmup_input_ids, mm_inputs = multimodal_inputs
                    dummy_input_ids[:seq_len] = warmup_input_ids.to(self.device)
                    warmup_request = Request(
                        request_id=-1,
                        prompt="",
                        input_ids=warmup_input_ids,
                        mm_inputs=mm_inputs,
                        prompt_tokens=seq_len,
                    )
                    self.encode_mm_batch(
                        MMEncodeBatch(requests=[warmup_request]),
                        profile=False,
                    )
            model_inputs = self._build_model_inputs(dummy_input_ids, is_prefill=True, seq_lens=dummy_seq_lens)
            if warmup_request is not None:
                model_inputs["visual_embeddings"] = self.mm_embedding_store.pop_many([-1])
            set_forward_metadata(is_warm_up=True)
            model_inputs["forward_metadata"] = get_forward_metadata()
            output, _ = self.main_worker.inference(model_inputs, is_prefill=True)
            worker = self.draft_worker
            if worker:
                logger.info("Warm-up [draft]: executing draft model prefill step...")
                prev_hidden_states = output[1]
                worker.warm_up_prefill(
                    dummy_input_ids,
                    dummy_seq_lens,
                    model_inputs,
                    prev_hidden_states,
                )

        if self.infer_config.disagg_config.disaggregation_mode in ["NONE", "DECODE"]:
            dummy_kv_len = torch.full(
                (decode_batch_size,),
                seq_len - 1,
                dtype=torch.long,
                device=self.device,
            )
            set_forward_metadata(kv_len=dummy_kv_len, is_warm_up=True)
            worker = self.draft_worker
            decode_q_len = self.next_n + 1

            logger.info("Warm-up: executing model decode step...")
            dummy_input_ids = torch.randint(
                0,
                self.hf_config.vocab_size,
                (decode_batch_size,),
                dtype=torch.long,
                device=self.device,
            )
            if self.exe_mode in ["ge_graph", "npugraph_ex"] and not self.enable_fused_decode:
                logger.info("Warm-up: triggering graph compilation...")
                compile_q_len = (
                    decode_q_len
                    if self.infer_config.model_config.enable_cache_compile
                    else None
                )
                namespace = f"decode_q_len_{compile_q_len}_zos" if self.zos and compile_q_len else None
                self.main_worker.compile_model(decode_q_len=compile_q_len, cache_namespace=namespace)

            warmup_batch = (
                worker.build_main_warmup_batch(dummy_input_ids)
                if worker
                else None
            )
            model_inputs = self._build_model_inputs(
                dummy_input_ids,
                is_prefill=False,
                batch=warmup_batch,
                decode_history=DecodeHistory([]) if self.zos is not None else None,
                host_positions=([seq_len] * decode_batch_size if self.zos is not None and worker is None else None),
                host_to_device=(lambda tensor: tensor.to(self.device)) if self.zos is not None else None,
            )

            if self.enable_fused_decode:
                logger.info("Warm-up [%s]: executing fused decode...", worker.method)
                worker.warm_up_fused_decode(warmup_batch, model_inputs, self.main_worker, self.eos_token_ids)
            else:
                output, _ = self.main_worker.inference(
                    model_inputs,
                    is_prefill=False,
                    zos_warmup=self.zos is not None and worker is None,
                )
                if worker:
                    logger.info("Warm-up [draft]: executing draft model decode step...")
                    worker.warm_up_decode(model_inputs, output)

        set_forward_metadata(is_warm_up=False)
        logger.info("Warm-up completed successfully.")

    def encode_mm_batch(self, batch: MMEncodeBatch, profile: bool = True) -> Dict[str, Any]:
        """Encode one multimodal batch and store per-request visual embeddings."""
        if profile:
            self.profiler.set_status(ProfilerPhase.MM_ENCODE)
        self.main_worker.device_times = []
        outputs, inference_time = self.main_worker.encode_multimodal(
            [request.mm_inputs for request in batch.requests]
        )
        if batch.requests:
            self.mm_embedding_store.put_many(
                [request.request_id for request in batch.requests],
                outputs,
            )
        if profile:
            self.profiler.step()
        # One MM batch corresponds to a single timed encoder call.
        device_times = self.main_worker.device_times
        device_time = device_times[0] if device_times and len(device_times) == 1 else None
        return {"inference_time": inference_time, "device_time": device_time}

    def forward_batch(self, batch: Batch, prefill_rounds: int = 1) -> Dict[str, Any]:
        """Execute forward pass for a batch of requests.

        This is the primary interface for Scheduler to execute both
        prefill and decode phases through a unified interface.

        Args:
            batch: Batch object containing requests, input_ids, position_ids, etc.
            prefill_rounds: Number of executions for a complete offline prefill.
                Only the final round contributes to request and draft state.

        Returns:
            Dict containing:
                - "next_tokens": Dict mapping request_id to generated token IDs
                - "logits": [batch_size, seq_len, vocab_size] model outputs
                - "inference_time": This batch's single-forward latency in seconds.
                  It is the mean over measurement repeats (``prefill_rounds``);
                  those repeats are not real production cost, so they are not summed.
                - "inference_time_main": Per-round target times for unfused steps.
                - "inference_time_fused": Combined target, verification and proposal time for fused decode.
        """
        if not batch.is_prefill and self.zos is not None:
            return self.zos.submit(batch)
        self.main_worker.device_times = []
        if self.draft_worker is not None:
            self.draft_worker.model_worker.device_times = []
        batch.build_tensors_from_requests()

        if not batch.is_prefix_cache_build:
            self.profiler.set_status(ProfilerPhase.PREFILL if batch.is_prefill else ProfilerPhase.DECODE)

        # count_for_timing controls the post-profiling decode average latency,
        # rather than timing every model execution.
        count_for_timing = self.profiler.timing_ready and not batch.is_prefill
        inputs_ids = batch.input_ids.to(self.device)
        seq_lens = batch.seq_lens.to(self.device) if batch.seq_lens is not None else None
        rounds = (
            prefill_rounds
            if batch.is_prefill and not batch.is_dummy and prefill_rounds > 1 and not self.enable_prefill_skip
            else 1
        )
        model_inputs = self._build_model_inputs(
            inputs_ids,
            is_prefill=batch.is_prefill,
            seq_lens=seq_lens,
            batch=batch,
            request_offset=batch.request_offset,
        )
        if batch.is_prefill:
            visual_embeddings = self._prepare_stage_visual_embeddings(batch)
            if visual_embeddings is not None:
                model_inputs["visual_embeddings"] = visual_embeddings

        if not batch.is_prefill and self.enable_af_step_mark:
            torch.compiler.npugraph_mark_step_begin()

        if self.enable_fused_decode and not batch.is_prefill:
            next_tokens, logits, logprobs, elapsed = self.draft_worker.fused_decode(
                batch, model_inputs, self.main_worker, self.eos_token_ids, count_for_timing=count_for_timing,
            )
            if logprobs is not None and self.infer_config.parallel_config.attn_tp_size > 1:
                src = self.global_rank - self.comm_manager.get_rank("attn_tp_group")
                self._broadcast_logprobs(logprobs, src, self.comm_manager.get_group("attn_tp_group"))
            return self._finish_batch(batch, next_tokens, logits, logprobs, [elapsed],
                                      [], count_for_timing, inference_time_fused=elapsed)

        main_infer_times: list[float] = []
        output = None
        for _ in range(rounds):
            # Run inference
            output, infer_time_main = self.main_worker.inference(model_inputs, is_prefill=batch.is_prefill)
            main_infer_times.append(infer_time_main)

        # Handle different output formats: tuple (logits, prev_hidden_states) or tensor (logits)
        if isinstance(output, tuple):
            logits, prev_hidden_states = output
        else:
            logits = output
            prev_hidden_states = None

        selected_logits = logits
        cp_metadata = None
        if batch.is_prefill and not batch.is_prefix_cache_build:
            kv_len = model_inputs["forward_metadata"].actual_seq_lengths_kv - 1
            cp_metadata = getattr(model_inputs["forward_metadata"], "cp_metadata", None)
            if cp_metadata is not None and cp_metadata.enabled:
                output_indices = cp_metadata.output_request_indices.to(self.device)
                kv_len = torch.index_select(kv_len, 0, output_indices)
                # The model returns global CP prefill logits; only selected
                # request rows are consumed by sampling and request updates.
                selected_logits = torch.index_select(logits, 0, output_indices)
            set_forward_metadata(kv_len=kv_len)
        infer_times_draft: list[float] = []
        worker = self.draft_worker
        # Prefix only builds KV cache, so skip draft verification and sampling.
        next_tokens, logprobs_tensors = None, None
        if not batch.is_prefix_cache_build:
            if worker:
                accepted_num, next_tokens, logprobs_tensors = worker.verify_spec_tokens(
                    self.sampler,
                    batch,
                    selected_logits,
                    logits,
                    eos_token_ids=self.eos_token_ids,
                    count_for_timing=count_for_timing,
                )
            else:
                next_tokens, logprobs_tensors = self.sampler.sample_and_gather_logprobs(
                    batch,
                    selected_logits,
                )

        # Sampling uses rank-local RNG state even when TP logits are equal.
        # Synchronize the complete sampling result before draft inference so all
        # ranks use the same token, acceptance decision and reported logprobs.
        if next_tokens is not None:
            self._broadcast_sampling_result(next_tokens, logprobs_tensors, accepted_num if worker else None)

        if worker and not batch.is_prefix_cache_build:
            draft_next_tokens = self._prepare_draft_next_tokens(
                next_tokens,
                model_inputs,
                batch.is_prefill,
            )
            infer_times_draft = worker.inference(
                batch=batch,
                main_next_tokens=draft_next_tokens,
                accepted_num=accepted_num,
                model_inputs_main=model_inputs,
                prev_hidden_states=prev_hidden_states,
                num_repeats=rounds,
            )

        draft_total_times = (
            infer_times_draft
            if worker and batch.is_prefill
            else [sum(infer_times_draft)] * rounds
        )
        round_infer_times = [
            main_time + draft_time
            for main_time, draft_time in zip(main_infer_times, draft_total_times)
        ]

        return self._finish_batch(batch, next_tokens, selected_logits, logprobs_tensors,
                                  round_infer_times, infer_times_draft, count_for_timing,
                                  inference_time_main=main_infer_times)

    def _broadcast_sampling_result(self, next_tokens, logprobs, accepted_num=None):
        if self.infer_config.parallel_config.attn_tp_size > 1:
            group = self.comm_manager.get_group("attn_tp_group")
            src = self.global_rank - self.comm_manager.get_rank("attn_tp_group")
            torch.distributed.broadcast(next_tokens, src=src, group=group)
            if accepted_num is not None:
                torch.distributed.broadcast(accepted_num, src=src, group=group)
            self._broadcast_logprobs(logprobs, src, group)

    @staticmethod
    def _broadcast_logprobs(logprobs, src, group):
        if logprobs is not None:
            for tensor in (logprobs.logprob_token_ids, logprobs.logprobs_tensors, logprobs.selected_token_ranks):
                torch.distributed.broadcast(tensor, src=src, group=group)

    @staticmethod
    def _device_round_times(main, draft, is_prefill):
        """Use the same repeat and draft-step grouping as the host wall measurements."""
        if not main or None in main or None in draft:
            return []
        if is_prefill and draft:
            return [m + d for m, d in zip(main, draft)] if len(main) == len(draft) else []
        return [m + sum(draft) for m in main]

    def _finish_batch(self, batch, next_tokens, selected_logits, logprobs_tensors,
                      round_infer_times, infer_times_draft, count_for_timing, *,
                      inference_time_main: list[float] | None = None, inference_time_fused: float | None = None):
        self.profiler.step()

        # Trim padded results to actual request count for request tracking
        actual_batch = len(batch.requests)
        if next_tokens is not None and next_tokens.shape[0] > actual_batch:
            next_tokens = next_tokens[:actual_batch]
        kv_len = get_forward_metadata().kv_len
        if kv_len is not None and kv_len.shape[0] > actual_batch:
            set_forward_metadata(kv_len=kv_len[:actual_batch])

        # Multiple rounds are measurement repeats of one forward, not real
        # production cost. Report the mean as this batch's single-forward
        # latency so cross-batch accumulation yields the real total.
        infer_time_per_forward = (
            sum(round_infer_times) / len(round_infer_times) if round_infer_times else 0.0
        )
        main_device = self.main_worker.device_times
        draft_device = self.draft_worker.model_worker.device_times if self.draft_worker else []
        device_rounds = self._device_round_times(main_device, draft_device, batch.is_prefill)
        device_time = sum(device_rounds) / len(device_rounds) if device_rounds else None
        next_tokens_by_request = {}
        if not batch.is_prefix_cache_build:
            next_tokens_by_request = batch.update_requests_from_batch(
                batch.is_prefill,
                next_tokens,
                infer_time_per_forward,
                logprobs_tensors,
                eos_token_ids=self.eos_token_ids,
                count_for_timing=count_for_timing,
                device_time=device_time,
            )
        result = {
            "device_time": device_time,
            "device_times_main": main_device,
            "device_times_draft": draft_device,
            "next_tokens": next_tokens_by_request,
            "logits": selected_logits,
            "inference_time": infer_time_per_forward,
            "inference_times_draft": infer_times_draft,
            "inference_times_mtp": infer_times_draft,
        }
        if inference_time_main is not None:
            result["inference_time_main"] = inference_time_main
        if inference_time_fused is not None:
            result["inference_time_fused"] = inference_time_fused
        if batch.is_prefill and not batch.is_dummy:
            result["prefill_infer_times"] = round_infer_times
            result["prefill_device_times"] = device_rounds or [None] * len(round_infer_times)
        return result

    def on_prefill_cache_allocation_failure(self, request, scheduled_tokens):
        """Standard offline batches may stop admission when the cache is full."""
        return None

    @property
    def zos_enabled(self):
        return self.zos is not None

    def has_zos_pending(self):
        return self.zos is not None and self.zos.state.pending is not None

    def zos_inflight_tokens(self, request_id):
        return self.zos.inflight_tokens(request_id) if self.zos is not None else 0

    def flush_zos(self):
        return self.zos.state.flush()

    def commit_zos_result(self, result):
        self.zos.commit(result)

    def complete_zos(self, staged_output):
        return self.zos.complete(staged_output)
