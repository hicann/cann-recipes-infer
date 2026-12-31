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

"""Offline batch inference entrypoint using Scheduler and ExecutionEngine."""

from typing import List, Optional, Sequence, Tuple, Union
import logging
import time

import torch

from executor.core.config import InferenceConfig
from executor.utils.device_timing import sum_device_times
from executor.core.forward_data_info import GenerationOutput, Request, SamplingParams
from executor.core.scheduler import Scheduler
from executor.core.support_models import (
    create_model_offline_engine,
    load_model_classes,
    load_speculative_model_classes,
)

logger = logging.getLogger(__name__)


@torch.no_grad()
def prepare_indexer_prologue_lut(engine) -> None:
    """Initialize indexer prologue LUT before NPUGraph capture."""
    config = engine.infer_config.model_config
    if (
        config.model_name != "deepseek_v4_1"
        or config.exe_mode != "npugraph_ex"
        or not config.custom_params.get("enable_prefill_skip", False)
    ):
        return

    from importlib import import_module

    prologue = import_module("ops.indexer_prologue_qw")
    lut_cache = getattr(prologue, "_lut_cache", None)
    if not callable(lut_cache):
        raise RuntimeError(
            "indexer_prologue_qw package has no _lut_cache; inspect the installed "
            "operator version before adapting graph initialization."
        )

    device = torch.device("npu", torch.npu.current_device())
    lut = lut_cache(device)

    if lut.device != device:
        raise RuntimeError(
            f"Indexer LUT device mismatch: {lut.device} != {device}"
        )

    # Ensure the LUT transfer completes before NPUGraph capture starts.
    torch.npu.synchronize()

    logger.info(
        "[GRAPH-INIT] indexer_prologue_qw LUT ready: device=%s, shape=%s, module=%s",
        device,
        tuple(lut.shape),
        prologue.__file__,
    )


class OfflineInference:
    """Batch inference entry point using Scheduler and ExecutionEngine.

    This class provides a simple interface for offline batch inference
    with support for batching multiple requests.

    Usage:
        config = InferenceConfig.from_yaml("config.yaml")
        llm = OfflineInference(config)
        results = llm.generate(["Hello", "How are you?", "What's new?"])

    Attributes:
        config: Inference configuration.
        engine: ExecutionEngine for model inference.
        scheduler: Scheduler for request management.
    """

    def __init__(
        self,
        infer_config: InferenceConfig,
    ):
        """Initialize offline inference.

        Args:
            infer_config: Inference configuration including scheduler_config.
        """
        self.infer_config = infer_config

        # Initialize execution engine
        self.engine = create_model_offline_engine(self.infer_config)
        self._load_model()
        self._compute_parallel_ranks()
        self.enable_prefix_cache = self.infer_config.model_config.custom_params.get("enable_prefix_cache", False)
        self.prefix_cache_hit_ratio = self.infer_config.model_config.custom_params.get("prefix_cache_hit_ratio", 0.0)

        self.engine.comm_manager.init_cpu_groups(
            group_config=self.engine.cpu_group_config,
        )

        # Initialize scheduler with engine's tokenizer
        self.scheduler = Scheduler(
            tokenizer=self.engine.tokenizer,
            config=self.infer_config.scheduler_config,
            input_truncated_len=self.infer_config.data_config.input_truncated_len,
            mm_processor=self.engine.mm_processor,
            enable_mm_encode=self.engine.enable_mm_encode,
            prefill_skip_prompt_tokens=(
                self.infer_config.data_config.input_truncated_len
                if self.engine.enable_prefill_skip
                else 0
            ),
            enable_prefix_cache=self.enable_prefix_cache,
            prefix_cache_hit_ratio=self.prefix_cache_hit_ratio,
        )
        if self.engine.enable_prefill_skip:
            logger.warning(
                "[PREFILL-SKIP] fixed synthetic prompt length: %d",
                self.scheduler.prefill_skip_prompt_tokens,
            )

    def _compute_parallel_ranks(self) -> None:
        pc = self.infer_config.parallel_config
        self.global_rank = pc.global_rank
        self.local_rank = pc.local_rank
        self.world_size = pc.world_size
        self.tp_size = pc.attn_tp_size
        self.cp_size = pc.cp_size
        self.group_size = self.tp_size * self.cp_size
        self.dp_size = pc.cp_prefill_dp_size if self.cp_size > 1 else pc.attn_dp_size

        logical_rank_size = self.engine.logical_rank_size
        logical_rank = (
            self.global_rank % logical_rank_size
            if logical_rank_size is not None
            else self.global_rank
        )
        self.dp_rank = logical_rank // self.group_size
        self.cp_rank = (logical_rank % self.group_size) // self.tp_size
        self.tp_rank = logical_rank % self.tp_size
        self.is_dp_leader = logical_rank % self.group_size == 0
        self.is_phase_leader = self.is_dp_leader and self.engine.phase_leader_enabled

    def _load_model(self) -> None:
        """Load model based on configuration."""
        init_model = getattr(self.engine, "init_model", None)
        if init_model is not None:
            init_model()
        else:
            model_name = self.infer_config.model_config.model_name
            model_classes = load_model_classes(model_name)
            if len(model_classes) == 2:
                model_class, config_class = model_classes
            else:
                model_class, _, config_class = model_classes
            spec = self.infer_config.speculative_config
            draft_class = draft_config_class = None
            if spec.enabled and self.engine.enable_draft_worker:
                draft_class, draft_config_class = load_speculative_model_classes(model_name, spec.method)
            self.engine.init(config_class, model_class, draft_class, draft_config_class)
        prepare_indexer_prologue_lut(self.engine)
        self.engine.warm_up()

    def generate(
        self,
        prompts: List[str],
        sampling_params: Optional[SamplingParams] = None,
        batch_size: Optional[int] = None,
    ) -> tuple[List[GenerationOutput], Optional[dict], List[float]]:
        """Generate text for a batch of prompts.

        This method processes prompts using batching:
        1. Add all requests to scheduler
        2. Run scheduling loop until all requests complete
        3. Collect and return results

        Args:
            prompts: List of input text prompts.

        Returns:
            A tuple containing:
            - List of GenerationOutput objects, one per prompt.
            - Aggregated MTP statistics dict (None if MTP not enabled).
            - Batch-level inference time list: [prefill, decode...] for text-only models,
              or [encode, prefill, decode...] when MM Encode is enabled.
        """
        if not prompts:
            logger.warning(
                "no prompts on this rank; returning early. If other DP ranks have work, "
                "phase negotiation will stall.")
            return [], None, []
        # Only model-specific execution (e.g. LongCat FFN) bypasses standard generation.
        generate_offline = getattr(self.engine, "generate_offline", None)
        if generate_offline is not None:
            return generate_offline(self, prompts, sampling_params, batch_size)

        # Reset scheduler for new batch
        self.scheduler.reset()
        if self.engine.mm_embedding_store is not None:
            self.engine.mm_embedding_store.clear()

        batch_prompt = prompts[0]
        if isinstance(batch_prompt, str):
            batch_prompt = [{"role": "user", "content": batch_prompt}]
        request_ids = self.scheduler.add_batch_requests(
            batch_prompt, batch_size, sampling_params
        )
        prompt_map = {request_id: batch_prompt for request_id in request_ids}

        return self._execute_batch(request_ids, prompt_map)

    def _execute_batch(
        self,
        request_ids: List[int],
        prompt_map: dict[int, List[dict]],
    ) -> tuple[List[GenerationOutput], Optional[dict], List[float]]:
        """Run the shared P->D loop and collect its completed requests."""
        decode_seconds = 0.0
        decode_steps = 0
        prev_decode_start = None
        interval_seconds = 0.0
        interval_count = 0
        phase_group = self._zos_phase_group()
        previous_phase = None
        local_stalled = False
        while True:
            start = time.perf_counter()
            if phase_group is None:
                phase = self._negotiate_phase()
            else:
                phase = self._negotiate_zos_phase(phase_group, previous_phase, local_stalled)
            if phase is None:
                if phase_group is not None and previous_phase == "decode":
                    # The terminal vote also checks the last decode for a stall.
                    decode_seconds += time.perf_counter() - start
                break
            local_has_work = self._has_phase_work(phase)
            # Every rank executes the negotiated phase; ranks without local
            # work run a dummy batch so model collectives remain aligned.
            did_run = self.scheduler.run_step(self.engine, phase=phase)
            local_stalled = local_has_work and not did_run
            previous_phase = phase
            stalled = phase_group is None and self._sync_phase_stall(phase, local_stalled)
            if phase == "decode":
                decode_seconds += time.perf_counter() - start
                decode_steps += 1
            if self.engine.zos_enabled:
                # Only consecutive decode starts measure the pipeline cadence.
                if phase == "decode" and did_run:
                    if prev_decode_start is not None and start > prev_decode_start:
                        interval = start - prev_decode_start
                        interval_seconds += interval
                        interval_count += 1
                        logger.info("[ZOS] Decode step interval: %.2f ms | cur_sps: %.3f",
                                    interval * 1000, 1 / interval)
                    prev_decode_start = start
                else:
                    prev_decode_start = None
            if stalled:
                break

        if self.engine.zos_enabled:
            # A resource stall can terminate the loop before the usual final round.
            start = time.perf_counter()
            self.scheduler.flush_zos(self.engine)
            self.engine.zos.finish_dummy()
            decode_seconds += time.perf_counter() - start

        parallel_config = self.infer_config.parallel_config
        enable_cp = parallel_config.cp_size > 1
        # Collect results (only for original requests, not padded ones)
        results = []
        delivered_tokens = 0
        # Store backend-neutral speculative decoding statistics.
        speculative_stats = {
            "spec_num_accepted_tokens": [],
            "spec_num_draft_tokens": [],
            "spec_num_forward_ct": [],
            "valid_output_len": [],
            "decode_execution_time": [],
            "full_decode_execution_time": [],
            "decode_device_time": [],
            "full_decode_device_time": [],
            "device_decode_steps": [],
            "zos_enabled": self.engine.zos_enabled,
            "prefill_device_times": self.scheduler.prefill_device_times,
            "mm_device_time": sum_device_times(self.scheduler.mm_device_times),
            "prefill_device_time": sum_device_times(self.scheduler.prefill_batch_device_times),
            "decode_output_tokens": [],
            "timed_spec_num_forward_ct": [],
            "timed_spec_num_accepted_tokens": [],
            "timed_spec_num_draft_tokens": [],
            "timed_decode_output_tokens": [],
        }
        if enable_cp:
            current_cp_rank = parallel_config.global_rank % parallel_config.cp_size
            request_ids = [
                request_id
                for request_id in request_ids
                if self.scheduler.finished_requests.get(request_id, None) is not None
                and self.scheduler.finished_requests[request_id].cp_rank == current_cp_rank
            ]

        use_mm_batch_infer_time = self.engine.enable_mm_encode
        needs_cp_infer_time_fallback = enable_cp and not request_ids
        batch_infer_time = []
        if use_mm_batch_infer_time or needs_cp_infer_time_fallback:
            for request_id in request_ids:
                finished_request = self.scheduler.finished_requests.get(request_id)
                if finished_request is not None:
                    batch_infer_time = finished_request.infer_time
                    speculative_stats["device_decode_steps"] = finished_request.device_infer_time[1:]
                    if batch_infer_time and use_mm_batch_infer_time:
                        batch_infer_time = [
                            self.scheduler.mm_encode_infer_time,
                            self.scheduler.prefill_infer_time,
                            *batch_infer_time[1:],
                        ]
                    break
        for request_id in request_ids:
            request = self.scheduler.pop_finished_request(request_id)
            if request is None:
                logger.warning(
                    "request %s: not found in finished_requests after scheduler "
                    "loop exited — returning empty result", request_id,
                )
                results.append(GenerationOutput(
                    prompt=prompt_map[request_id],
                    output_text="",
                    finish_reason="error",
                ))
                continue

            if not use_mm_batch_infer_time:
                batch_infer_time = request.infer_time
                speculative_stats["device_decode_steps"] = request.device_infer_time[1:]

            # Decode only the valid output segment truncated by max output length or EOS.
            valid_output_id_list = self.get_valid_output(request)
            delivered_tokens += max(len(valid_output_id_list) - 1, 0)  # Prefill emits the first token.
            output_text = self.engine.tokenizer.decode(
                torch.tensor(valid_output_id_list), skip_special_tokens=True)
            if request.draft_info:
                # Match durations to counted request verification rounds, excluding
                # trailing static-batch execution after this request has finished.
                request_decode_times = request.infer_time[1:request.spec_num_forward_ct + 1]
                speculative_stats["full_decode_execution_time"].append(
                    sum(request_decode_times)
                )
                speculative_stats["decode_execution_time"].append(sum(request.timed_infer_time))
                speculative_stats["decode_device_time"].append(sum_device_times(request.timed_device_infer_time))
                speculative_stats["full_decode_device_time"].append(
                    sum_device_times(request.device_infer_time[1:request.spec_num_forward_ct + 1])
                )
                speculative_stats["timed_spec_num_forward_ct"].append(request.timed_spec_num_forward_ct)
                speculative_stats["timed_spec_num_accepted_tokens"].append(
                    request.timed_spec_num_accepted_tokens
                )
                speculative_stats["timed_spec_num_draft_tokens"].append(
                    request.timed_spec_num_draft_tokens
                )
                speculative_stats["timed_decode_output_tokens"].append(
                    request.timed_decode_output_tokens
                )
                speculative_stats["decode_output_tokens"].append(max(len(valid_output_id_list) - 1, 0))
                speculative_stats["spec_num_accepted_tokens"].append(request.spec_num_accepted_tokens)
                speculative_stats["spec_num_draft_tokens"].append(request.spec_num_draft_tokens)
                speculative_stats["spec_num_forward_ct"].append(request.spec_num_forward_ct)
                speculative_stats["valid_output_len"].append(request.valid_output_len)

            results.append(GenerationOutput(
                prompt=prompt_map[request_id],
                output_text=output_text,
                finish_reason=request.finish_reason,
            ))

        if interval_count:
            logger.info("[ZOS] Average decode step interval: %.2f ms | avg_sps: %.3f",
                        interval_seconds * 1000 / interval_count, interval_count / interval_seconds)
        if decode_steps:
            wall_ms = decode_seconds * 1000
            logger.info("Decode wall time %.2f ms over %d steps (%.2f ms/step)",
                        wall_ms, decode_steps, wall_ms / decode_steps)
            if delivered_tokens:
                logger.info("Batch wall time per delivered decode token: %.2f ms (%d tokens)",
                            wall_ms / delivered_tokens, delivered_tokens)
        return results, speculative_stats, batch_infer_time

    def generate_batch(
        self,
        prompts: Sequence[Union[str, List[dict]]],
        sampling_params: Optional[Union[SamplingParams, Sequence[SamplingParams]]] = None,
    ) -> tuple[List[GenerationOutput], Optional[dict], List[float]]:
        """Generate one physical batch with one independent request per prompt."""
        if not prompts:
            logger.warning(
                "no prompts on this rank; returning early. If other DP ranks have work, "
                "phase negotiation will stall.")
            return [], None, []
        self.scheduler.reset()
        if self.engine.mm_embedding_store is not None:
            self.engine.mm_embedding_store.clear()

        request_prompts = [
            [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
            for prompt in prompts
        ]
        if sampling_params is None or isinstance(sampling_params, SamplingParams):
            request_sampling = [sampling_params] * len(request_prompts)
        else:
            request_sampling = list(sampling_params)
            if len(request_sampling) != len(request_prompts):
                raise ValueError(
                    f"sampling parameter count={len(request_sampling)} "
                    f"does not match prompt count={len(request_prompts)}"
                )
        request_ids = [
            self.scheduler.add_request(prompt=prompt, sampling_params=params)
            for prompt, params in zip(request_prompts, request_sampling)
        ]
        prompt_map = dict(zip(request_ids, request_prompts))
        return self._execute_batch(request_ids, prompt_map)

    def _zos_phase_group(self):
        """Use a single vote only when one existing CPU group covers every rank."""
        if (not self.engine.zos_enabled or self.cp_size != 1 or self.world_size <= 1
                or self.engine.cpu_group_config is not None):
            return None
        if self.tp_size == self.world_size:
            return self.engine.comm_manager.get_group("tp_cpu_group")
        if self.dp_size == self.world_size:
            return self.engine.comm_manager.get_group("dp_leader_group")
        return None

    def _negotiate_zos_phase(self, group, previous_phase: str | None, local_stalled: bool) -> str | None:
        """Combine the previous step's stall check and next phase before any new forward."""
        # Only leaders choose work. A failed scheduler on any TP peer must still
        # stop the whole group, even if the leader just finished its last request.
        leader = self.is_phase_leader
        vote = torch.tensor([
            local_stalled,
            leader and self.scheduler.has_mm_pending(),
            leader and self.scheduler.has_prefill_ready(),
            leader and bool(self.scheduler.running_requests),
        ], dtype=torch.int32, device="cpu")
        torch.distributed.all_reduce(vote, op=torch.distributed.ReduceOp.MAX, group=group)
        stalled, mm, prefill, decode = vote.tolist()
        if stalled:
            if leader:
                logger.warning("Offline %s phase stalled with local work pending; stopping the scheduling loop.",
                               previous_phase)
            return None
        return self._decide_phase([(mm, prefill, decode)])

    def _negotiate_phase(self) -> Optional[str]:
        """Choose one phase for all DP/TP ranks in this offline step."""
        local_mm = self.scheduler.has_mm_pending()
        local_prefill = self.scheduler.has_prefill_ready()
        local_decode = bool(self.scheduler.running_requests)

        if self.is_phase_leader:
            states = self._sync_dp_local_state(local_mm, local_prefill, local_decode)
            phase = self._decide_phase(states)
        else:
            phase = None
        return self._broadcast_group(phase)

    def _has_phase_work(self, phase: str) -> bool:
        if phase == "mm_encode":
            return self.scheduler.has_mm_pending()
        if phase == "prefill":
            return self.scheduler.has_prefill_ready()
        if phase == "decode":
            return bool(self.scheduler.running_requests)
        return False

    def _sync_phase_stall(self, phase: str, local_stalled: bool) -> bool:
        """Detect a real stall and stop the offline batch consistently.

        ``run_step()`` returns ``False`` for both an expected dummy batch and
        a real scheduling failure.  ``local_stalled`` is set only when this
        rank has work but cannot build a batch.  Reduce that state within the
        TP/CP group and across DP leaders so every rank exits together.  This
        is a fail-fast guard for resource failures such as KV cache exhaustion;
        it does not recover the pending request.
        """
        tp_group = self.engine.comm_manager.get_group("tp_cpu_group")
        if tp_group is not None:
            stall_tensor = torch.tensor([int(local_stalled)], dtype=torch.long)
            torch.distributed.all_reduce(
                stall_tensor,
                op=torch.distributed.ReduceOp.MAX,
                group=tp_group,
            )
            local_stalled = bool(stall_tensor.item())

        if self.is_phase_leader:
            group = self.engine.comm_manager.get_group("dp_leader_group")
            if self.dp_size <= 1 or group is None:
                stalled = local_stalled
            else:
                local_state = torch.tensor([int(local_stalled)], dtype=torch.long)
                gathered = [torch.zeros_like(local_state) for _ in range(self.dp_size)]
                torch.distributed.all_gather(gathered, local_state, group=group)
                stalled = any(bool(item[0].item()) for item in gathered)
        else:
            stalled = None
        stalled = bool(self._broadcast_group(stalled))
        if stalled and self.is_phase_leader:
            logger.warning(
                "Offline %s phase stalled with local work pending; stopping the scheduling loop.",
                phase,
            )
        return stalled

    def _sync_dp_local_state(
        self,
        local_has_mm: bool,
        local_has_prefill: bool,
        local_has_decode: bool,
    ) -> List[Tuple[bool, bool, bool]]:
        """Gather MM Encode, Prefill and Decode state across DP leaders."""
        group = self.engine.comm_manager.get_group("dp_leader_group")
        if self.dp_size <= 1 or group is None:
            return [(local_has_mm, local_has_prefill, local_has_decode)]

        local_state = torch.tensor(
            [int(local_has_mm), int(local_has_prefill), int(local_has_decode)],
            dtype=torch.long,
        )
        gathered = [torch.zeros_like(local_state) for _ in range(self.dp_size)]
        torch.distributed.all_gather(gathered, local_state, group=group)
        return [
            (
                bool(item[0].item()),
                bool(item[1].item()),
                bool(item[2].item()),
            )
            for item in gathered
        ]

    @staticmethod
    def _decide_phase(
        states: List[Tuple[bool, bool, bool]],
    ) -> Optional[str]:
        """Apply the global phase priority used by offline scheduling."""
        if any(has_prefill for _, has_prefill, _ in states):
            return "prefill"
        if any(has_mm for has_mm, _, _ in states):
            return "mm_encode"
        if any(has_decode for _, _, has_decode in states):
            return "decode"
        return None

    def _broadcast_group(self, obj):
        """Broadcast a phase or request payload within the local CPU group."""
        group = self.engine.comm_manager.get_group("tp_cpu_group")
        if group is None:
            return obj

        obj_list = [obj]
        source = self.dp_rank * self.group_size + self.engine.phase_source_offset
        torch.distributed.broadcast_object_list(
            obj_list,
            src=source,
            group=group,
        )
        return obj_list[0]

    def get_valid_output(self, request: Request) -> List[int]:
        if request.valid_output_len is not None:
            return request.output_id_list[:request.valid_output_len]
        else:
            # Return full output when generation hasn't reached valid stop condition
            return request.output_id_list
