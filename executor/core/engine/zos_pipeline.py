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

"""Overlap the current offline decode with the previous request update."""

from contextlib import nullcontext

import torch

from executor.core.kv_cache.cache_utils import DecodeQueryLayout
from executor.utils.forward_metadata import DecodeHistory, ForwardMetaData
from executor.utils.profiler_context import ProfilerPhase
from .zos_state import ZosHostTransfer, ZosStateStore, ZosStepState


class ZosPipeline:
    """Only the previous round may be pending. Scheduler drains it at phase boundaries."""

    @staticmethod
    def supported(engine):
        config = engine.infer_config
        return (
            not engine.is_online
            and not config.model_config.custom_params.get("enable_afd", False)
            and config.parallel_config.cp_size == 1
            and (engine.draft_worker is None or (
                engine.enable_fused_decode and hasattr(engine.draft_worker, "fused_decode_async")
            ))
        )

    def __init__(self, engine):
        self.engine = engine
        self.transfer = ZosHostTransfer()
        self.state = ZosStateStore()
        self._fused_tables = {}
        self._layout = None
        self.prep_stream = None
        self.last_dummy_event = None

    def query_layout(self, batch_size, width):
        if self._layout is None or self._layout.shape != (batch_size, width):
            model = self.engine.main_worker.model
            excluded = getattr(model, "zos_unused_decode_tables", ())
            self._layout = DecodeQueryLayout(batch_size, width, self.engine.device, excluded)
        return self._layout

    def finish_dummy(self):
        """A final idle rank has no pending request whose D2H would fence its work."""
        if self.last_dummy_event is not None:
            self.last_dummy_event.synchronize()
            self.last_dummy_event = None

    def inflight_tokens(self, request_id):
        pending = self.state.pending
        if pending is None or request_id not in pending.request_ids:
            return 0
        # Reserve the maximum possible advance without reading the acceptance count.
        return self.engine.next_n + 1

    def submit(self, batch):
        engine = self.engine
        engine.profiler.set_status(ProfilerPhase.DECODE)
        previous = self.state.pending
        request_ids = tuple(req.request_id for req in batch.requests)
        rows = previous.input_rows(request_ids) if previous and not batch.is_dummy else []
        if engine.draft_worker is not None:
            return self._submit_fused(batch, previous, rows)
        batch.build_tensors_from_requests()
        return self._submit_ordinary(batch, previous, rows)

    def _submit_fused(self, batch, previous, rows):
        engine = self.engine
        worker = engine.draft_worker
        feedback = previous.draft if previous else None
        with self.transfer.inputs(engine.device) as to_device:
            seeds, history = worker.prepare_zos_decode(
                batch, feedback, rows, to_device,
            )
            history.upload = self.transfer.upload
            inputs = engine._build_model_inputs(
                seeds, is_prefill=False, batch=batch, host_to_device=to_device, decode_history=history,
                table_cache=self._fused_tables,
            )

        # All feedback now has independent storage. One mark spans the entire
        # decode, including verification and proposal across graph boundaries.
        if engine.enable_af_step_mark:
            torch.compiler.npugraph_mark_step_begin()
        call, draft, logprobs = worker.fused_decode_async(
            batch, inputs, engine.main_worker, engine.eos_token_ids, previous=feedback,
        )
        if logprobs is not None and engine.infer_config.parallel_config.attn_tp_size > 1:
            src = engine.global_rank - engine.comm_manager.get_rank("attn_tp_group")
            engine._broadcast_logprobs(logprobs, src, engine.comm_manager.get_group("attn_tp_group"))

        self.last_dummy_event = call.completion_event if batch.is_dummy else None
        previous_result = self.state.consume(wait=False)
        if not batch.is_dummy:
            self._stage(batch, call, draft.next_tokens, logprobs, draft=draft)
        engine.profiler.step()
        return {"zos_commit": previous_result, "zos_pending": not batch.is_dummy}

    def _get_prep_stream(self, previous):
        if self.engine.exe_mode not in ("ge_graph", "npugraph_ex"):
            return None
        if previous is not None and previous.completion_event is None:
            return None
        if self.prep_stream is None and hasattr(torch.npu, "Event"):
            self.prep_stream = torch.npu.Stream(device=self.engine.device)
        return self.prep_stream

    def _prepare_zos_inputs(self, batch, positions, token_rows, previous, prep_stream):
        engine = self.engine
        worker = engine.main_worker
        with self.transfer.inputs(engine.device, prep_stream) as to_device:
            if token_rows:
                rows, previous_rows = to_device(torch.tensor(token_rows, dtype=torch.long).t().contiguous())
            inputs = engine._build_model_inputs(
                to_device(batch.input_ids), is_prefill=False, batch=batch, host_positions=positions,
                host_to_device=to_device,
                decode_history=DecodeHistory(row_pairs=token_rows, upload=self.transfer.upload),
            )

        # Only opt-in models can build metadata before their input tokens are ready.
        early = prep_stream is not None and getattr(
            worker.model, "zos_can_prepare_decode_metadata_before_sample", False,
        )
        if early:
            inputs = worker.preprocess_zos_graph_inputs(inputs)
            if previous is not None:
                target_done = previous.target_call.completion_event
                prep_stream.wait_event(target_done if target_done is not None else previous.completion_event)
            inputs = worker.stage_zos_graph_inputs(inputs)
        if prep_stream is not None and previous is not None:
            prep_stream.wait_event(previous.completion_event)
        if token_rows:
            tokens = previous.next_tokens.reshape(-1).index_select(0, previous_rows)
            inputs["input_ids"].reshape(-1).index_copy_(0, rows, tokens)
            if prep_stream is not None:
                previous.next_tokens.record_stream(prep_stream)
        if prep_stream is not None and not early:
            inputs = worker.preprocess_zos_graph_inputs(inputs)
            inputs = worker.stage_zos_graph_inputs(inputs)
        return inputs

    def _submit_ordinary(self, batch, previous, token_rows):
        engine = self.engine
        positions = [req.computed_len + 1 for req in batch.requests]
        for row, _ in token_rows:
            positions[row] += 1
        kv_positions = torch.tensor(positions, dtype=torch.long)
        capacity = engine.infer_config.scheduler_config.batch_size_per_dp_rank
        positions.extend([0] * (capacity - len(positions)))
        target_stream = torch.npu.current_stream(engine.device)
        prep_stream = self._get_prep_stream(previous)
        with torch.npu.stream(prep_stream) if prep_stream is not None else nullcontext():
            if prep_stream is not None and self.last_dummy_event is not None:
                prep_stream.wait_event(self.last_dummy_event)
            inputs = self._prepare_zos_inputs(batch, positions, token_rows, previous, prep_stream)
            if prep_stream is not None:
                ready = torch.npu.Event()
                ready.record(prep_stream)
        if prep_stream is not None:
            target_stream.wait_event(ready)
        call = engine.main_worker.inference(
            inputs, is_prefill=False, async_call=True, preprocessed=prep_stream is not None,
        )
        self.last_dummy_event = call.completion_event if batch.is_dummy else None
        return {
            "zos_commit": self.state.consume(wait=False),
            "zos_staged": True,
            "zos_target_call": call,
            "zos_batch": batch,
            "zos_kv_positions_cpu": kv_positions,
        }

    def complete(self, staged):
        """Queue ordinary sampling after the scheduler has committed the previous step."""
        engine = self.engine
        call, batch = staged["zos_target_call"], staged["zos_batch"]
        logits = call.output[0] if isinstance(call.output, tuple) else call.output
        tokens, logprobs = engine.sampler.sample_and_gather_logprobs(batch, logits)
        engine._broadcast_sampling_result(tokens, logprobs)
        if not batch.is_dummy:
            self._stage(batch, call, tokens[:len(batch.requests)].clone(), logprobs,
                        kv_len=staged["zos_kv_positions_cpu"])
        engine.profiler.step()
        return {"zos_pending": not batch.is_dummy}

    def _stage(self, batch, call, tokens, logprobs, *, kv_len=None, draft=None):
        # Compiled logits are reusable graph outputs. Keep only the timing events
        # and feedback tensors that have their own storage.
        call.output = None
        tensors = [draft.host_payload if draft is not None else tokens]
        if logprobs is not None:
            tensors.extend((logprobs.logprob_token_ids, logprobs.logprobs_tensors, logprobs.selected_token_ranks))
        done = None
        if draft is None and hasattr(torch.npu, "Event"):
            done = torch.npu.Event()
            done.record()
        host, ready = self.transfer.copy(tensors)
        # Only create views here. The host reads them after the completion event.
        next_ids, accepted, verified = draft.unpack_host(host[0]) if draft is not None else (host[0], None, None)
        self.state.submit(
            request_ids=(req.request_id for req in batch.requests), batch=batch, target_call=call,
            next_tokens=tokens, kv_len=kv_len, draft=draft, infer_time=0.0,
            count_for_timing=self.engine.profiler.timing_ready, completion_event=done,
            host_buffers=host, host_ready_event=ready, host_next_tokens=next_ids,
            host_accepted_num=accepted, host_verified_lens=verified,
            logprobs=type(logprobs)(*host[-3:]) if logprobs is not None else None,
        )

    def commit(self, result: ZosStepState):
        """Commit only staged host values. Active forward metadata belongs to the next step."""
        result.wait_host()
        try:
            # Either the event or a blocking D2H fallback has fenced device outputs.
            completed = result.host_ready_event is not None or result.next_tokens.device.type != "cpu"
            _, result.infer_time = result.target_call.wait(assume_complete=completed)
            if result.draft is not None:
                self.engine.draft_worker.commit_zos_decode(result)
            result.batch.update_requests_from_batch(
                False, result.host_next_tokens, result.infer_time, result.logprobs,
                eos_token_ids=self.engine.eos_token_ids, count_for_timing=result.count_for_timing,
                forward_metadata=ForwardMetaData(kv_len=result.kv_len),
                host_accepted_num=result.host_accepted_num,
                device_time=result.target_call.device_seconds,
            )
        finally:
            self.transfer.release(result.host_buffers)
