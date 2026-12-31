# coding=utf-8
# Adapted from
# https://github.com/deepseek-ai/DeepSpec
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Copyright (c) 2026 The DeepSpec Authors. All rights reserved.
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

"""DSpark speculative draft-model worker."""

import hashlib
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

from executor.core.config import InferenceConfig
from executor.core.model_worker.model_worker import ModelWorker
from executor.utils.forward_metadata import BatchStage, DecodeHistory, get_forward_metadata, set_forward_metadata
from .base_speculative_worker import BaseSpeculativeWorker
from ..engine.sampler import Sampler, SpeculativeRejectionSampler, confident_prefix_lengths
from ..forward_data_info import BaseSpeculativeInfo, Batch, DSparkInfo


TOKEN_DTYPE = torch.int64
PROB_DTYPE = torch.float32
TOKEN_SIZE = torch.empty((), dtype=TOKEN_DTYPE).element_size()
PROB_SIZE = torch.empty((), dtype=PROB_DTYPE).element_size()


@dataclass
class DSparkFeedback:
    """Owned proposal and eager input storage that survive the next graph replay."""

    state: DSparkInfo
    next_tokens: torch.Tensor
    host_payload: torch.Tensor
    starts: torch.Tensor
    input_ids: torch.Tensor
    prefix_ids: Optional[torch.Tensor]
    # The active rows in state.draft_probs are a view of this allocation.
    padded_probs: torch.Tensor | None = None

    def unpack_host(self, payload):
        batch_size = self.next_tokens.shape[0]
        tokens, accepted, verified = payload.split((self.next_tokens.numel(), batch_size, batch_size))
        return tokens.view_as(self.next_tokens), accepted, verified


class DSparkMetadata:
    def __init__(self, draft_len: int, vocab_size: int, *, use_logprobs: bool = False):
        self.shape = (draft_len, vocab_size)
        if any(type(size) is not int or size <= 0 for size in self.shape):
            raise ValueError("DSpark metadata requires positive draft and vocabulary sizes together")
        self.alignment = TOKEN_SIZE
        self.payload_size = (draft_len + 1) * TOKEN_SIZE + draft_len * vocab_size * PROB_SIZE
        self.layout = {
            "format": "dspark_logprobs_v1" if use_logprobs else "dspark_v1",
            "alignment": self.alignment,
            "tensors": [
                {"name": "spec_tokens", "dtype": str(TOKEN_DTYPE), "shape": [draft_len]},
                {"name": "proposal_lens", "dtype": str(TOKEN_DTYPE), "shape": []},
                {"name": "draft_probs", "dtype": str(PROB_DTYPE), "shape": [draft_len, vocab_size]},
            ],
        }

    def read(self, buffer: torch.Tensor) -> DSparkInfo:
        tokens, length, probs = self._views(buffer)
        # The slot is returned to the pool immediately after request restore.
        return DSparkInfo(
            spec_tokens=tokens.clone(),
            proposal_lens=length.clone(),
            draft_probs=probs.clone(),
            # Keep stack-compatible state when new arrivals join running
            # requests. The next target verification overwrites this value.
            accepted_num=length.new_zeros(()),
        )

    def write(self, buffer: torch.Tensor, state: BaseSpeculativeInfo | None) -> None:
        if not isinstance(state, DSparkInfo):
            raise ValueError("DSpark metadata state does not match the registered slot layout")
        tokens, length, probs = self._views(buffer)
        if any(value is None for value in (state.spec_tokens, state.draft_probs, state.proposal_lens)):
            raise ValueError("Incomplete or mismatched DSpark proposal metadata")
        if (
            state.spec_tokens.shape != tokens.shape
            or state.draft_probs.shape != self.shape
            or state.proposal_lens.numel() != 1
        ):
            raise ValueError("Incomplete or mismatched DSpark proposal metadata")
        tokens.copy_(state.spec_tokens)
        length.copy_(state.proposal_lens.reshape(()))
        probs.copy_(state.draft_probs)

    def _views(self, buffer: torch.Tensor):
        draft_len, vocab_size = self.shape
        token_bytes = draft_len * TOKEN_SIZE
        tokens = buffer[:token_bytes].view(TOKEN_DTYPE)
        length = buffer[token_bytes:token_bytes + TOKEN_SIZE].view(TOKEN_DTYPE).reshape(())
        probs = buffer[token_bytes + TOKEN_SIZE:self.payload_size].view(PROB_DTYPE)
        return tokens, length, probs.view(draft_len, vocab_size)


class DSparkWorker(BaseSpeculativeWorker):
    """Generate DSpark blocks with framework-managed proposal KV cache.

    Draft models expose dspark_target_layer_ids, dspark_noise_token_id and
    dspark_block_size. prepare_proposal_inputs converts logical worker inputs
    to model arguments outside execution timing; propose consumes those arguments.
    Decode warm-up uses forward_spec_decode_graph/compiled_forward_spec_decode.
    Target models provide set_auxiliary_hidden_layers and auxiliary_hidden_states.
    Network-specific attention metadata belongs to the draft model, not this worker.
    """

    method = "dspark"
    state_cls = DSparkInfo
    pd_require_matching_parallelism = True
    pd_preserve_prefill_cache = True

    def __init__(
        self,
        infer_config: InferenceConfig,
        device,
    ):
        super().__init__(infer_config, device)
        self.dspark_model_worker = ModelWorker(
            infer_config,
            device,
            is_draft_model=True,
            model_path=infer_config.speculative_config.draft_model_path,
        )
        self.sampler = Sampler(device)
        speculative_config = infer_config.speculative_config
        self.confidence_threshold = speculative_config.confidence_threshold
        self.draft_temperature = speculative_config.draft_temperature

    @property
    def model_worker(self) -> ModelWorker:
        return self.dspark_model_worker

    @property
    def prefill_lookahead_tokens(self) -> int:
        # Reserve space for the first proposal immediately after target prefill.
        return self.next_n

    def build_pd_metadata(self) -> DSparkMetadata:
        return DSparkMetadata(self.next_n, self.model.config.vocab_size, use_logprobs=self._use_draft_logprobs)

    def on_pd_restore(self, request) -> None:
        generator = request.generator
        if isinstance(request.draft_info, DSparkInfo) and generator is not None:
            # P already consumed this request's seed. D needs a distinct,
            # reproducible stream for verification, not the same draws again.
            seed_bytes = f"dspark-decode:{generator.initial_seed()}".encode("ascii")
            decode_seed = hashlib.blake2b(seed_bytes, digest_size=8).digest()
            generator.manual_seed(int.from_bytes(decode_seed, "little"))

    def configure_main_model(self, main_model):
        configure_layers = getattr(main_model, "set_auxiliary_hidden_layers", None)
        if not callable(configure_layers):
            raise TypeError(
                f"DSpark requires {type(main_model).__name__} to implement "
                "set_auxiliary_hidden_layers(layer_ids)."
            )
        configure_layers(self.model.dspark_target_layer_ids)
        self.main_model = main_model
        create_sampler = getattr(self.model, "create_fused_sampler", None)
        self.fused_sampler = create_sampler(self.sampler) if create_sampler else None
        self.speculative_rejection_sampler = self.fused_sampler or SpeculativeRejectionSampler(self.sampler)
        self._sampling_cache_suffix = getattr(self.fused_sampler, "cache_suffix", "")
        self._use_draft_logprobs = getattr(self.fused_sampler, "uses_draft_logprobs", False)
        if self.infer_config.speculative_config.enable_drafter_fused_decode:
            self._fused_buffers = {}
            self.fused_model = self.model.create_fused_dspark_decode(
                main_model, rejection_sampler=self.speculative_rejection_sampler, device=self.device,
            )
            worker = self.model_worker
            tokens = self.fused_model.batch_size * self.next_n
            indices = worker.gen_force_eplb_topk_idx(False, tokens) if worker.force_eplb else None
            self.fused_model.register_buffer("decode_topk_list", indices, persistent=False)

    def warm_up_fused_decode(self, batch: Batch, model_inputs: Dict, main_worker: ModelWorker, eos_token_ids):
        spec_tokens = batch.draft_info.spec_tokens
        off_value, on_value = (float("-inf"), 0.0) if self._use_draft_logprobs else (0.0, 1.0)
        batch.draft_info.draft_probs = torch.full(
            (*spec_tokens.shape, self.model.config.vocab_size), off_value, dtype=torch.float32, device=self.device,
        ).scatter_(-1, spec_tokens.unsqueeze(-1), on_value)
        if self.exe_mode == "npugraph_ex":
            from executor.utils.graph_utils import compile_model_forward

            # Model preprocessing prepares decode resources before the graph call.
            parallel = self.infer_config.parallel_config
            main_namespace = getattr(main_worker.model, "graph_cache_namespace", None)
            self.fused_model.compiled_forward = compile_model_forward(
                self.fused_model.fused_forward, main_worker.infer_config,
                cache_namespace=(f"{main_namespace}/" if main_namespace else "") + (
                    f"fused_dspark/tp{parallel.attn_tp_size}_dp{parallel.attn_dp_size}_ep{parallel.moe_ep_size}_"
                    f"cp{parallel.cp_size}_rank{parallel.global_rank}_b{self.fused_model.batch_size}_n{self.next_n}_"
                    f"markovtp{self.infer_config.speculative_config.markov_lmhead_tp_size}"
                    f"{'_afsplit' if self.fused_model.enable_markov_head_autofuse else ''}"
                    f"{'_zos_v2' if model_inputs['forward_metadata'].zos_active else ''}"
                    f"_temp{self.infer_config.data_config.temperature}_draft{self.draft_temperature}"
                    f"_conf{self.confidence_threshold}{self._sampling_cache_suffix}"
                ),
            )
            if self.fused_model.enable_markov_head_autofuse:
                self.dspark_model_worker.compile_model(
                    decode_q_len=self.next_n,
                    interface_name="forward_spec_decode_graph",
                    compiled_attr="compiled_forward_spec_decode",
                    cache_namespace=(
                        f"fused_dspark_proposal/tp{parallel.attn_tp_size}_dp{parallel.attn_dp_size}_"
                        f"ep{parallel.moe_ep_size}_cp{parallel.cp_size}_rank{parallel.global_rank}_"
                        f"b{self.fused_model.batch_size}_q{self.next_n}_afsplit"
                    ),
                )
        self.fused_decode(batch, model_inputs, main_worker, eos_token_ids)

    def _prepare_fused_inputs(self, batch: Batch, model_inputs: Dict, eos_token_ids, *, zos=False, previous=None):
        """Build fixed-capacity decode inputs and draw per-request noise outside the graph."""
        state = batch.draft_info
        batch_size, draft_len = state.spec_tokens.shape
        vocab_size = self.model.config.vocab_size
        capacity = self.fused_model.batch_size
        if batch_size > capacity:
            raise ValueError(f"Proposal batch {batch_size} exceeds local graph capacity {capacity}")

        def pad(name, tensor, value=0):
            if tensor is not None and batch_size == capacity:
                return tensor
            if name not in self._fused_buffers:
                shape = (capacity, draft_len, vocab_size) if tensor is None else (capacity, *tensor.shape[1:])
                dtype = torch.float32 if tensor is None else tensor.dtype
                self._fused_buffers[name] = torch.full(shape, value, dtype=dtype, device=self.device)
            buffer = self._fused_buffers[name]
            if tensor is not None:
                buffer[:batch_size].copy_(tensor)
                buffer[batch_size:].fill_(value)
            return buffer

        sampling_params = self._sampling_tensors(batch, capacity, vocab_size)
        draft_greedy = (sampling_params["all_greedy"] if self.draft_temperature is None
                        else self.fused_model.fixed_draft_greedy)
        compact = zos and getattr(self.fused_model, "supports_zos_feedback", False)
        greedy = compact and self.fused_sampler is None and sampling_params["all_greedy"] and draft_greedy
        if compact:
            sampling_params["zos_greedy"] = greedy
            sampling_params["zos_defer_stack"] = not draft_greedy

        if batch.is_dummy:
            draft_probs = None if greedy else pad("dummy_probs", None)
            proposal_lens = state.spec_tokens.new_zeros(batch_size)
        else:
            if not greedy and state.draft_probs is None:
                raise ValueError("Fused verification requires the previous draft probabilities.")
            if greedy:
                draft_probs = None
            elif zos and previous is not None and state is previous.state and previous.padded_probs is not None:
                # Same partial batch. The active rows are already in graph order
                # and the unused rows are private to this feedback allocation.
                draft_probs = previous.padded_probs
                draft_probs[batch_size:].zero_()
            else:
                draft_probs = pad("draft_probs", state.draft_probs)
            proposal_lens = self._get_proposal_lens(state, batch_size, draft_len, self.device)
        verify_inputs = {
            "draft_tokens": pad("draft_tokens", state.spec_tokens),
            "draft_probs": draft_probs,
            "proposal_lens": pad("proposal_lens", proposal_lens),
            "observes_eos": self.speculative_rejection_sampler.observes_eos_mask(
                batch, capacity, self.device, sampler=self.sampler,
            ),
            "eos_token_ids": tuple(sorted(eos_token_ids)),
        }
        if self.fused_sampler is None:
            accept_draw = self.sampler.fill_random_by_request(
                torch.empty((batch_size, draft_len), dtype=torch.float32, device=self.device), batch, "uniform")
            replacement_noise = self.sampler.fill_random_by_request(
                torch.empty((batch_size, vocab_size), dtype=torch.float32, device=self.device), batch, "exponential")
            # Advance request RNGs even when greedy verification can skip the broadcasts.
            if not sampling_params["all_greedy"]:
                self._broadcast_sampling_noise(accept_draw, replacement_noise)
            if not greedy:
                verify_inputs["draws"] = (
                    pad("accept_draw", accept_draw, 1), pad("replacement_noise", replacement_noise, 1),
                )
        noise = self._proposal_sample_noise(batch, batch_size, vocab_size, draft_greedy)
        draft_inputs = {
            "attn_metadata": self.model.prepare_fused_dspark_metadata(model_inputs["forward_metadata"]),
            "sample_noise": None if noise is None else pad("sample_noise", noise, 1),
            "cur_topk_list": self.fused_model.decode_topk_list,
        }
        active = 0 if batch.is_dummy else batch_size
        if zos and active in (0, capacity):
            key = "inactive_mask" if batch.is_dummy else "active_mask"
            if key not in self._fused_buffers:
                self._fused_buffers[key] = self.fused_model.request_rows < active
            active_requests = self._fused_buffers[key]
        else:
            active_requests = self.fused_model.request_rows < active
        return model_inputs, verify_inputs, sampling_params, draft_inputs, active_requests

    def _prepare_decode_call(self, batch, model_inputs, main_worker, eos_token_ids, *, previous=None):
        prepared = main_worker.prepare_model_inputs(model_inputs, is_prefill=False)
        # Model preprocessing consumes request-specific history outside the graph.
        metadata = prepared["forward_metadata"]
        zos = metadata.zos_active
        if zos:
            metadata.decode_history = None
            metadata.zos_active = False
        return self._prepare_fused_inputs(batch, prepared, eos_token_ids, zos=zos, previous=previous)

    def fused_decode(self, batch: Batch, model_inputs: Dict, main_worker: ModelWorker,
                     eos_token_ids, count_for_timing=False):
        """Execute the combined target/verification/proposal entry, then commit request state."""
        inputs = self._prepare_decode_call(batch, model_inputs, main_worker, eos_token_ids)
        # ZOS warmup must use the same output contract as subsequent replays.
        decode = self._decode_for_feedback if inputs[2].get("zos_defer_stack") else self.fused_model.decode
        output, infer_time = main_worker.execute_model_call(decode, *inputs)
        actual_batch = batch.draft_info.spec_tokens.shape[0]
        if actual_batch < self.fused_model.batch_size:
            output = {name: tensor[:actual_batch] if tensor is not None else None for name, tensor in output.items()}

        state = batch.draft_info
        state.accepted_num = output["accepted_num"]
        self._update_verification_metrics(batch, state.accepted_num, output["verified_proposal_lens"], count_for_timing)
        state.is_prefill = False
        state.spec_tokens = output["spec_tokens"]
        state.draft_probs = output["draft_probs"]
        state.proposal_lens = output["next_proposal_lens"]
        logprobs = self.sampler.gather_logprobs_for_tokens(batch, output["target_logits"], output["next_tokens"])
        return output["next_tokens"], output["target_logits"], logprobs, infer_time

    def _stack_zos_proposals(self, batch, previous, row_pairs):
        """Combine continuing and newly admitted requests without stale acceptance counts."""
        active = dict(row_pairs)
        states = [previous.state.select(active[i]) if i in active else req.draft_info
                  for i, req in enumerate(batch.requests)]
        # A previously all-greedy row can join a mixed batch after a phase change.
        # Only then does generic rejection sampling need its dense one-hot distribution.
        can_compact = (
            self.fused_sampler is None and getattr(self.fused_model, "supports_zos_feedback", False)
            and (self.draft_temperature is None or self.fused_model.fixed_draft_greedy)
        )
        compact_rows = [
            can_compact and self.sampler.is_greedy_temperature(req.sampling_params.temperature)
            for req in batch.requests
        ]
        greedy = all(compact_rows)
        proposals = []
        for compact, state in zip(compact_rows, states):
            probs = None if greedy else state.draft_probs
            if not greedy and probs is None:
                if not compact:
                    raise ValueError("Missing draft distribution for non-greedy verification.")
                ids = state.spec_tokens
                probs = ids.new_zeros((ids.numel(), self.model.config.vocab_size), dtype=PROB_DTYPE)
                probs.scatter_(1, ids[:, None], 1.0)
            proposals.append(DSparkInfo(
                spec_tokens=state.spec_tokens, draft_probs=probs, proposal_lens=state.proposal_lens,
            ))
        return DSparkInfo.stack(proposals)

    def prepare_zos_decode(self, batch, previous, row_pairs, to_device):
        """Feed device acceptance directly into the next fixed-width verification."""
        size = len(batch.requests)
        history = DecodeHistory(row_pairs=row_pairs)
        if batch.is_dummy:
            if "idle" not in self._fused_buffers:
                self._fused_buffers["idle"] = torch.zeros((1, self.next_n + 1), dtype=TOKEN_DTYPE, device=self.device)
                self._fused_buffers["idle_kv"] = torch.ones(1, dtype=TOKEN_DTYPE, device=self.device)
            idle = self._fused_buffers["idle"]
            batch.draft_info = DSparkInfo(spec_tokens=idle[:, 1:])
            batch.input_ids = idle[:, 0]
            # The scheduler's dummy request has one computed token.
            set_forward_metadata(kv_len=self._fused_buffers["idle_kv"])
            return batch.input_ids, history

        identity = (previous is not None and len(row_pairs) == size == previous.next_tokens.shape[0]
                    and all(row == old for row, old in row_pairs))
        if row_pairs:
            if identity:
                accepted = previous.state.accepted_num
                next_tokens, starts = previous.next_tokens, previous.starts
            else:
                history.rows, history.previous_rows = to_device(
                    torch.tensor(row_pairs, dtype=TOKEN_DTYPE).T.contiguous()
                )
                accepted = previous.state.accepted_num.index_select(0, history.previous_rows)
                next_tokens = previous.next_tokens.index_select(0, history.previous_rows)
                starts = previous.starts.index_select(0, history.previous_rows)
            history.accepted_num = accepted
            history.input_ids, history.prefix_ids = previous.input_ids, previous.prefix_ids
            seeds = next_tokens.gather(1, accepted[:, None]).squeeze(1)
            # The verification builder consumes the position before the next seed.
            kv_len = starts + accepted

        if len(row_pairs) == size:
            batch.draft_info = previous.state if identity else previous.state.select_rows(history.previous_rows)
        else:
            batch.draft_info = self._stack_zos_proposals(batch, previous, row_pairs)
            initial = [[req.computed_len for req in batch.requests],
                       [req.get_last_token_id() for req in batch.requests]]
            positions, tokens = to_device(torch.tensor(initial, dtype=TOKEN_DTYPE))
            if row_pairs:
                positions.index_copy_(0, history.rows, kv_len)
                tokens.index_copy_(0, history.rows, seeds)
            kv_len, seeds = positions, tokens
        batch.input_ids = seeds
        set_forward_metadata(kv_len=kv_len)
        return seeds, history

    def _decode_for_feedback(self, *inputs):
        """Materialize step distributions once, outside replay-owned storage."""
        output = self.fused_model.decode(*inputs)
        probs = output["draft_probs"]
        if isinstance(probs, tuple):
            # The graph returns K columns. This replaces its original stack and
            # gives the next verification independent storage without a clone.
            return {**output, "draft_probs": torch.stack(probs, dim=1)}
        if probs is not None:
            # A backend returning a dense graph output still needs a snapshot.
            return {**output, "draft_probs": probs.clone()}
        return output

    def fused_decode_async(
        self, batch: Batch, model_inputs: Dict, main_worker: ModelWorker, eos_token_ids,
        *, previous: DSparkFeedback | None = None,
    ):
        """Submit the same decode entry as synchronous execution, including split AutoFuse."""
        inputs = self._prepare_decode_call(batch, model_inputs, main_worker, eos_token_ids, previous=previous)
        model_inputs = inputs[0]
        decode = self.fused_model.decode if batch.is_dummy else self._decode_for_feedback
        call = main_worker.execute_model_call_async(decode, *inputs)
        if batch.is_dummy:
            return call, None, None

        size = len(batch.requests)
        output = call.output
        tokens = output["next_tokens"][:size]
        logprobs = self.sampler.gather_logprobs_for_tokens(batch, output["target_logits"][:size], tokens)
        # Snapshot small graph outputs in one contiguous allocation. Only the
        # first three fields need to cross to the host.
        spec = output["spec_tokens"][:size]
        packed = torch.cat((
            tokens.reshape(-1), output["accepted_num"][:size], output["verified_proposal_lens"][:size],
            spec.reshape(-1), output["next_proposal_lens"][:size],
        ))
        host_size = tokens.numel() + 2 * size
        payload, spec_ids, lens = packed.split((host_size, spec.numel(), size))
        next_tokens, accepted, _ = payload.split((tokens.numel(), size, size))
        probs = output["draft_probs"]
        state = DSparkInfo(
            accepted_num=accepted, spec_tokens=spec_ids.view_as(spec), proposal_lens=lens,
            draft_probs=probs[:size] if probs is not None else None,
        )
        get_prefix = getattr(main_worker.model, "decode_prefix_ids", None)
        prefix = get_prefix(model_inputs) if get_prefix else None
        width = self.next_n + 1
        # These are fresh eager inputs, not captured outputs or graph staging buffers.
        feedback = DSparkFeedback(
            state, next_tokens.view_as(tokens), payload,
            model_inputs["position_ids"].reshape(-1, width)[:size, 0],
            model_inputs["input_ids"].reshape(-1, width)[:size],
            prefix[:size] if prefix is not None else None,
            padded_probs=probs if probs is not None and size < probs.shape[0] else None,
        )
        return call, feedback, logprobs

    def commit_zos_decode(self, result):
        """Count verified tokens before replacing this batch's proposal."""
        self._update_verification_metrics(
            result.batch, result.host_accepted_num, result.host_verified_lens, result.count_for_timing,
        )
        result.batch.draft_info = result.draft.state

    def warm_up_prefill(
        self,
        input_ids: torch.Tensor,
        seq_lens: torch.Tensor,
        model_inputs: Dict,
        prev_hidden_states: Dict[str, torch.Tensor],
    ) -> None:
        """Warm DSpark proposal prefill using framework-managed PA cache."""
        batch_size = seq_lens.numel()
        warmup_batch = Batch(
            batch_stage=BatchStage.PREFILL,
            input_ids=input_ids,
            seq_lens=seq_lens,
        )
        warmup_batch.draft_info = DSparkInfo()
        # Match DeepSpec: target prefill supplies the current token and hidden
        # context, then DSpark initializes its cache and proposes immediately.
        main_next_tokens = input_ids.new_zeros((batch_size, 1))
        accepted_num = torch.zeros(batch_size, dtype=torch.int64, device=self.device)
        self.inference(
            batch=warmup_batch,
            main_next_tokens=main_next_tokens,
            accepted_num=accepted_num,
            model_inputs_main=model_inputs,
            prev_hidden_states=prev_hidden_states,
        )

    def build_main_warmup_batch(self, input_ids: torch.Tensor) -> Batch:
        """Build the fixed-width proposal block used by real main-model decode."""
        batch_size = input_ids.shape[0]
        spec_tokens = input_ids.new_zeros((batch_size, self.next_n))
        batch = Batch(
            batch_stage=BatchStage.DECODE,
            input_ids=input_ids,
        )
        batch.draft_info = DSparkInfo(
            spec_tokens=spec_tokens,
        )
        return batch

    def warm_up_decode(self, model_inputs: Dict, main_output) -> None:
        logits, prev_hidden_states = main_output
        if self.exe_mode in ["ge_graph", "npugraph_ex"]:
            self.dspark_model_worker.compile_model(
                decode_q_len=self.next_n,
                interface_name="forward_spec_decode_graph",
                compiled_attr="compiled_forward_spec_decode",
                cache_namespace=(
                    f"{type(self.model).__name__}/proposal_q{self.next_n}"
                    f"{'_afsplit' if getattr(self.model, 'enable_autofuse', False) else ''}"
                    f"{self._sampling_cache_suffix}"
                ),
            )
        batch_size = logits.shape[0]
        # Match the regular verification path: every logit position predicts the
        # token that follows the corresponding main-model input. With a full
        # verification block, accepted_num=0 below selects position zero together
        # with its matching hidden state and position metadata.
        main_next_tokens = torch.argmax(logits, dim=-1)
        warmup_batch = Batch(
            batch_stage=BatchStage.DECODE,
            input_ids=main_next_tokens[:, 0],
        )
        warmup_batch.draft_info = DSparkInfo(
            spec_tokens=main_next_tokens.new_empty(batch_size, 0),
        )
        accepted_num = torch.zeros(batch_size, dtype=torch.int64, device=self.device)
        self.inference(
            batch=warmup_batch,
            main_next_tokens=main_next_tokens,
            accepted_num=accepted_num,
            model_inputs_main=model_inputs,
            prev_hidden_states=prev_hidden_states,
        )

    def _sampling_tensors(
        self,
        batch: Batch,
        batch_size: int,
        vocab_size: int,
        *,
        temperature_override: float | None = None,
    ):
        params = self.sampler.build_sampling_tensors(
            batch,
            batch_size,
            vocab_size,
            default_temperature=self.infer_config.data_config.temperature,
            default_top_p=self.infer_config.data_config.top_p,
            default_top_k=self.infer_config.data_config.top_k,
            temperature_override=temperature_override,
        )
        if self.fused_sampler is not None:
            self.fused_sampler.prepare_inputs(batch, params, self._broadcast_sampling_noise)
        return params

    def _proposal_sample_noise(
        self,
        batch: Batch,
        batch_size: int,
        vocab_size: int,
        all_greedy: bool,
    ) -> Optional[torch.Tensor]:
        if all_greedy or self.fused_sampler is not None:
            return None
        noise = torch.empty(
            batch_size,
            self.next_n,
            vocab_size,
            dtype=torch.float32,
            device=self.device,
        )
        self.sampler.fill_random_by_request(noise, batch, "exponential")
        self._broadcast_sampling_noise(noise)
        return noise

    def _broadcast_sampling_noise(self, *tensors: torch.Tensor) -> None:
        if self.infer_config.parallel_config.attn_tp_size > 1:
            comm_manager = self.model_worker.comm_manager
            attn_tp_group = comm_manager.get_group("attn_tp_group")
            attn_tp_src = (
                self.infer_config.parallel_config.global_rank
                - comm_manager.get_rank("attn_tp_group")
            )
            for tensor in tensors:
                torch.distributed.broadcast(tensor, src=attn_tp_src, group=attn_tp_group)

    def _verify_decode_tokens(
        self,
        batch: Batch,
        spec_tokens: torch.Tensor,
        main_next_tokens: torch.Tensor,
        target_logits: Optional[torch.Tensor],
        eos_token_ids=None,
    ):
        """Verify stochastic DSpark proposals while preserving the target distribution."""
        batch_size = batch.input_ids.shape[0]
        draft_len = spec_tokens.shape[-1]

        if batch.is_dummy:
            # Idle DP ranks have no proposal distribution, but must still run
            # target and draft forwards to match the active ranks' collectives.
            accepted_num = spec_tokens.new_zeros(batch_size, dtype=torch.int64)
            proposal_lens = torch.zeros_like(accepted_num)
            return accepted_num, main_next_tokens, proposal_lens

        state = batch.draft_info
        proposal_lens = self._get_proposal_lens(
            state, batch_size, draft_len, spec_tokens.device,
        )
        if target_logits is None or state.draft_probs is None:
            raise RuntimeError(
                "Rejection sampling requires both target logits and draft probabilities."
            )

        target_logits = target_logits[:batch_size]
        target_sampling = self._sampling_tensors(
            batch, batch_size, target_logits.shape[-1],
        )
        draft_probs = state.draft_probs[:, :draft_len, :]
        if self.fused_sampler is not None:
            result = self.fused_sampler.sample_logits(
                target_logits[:, :draft_len + 1], target_sampling, batch=batch, draft_tokens=spec_tokens,
                draft_probs=draft_probs, fallback_tokens=main_next_tokens, proposal_lens=proposal_lens,
                eos_token_ids=eos_token_ids,
            )
            return result.accepted_num, result.output_tokens, result.proposal_lens

        target_probs = self.sampler.logits_to_probs(
            target_logits[:, :draft_len + 1, :],
            target_sampling,
        )
        result = self.speculative_rejection_sampler.sample(
            batch=batch,
            draft_tokens=spec_tokens,
            draft_probs=draft_probs,
            target_probs=target_probs,
            fallback_tokens=main_next_tokens,
            proposal_lens=proposal_lens,
            eos_token_ids=eos_token_ids,
        )
        return result.accepted_num, result.output_tokens, result.proposal_lens

    def requires_target_sample(self, batch: Batch) -> bool:
        spec_tokens = batch.draft_info.spec_tokens if batch.draft_info is not None else None
        return (
            batch.is_prefill
            or spec_tokens is None
            or spec_tokens.shape[-1] == 0
        )

    @staticmethod
    def _get_proposal_lens(
        state: DSparkInfo,
        batch_size: int,
        draft_len: int,
        device,
    ) -> torch.Tensor:
        if state.proposal_lens is None:
            return torch.full((batch_size,), draft_len, dtype=torch.int64, device=device)
        proposal_lens = state.proposal_lens.to(device=device, dtype=torch.int64).reshape(-1)
        return proposal_lens.clamp(min=0, max=draft_len)

    @staticmethod
    def _pack_prefill_to_dense(tensor: torch.Tensor, seq_lens: torch.Tensor, pad_value: int = 0):
        """Restore packed prefill tensors to a dense [batch, seq, ...] context layout."""
        batch_size = seq_lens.numel()
        max_seq_len = int(seq_lens.max().item())
        dense = tensor.new_full((batch_size, max_seq_len, *tensor.shape[1:]), pad_value)
        start = 0
        for batch_idx, seq_len_tensor in enumerate(seq_lens):
            seq_len = int(seq_len_tensor.item())
            dense[batch_idx, :seq_len] = tensor[start:start + seq_len]
            start += seq_len
        return dense

    @staticmethod
    def _select_committed_context(
        target_hidden_states: torch.Tensor,
        target_hidden_positions: torch.Tensor,
        accepted_num: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Keep only tokens committed by verification while preserving decode graph shape."""
        batch_size, main_len = target_hidden_positions.shape
        accepted_len = (accepted_num.to(target_hidden_positions.device).to(torch.long) + 1).clamp(
            min=1,
            max=main_len,
        )
        token_idx = torch.arange(main_len, device=target_hidden_positions.device).view(1, main_len)
        valid_mask = token_idx < accepted_len.view(batch_size, 1)
        target_hidden_states = torch.where(
            valid_mask.unsqueeze(-1),
            target_hidden_states,
            torch.zeros_like(target_hidden_states),
        )
        target_hidden_positions = torch.where(
            valid_mask,
            target_hidden_positions,
            target_hidden_positions.new_full(target_hidden_positions.shape, -1),
        )
        return target_hidden_states, target_hidden_positions

    def _confident_prefix_lengths(
        self,
        confidence: Optional[torch.Tensor],
        spec_tokens: torch.Tensor,
    ) -> Tuple[torch.Tensor, int]:
        # Confidence defines a request-local valid prefix inside the fixed-width
        # verification block used by the target graph.
        batch_size = spec_tokens.shape[0]
        max_tokens = min(int(self.next_n), int(spec_tokens.shape[1]))
        if max_tokens == 0:
            proposal_lens = torch.zeros(batch_size, dtype=torch.int64, device=spec_tokens.device)
        elif self.confidence_threshold <= 0.0:
            proposal_lens = torch.full(
                (batch_size,),
                max_tokens,
                dtype=torch.int64,
                device=spec_tokens.device,
            )
        elif confidence is None:
            proposal_lens = torch.zeros(batch_size, dtype=torch.int64, device=spec_tokens.device)
        else:
            proposal_lens = confident_prefix_lengths(confidence, max_tokens, self.confidence_threshold)

        # Keep one fixed verification bucket. proposal_lens masks each request's
        # valid prefix, so confidence changes never require a device-to-host
        # synchronization or rank-dependent graph selection in the decode path.
        return proposal_lens, max_tokens

    def get_main_model_inputs(self, input_ids, batch):
        """Build main-model verification inputs when draft state is available."""
        draft_info = batch.draft_info if batch is not None else None
        if draft_info is None or draft_info.spec_tokens is None:
            return None

        draft_info.spec_tokens = draft_info.spec_tokens.to(self.device)
        spec_tokens = draft_info.spec_tokens
        q_len = spec_tokens.shape[-1] + 1
        return self._build_main_verification_inputs(input_ids, spec_tokens, q_len)

    def inference(
        self,
        batch: Batch,
        main_next_tokens: torch.Tensor,
        accepted_num: torch.Tensor,
        model_inputs_main: Dict,
        prev_hidden_states: Dict[str, torch.Tensor],
        num_repeats: int = 1,
    ):
        """Generate one proposal using the BaseSpeculativeWorker input contract.

        accepted_num selects committed hidden states, the new seed and KV length.
        prev_hidden_states contains the target auxiliary_hidden_states dictionary.
        Mutates batch.draft_info with this round's acceptance and next round's
        token/probability/length state; returns one execution duration in seconds.
        """
        if not batch.draft_info:
            batch.draft_info = DSparkInfo()
        batch.draft_info.accepted_num = accepted_num
        batch.draft_info.is_prefill = batch.is_prefill
        batch.draft_info.spec_tokens = None

        target_hidden_states = None
        # A target model may return both normal and proposal-specific hidden
        # states. The latter are consumed only by the
        # proposal model, so they are unpacked here instead of leaking into MTP.
        if isinstance(prev_hidden_states, dict):
            target_hidden_states = prev_hidden_states.get("auxiliary_hidden_states")
        if target_hidden_states is None:
            raise RuntimeError("DSpark requires auxiliary_hidden_states from the main model.")
        if batch.is_prefill:
            input_ids = batch.input_ids.to(self.device)
            proposal_input_ids, target_hidden_states, target_hidden_positions = \
                self._build_prefill_proposal_inputs(batch, input_ids, model_inputs_main, target_hidden_states)
        else:
            proposal_input_ids, target_hidden_states, target_hidden_positions = \
                self._build_decode_proposal_inputs(
                    main_next_tokens,
                    accepted_num,
                    model_inputs_main,
                    target_hidden_states,
                )
        proposal_kv_len = self._get_proposal_kv_len(
            batch,
            accepted_num,
            model_inputs_main,
        )
        # The worker owns request-level state; the model receives only tensors
        # required to initialize cache or generate the next proposal block.
        proposal_inputs = {
            "input_ids": proposal_input_ids,
            "is_prefill": batch.is_prefill,
            "kv_len": proposal_kv_len,
            "target_hidden_positions": target_hidden_positions,
        }
        # DeepSpec creates the first proposal immediately after target prefill.
        # Sampling inputs are therefore required in both prefill and decode.
        draft_model = self.dspark_model_worker.model
        sampling_params = self._sampling_tensors(
            batch,
            proposal_input_ids.shape[0],
            draft_model.config.vocab_size,
            temperature_override=self.draft_temperature,
        )
        proposal_inputs["sampling_params"] = sampling_params
        proposal_inputs["sample_noise"] = self._proposal_sample_noise(
            batch,
            proposal_input_ids.shape[0],
            draft_model.config.vocab_size,
            sampling_params["all_greedy"],
        )
        proposal_model_worker = self.dspark_model_worker
        if proposal_model_worker.force_eplb:
            if batch.is_prefill:
                proposal_tokens = (
                    proposal_input_ids.shape[0]
                    * int(draft_model.dspark_block_size)
                )
                proposal_model_worker.prefill_topk_list = (
                    proposal_model_worker.gen_force_eplb_topk_idx(
                        is_prefill=False,
                        total_tokens=proposal_tokens,
                    )
                )

                proposal_inputs["cur_topk_list"] = proposal_model_worker.prefill_topk_list
            else:
                if proposal_model_worker.decode_topk_list is None:
                    # Force EPLB counts logical proposal positions. HC lanes are
                    # handled inside the proposal MoE.
                    proposal_tokens = (
                        proposal_input_ids.shape[0]
                        * int(draft_model.dspark_block_size)
                    )
                    proposal_model_worker.decode_topk_list = (
                        proposal_model_worker.gen_force_eplb_topk_idx(
                            is_prefill=False,
                            total_tokens=proposal_tokens,
                        )
                    )
                proposal_inputs["cur_topk_list"] = proposal_model_worker.decode_topk_list
        prepared_inputs = self._prepare_proposal_inputs(
            proposal_inputs,
            proposal_input_ids if not batch.is_prefill else main_next_tokens,
            target_hidden_states,
        )
        infer_times = []
        repeat_count = max(1, num_repeats) if batch.is_prefill else 1
        for _ in range(repeat_count):
            proposal, infer_time = self.dspark_model_worker.execute_model_call(
                self.model.propose, prepared_inputs,
            )
            infer_times.append(infer_time)
        self._update_draft_info_from_proposal(
            batch, proposal_input_ids, proposal, sampling_params,
        )
        return infer_times

    def _build_prefill_proposal_inputs(
        self,
        batch: Batch,
        input_ids: torch.Tensor,
        model_inputs_main: Dict,
        target_hidden_states: torch.Tensor,
    ):
        if batch.seq_lens is None:
            raise RuntimeError("seq_lens is required for draft prefill.")
        # Main prefill uses packed tokens. Restore batch rows and let the
        # proposal model populate its framework SlidingWindow KV entries.
        seq_lens = batch.seq_lens.to(device=self.device, dtype=torch.long)
        target_hidden_states = target_hidden_states.to(self.device).view(-1, target_hidden_states.shape[-1])
        cp_metadata = getattr(model_inputs_main.get("forward_metadata"), "cp_metadata", None)
        if getattr(self.main_model.model, "enable_ced_prefill_tail", False):
            # CED hands over the packed tail window (last sliding_window tokens per
            # request) for both non-CP and CP; the packed rows are re-grouped by
            # per-request tail length.
            return self._build_prefill_proposal_tails_packed(input_ids, seq_lens, target_hidden_states)
        if cp_metadata is not None and cp_metadata.enabled:
            # Prefill CP splits the prompt across ranks, so the main model hands over only the
            # sliding window each request ends with. Everything else follows that tail.
            return self._build_prefill_proposal_tails(input_ids, seq_lens, target_hidden_states)
        total_tokens = int(seq_lens.sum().item())
        input_ids = input_ids.view(-1)[:total_tokens]
        position_ids = model_inputs_main["position_ids"].to(self.device).view(-1)[:total_tokens]
        proposal_input_ids = self._pack_prefill_to_dense(input_ids, seq_lens)
        target_hidden_states = self._pack_prefill_to_dense(target_hidden_states[:total_tokens], seq_lens)
        target_hidden_positions = self._pack_prefill_to_dense(position_ids, seq_lens, pad_value=-1)
        return proposal_input_ids, target_hidden_states, target_hidden_positions

    def _build_prefill_proposal_tails(
        self,
        input_ids: torch.Tensor,
        seq_lens: torch.Tensor,
        target_hidden_states: torch.Tensor,
    ):
        """Assemble the proposal inputs from the per-request tail window handed over by prefill CP."""
        window = self.main_model.cp_prefill_tail_tokens
        tail_lens = seq_lens.clamp(max=window)
        input_ids = input_ids.view(-1)
        id_tails, position_tails, start = [], [], 0
        for seq_len, tail_len in zip(seq_lens.tolist(), tail_lens.tolist()):
            id_tails.append(input_ids[start + seq_len - tail_len:start + seq_len])
            position_tails.append(torch.arange(
                seq_len - tail_len, seq_len, device=self.device, dtype=torch.long))
            start += seq_len
        target_hidden_states = torch.cat([
            target_hidden_states[request * window:request * window + tail_len]
            for request, tail_len in enumerate(tail_lens.tolist())
        ], dim=0)
        return (
            self._pack_prefill_to_dense(torch.cat(id_tails, dim=0), tail_lens),
            self._pack_prefill_to_dense(target_hidden_states, tail_lens),
            self._pack_prefill_to_dense(torch.cat(position_tails, dim=0), tail_lens, pad_value=-1),
        )

    def _build_prefill_proposal_tails_packed(
        self,
        input_ids: torch.Tensor,
        seq_lens: torch.Tensor,
        target_hidden_states: torch.Tensor,
    ):
        """Assemble proposal inputs from the CED packed tail.

        Prefill CP hands over a window-padded ``[bsz * window, H]`` tail, while CED
        hands over a packed ``[sum(min(l, window)), H]`` tail in request order. Both
        slice the same per-request trailing window; only the hidden-state layout
        differs, so the packed rows are re-grouped by ``tail_lens`` here.
        """
        window = self.main_model.model.ced_tail_len
        tail_lens = seq_lens.clamp(max=window)
        input_ids = input_ids.view(-1)
        id_tails, position_tails, hidden_tails = [], [], []
        id_start, hidden_start = 0, 0
        for seq_len, tail_len in zip(seq_lens.tolist(), tail_lens.tolist()):
            id_tails.append(input_ids[id_start + seq_len - tail_len:id_start + seq_len])
            position_tails.append(torch.arange(
                seq_len - tail_len, seq_len, device=self.device, dtype=torch.long))
            hidden_tails.append(target_hidden_states[hidden_start:hidden_start + tail_len])
            id_start += seq_len
            hidden_start += tail_len
        return (
            self._pack_prefill_to_dense(torch.cat(id_tails, dim=0), tail_lens),
            self._pack_prefill_to_dense(torch.cat(hidden_tails, dim=0), tail_lens),
            self._pack_prefill_to_dense(torch.cat(position_tails, dim=0), tail_lens, pad_value=-1),
        )

    def _build_decode_proposal_inputs(
        self,
        main_next_tokens: torch.Tensor,
        accepted_num: torch.Tensor,
        model_inputs_main: Dict,
        target_hidden_states: torch.Tensor,
    ):
        batch_size, main_len = main_next_tokens.shape
        target_hidden_positions = model_inputs_main["position_ids"].to(self.device).reshape(
            -1, main_len,
        )[:batch_size]
        batch_size, main_len = target_hidden_positions.shape
        # Only the seed and accepted draft inputs have committed target hidden
        # states. The new seed predicted by verification is processed next round.
        target_hidden_states = target_hidden_states.to(self.device).reshape(
            -1, main_len, target_hidden_states.shape[-1],
        )[:batch_size]
        target_hidden_states, target_hidden_positions = self._select_committed_context(
            target_hidden_states,
            target_hidden_positions,
            accepted_num,
        )
        # Prefill already produces a proposal, so regular decode verifies N+1
        # inputs. Padding also accommodates an empty-proposal warm-up state.
        target_context_len = self.next_n + 1
        target_hidden_states = self._pad_seq_len_to_size(
            target_hidden_states,
            target_context_len,
        )
        target_hidden_positions = self._pad_seq_len_to_size(
            target_hidden_positions,
            target_context_len,
            pad_value=-1,
        )
        committed_idx = accepted_num.to(device=self.device, dtype=torch.long).clamp(
            min=0,
            max=main_next_tokens.shape[1] - 1,
        )
        proposal_input_ids = main_next_tokens.gather(1, committed_idx.view(-1, 1)).to(self.device)
        return proposal_input_ids, target_hidden_states, target_hidden_positions

    def _get_proposal_kv_len(
        self,
        batch: Batch,
        accepted_num: torch.Tensor,
        model_inputs_main: Dict,
    ) -> torch.Tensor:
        """Return the committed position that starts the next proposal.

        A proposal call materializes the complete draft block in its physical
        cache. Rejected draft tokens must not advance the logical cursor, so
        derive the next length from target verification positions and the
        accepted prefix instead of continuing from a draft-cache tail.
        """
        metadata_kv_len = get_forward_metadata().kv_len
        if batch.is_prefill:
            cp_metadata = getattr(model_inputs_main.get("forward_metadata"), "cp_metadata", None)
            if cp_metadata is not None and cp_metadata.enabled:
                # Forward metadata has been narrowed to the requests this rank owns, while the
                # draft prefills the whole batch.
                return batch.seq_lens.to(self.device) - 1
            return metadata_kv_len

        verify_positions = model_inputs_main["position_ids"].to(
            device=self.device,
            dtype=torch.long,
        ).reshape(-1, self.next_n + 1)[:accepted_num.shape[0]]
        accepted_num = accepted_num.to(device=self.device, dtype=torch.long).reshape(-1)
        committed_source_pos = verify_positions.gather(
            1,
            accepted_num.clamp(max=verify_positions.shape[1] - 1).view(-1, 1),
        ).squeeze(1)
        # The selected target logit predicts the next committed token. Convert
        # its zero-based source position to the cache length after that token.
        return committed_source_pos + 2

    def _update_draft_info_from_proposal(
        self,
        batch: Batch,
        proposal_input_ids: torch.Tensor,
        proposal: Dict,
        sampling_params: Dict[str, torch.Tensor | bool],
    ):
        """Store proposal outputs required by target verification and the next step."""
        batch_size = proposal_input_ids.shape[0]
        state = batch.draft_info
        if batch.is_prefill:
            state.accepted_num = torch.zeros(batch_size, dtype=torch.int64, device=self.device)
            state.is_prefill = False

        proposal_lens, verify_len = self._confident_prefix_lengths(
            proposal.get("confidence"),
            proposal["spec_tokens"],
        )
        state.proposal_lens = proposal_lens
        state.spec_tokens = proposal["spec_tokens"][:, :verify_len]
        if verify_len > 0:
            if "draft_probs" in proposal:
                state.draft_probs = proposal["draft_probs"][:, :verify_len]
            else:
                state.draft_probs = self.sampler.logits_to_probs(proposal["logits"][:, :verify_len], sampling_params)
        else:
            state.draft_probs = None

        cp_metadata = get_forward_metadata().cp_metadata
        if batch.is_prefill and cp_metadata is not None and cp_metadata.enabled:
            # The proposal runs on the whole batch so every rank enters the draft
            # collectives with the same shape. Only the selected rows become state.
            batch.draft_info = state.select_rows(cp_metadata.output_request_indices)

    def _prepare_proposal_inputs(self, input_dict, main_next_tokens, target_hidden_states):
        """Prepare DSpark tokens and logical positions before model-specific metadata."""
        target_hidden_positions = input_dict.get("target_hidden_positions")
        if target_hidden_positions is None:
            raise ValueError("DSpark proposal requires target hidden positions.")
        is_prefill = input_dict.get("is_prefill", False)
        model_inputs = self._prepare_model_inputs(
            input_dict["input_ids"], input_dict.get("kv_len"),
        )
        stable_main_next_tokens = torch.empty(
            (main_next_tokens.shape[0], 1),
            dtype=main_next_tokens.dtype,
            device=main_next_tokens.device,
        )
        stable_main_next_tokens.copy_(main_next_tokens[:, :1])
        draft_input_ids = stable_main_next_tokens.new_full(
            (main_next_tokens.shape[0], self.next_n), self.model.dspark_noise_token_id)
        draft_input_ids[:, :1] = stable_main_next_tokens
        target_hidden_states = target_hidden_states.contiguous()
        target_hidden_positions = target_hidden_positions.contiguous()
        last_context_pos = target_hidden_positions.to(torch.long).max(dim=1).values
        draft_offsets = torch.arange(
            self.next_n, device=target_hidden_states.device, dtype=torch.long,
        ).view(1, self.next_n)
        draft_positions = last_context_pos.view(-1, 1) + 1 + draft_offsets
        prepared = {
            "input_ids": draft_input_ids,
            "main_hidden": target_hidden_states,
            "target_hidden_positions": target_hidden_positions,
            "draft_positions": draft_positions,
            "is_prefill": is_prefill,
            "main_next_tokens": stable_main_next_tokens,
            "cur_topk_list": input_dict.get("cur_topk_list"),
            "sampling_params": input_dict.get("sampling_params"),
            "sample_noise": input_dict.get("sample_noise"),
        }
        return self.model.prepare_proposal_inputs(prepared, model_inputs)

    def _prepare_model_inputs(self, input_ids: torch.Tensor, kv_len: Optional[torch.Tensor]) -> Dict:
        """Normalize context token positions without assuming an attention backend."""
        batch_size, seq_len = input_ids.size()
        input_ids = input_ids.contiguous().reshape(-1).to(torch.int32)
        if kv_len is None:
            kv_len = get_forward_metadata().kv_len
        if kv_len is not None:
            kv_len = kv_len.to(device=input_ids.device, dtype=torch.long).reshape(batch_size, -1)
            if kv_len.shape[1] == seq_len:
                position_ids = kv_len.reshape(-1)
            else:
                start = kv_len[:, :1] - seq_len + 1
                offsets = torch.arange(seq_len, device=input_ids.device, dtype=torch.long).view(1, seq_len)
                position_ids = (start + offsets).clamp_min(0).reshape(-1)
        else:
            position_ids = torch.arange(seq_len, device=input_ids.device, dtype=torch.long).repeat(batch_size)

        return {
            "input_ids": input_ids,
            "position_ids": position_ids,
            "forward_metadata": get_forward_metadata(),
            "kv_len": kv_len,
        }
