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

"""Target verification, rejection sampling and DSpark proposal in one decode graph."""

from functools import partial

import torch
from torch import nn

from executor.core.engine.sampler import Sampler, SpeculativeRejectionSampler, confident_prefix_lengths


class DeepseekV41FusedDSparkDecode(nn.Module):
    supports_zos_feedback = True

    def __init__(self, main_model, draft_model, *, rejection_sampler: SpeculativeRejectionSampler, device):
        super().__init__()
        self.main_model = main_model
        self.draft_model = draft_model
        config = draft_model.infer_config
        self.batch_size = batch_size = config.scheduler_config.batch_size_per_dp_rank
        self.next_n = next_n = draft_model.dspark_block_size
        draft_temperature = config.speculative_config.draft_temperature
        register_buffer = partial(self.register_buffer, persistent=False)
        self.fixed_draft_greedy = draft_temperature is not None and Sampler.is_greedy_temperature(draft_temperature)
        if draft_temperature is not None:
            draft_temperature = torch.tensor([draft_temperature], dtype=torch.float32, device=device)
        register_buffer("draft_temperature", draft_temperature)
        self.confidence_threshold = config.speculative_config.confidence_threshold
        self.enable_markov_head_autofuse = bool(
            getattr(draft_model, "enable_autofuse", False)
        )
        self._rejection_sampler = rejection_sampler
        register_buffer("_fallback_tokens", torch.zeros((batch_size, next_n + 1), dtype=torch.long, device=device))
        register_buffer("context_offsets", torch.arange(next_n + 1, device=device).view(1, -1))
        register_buffer("request_rows", torch.arange(batch_size, device=device).view(-1, 1))
        window = draft_model.window_size
        starts = torch.arange(window + 1, dtype=torch.int32, device="cpu").unsqueeze(1)
        positions = starts + torch.arange(1, self.next_n + 1, dtype=torch.int32, device="cpu")
        indices = draft_model.build_sliding_topk_ids(positions, window).reshape(window + 1, self.next_n, -1)[:, 0]
        register_buffer("window_offsets", (indices - starts).to(device))
        register_buffer("window_lengths", (indices >= 0).sum(dim=1, dtype=torch.int32, keepdim=True).to(device))
        register_buffer("draft_rows", torch.arange(batch_size * next_n, device=device) // next_n)
        register_buffer("cu_seqlens_q", torch.arange(batch_size + 1, dtype=torch.int32, device=device) * next_n)
        register_buffer("seq_used_q", torch.full((batch_size,), next_n, dtype=torch.int32, device=device))
        register_buffer("seed_column_mask", self.context_offsets[:, :next_n] == 0)
        register_buffer("noise_token", torch.tensor(draft_model.dspark_noise_token_id, dtype=torch.long, device=device))

    def fused_forward(self, main_inputs, verify_inputs, sampling_params, draft_inputs, active_requests):
        """Run target decode and, when AutoFuse is disabled, verify and propose."""
        logits, hidden = self.main_model.main_decode(**main_inputs)
        if self.enable_markov_head_autofuse:
            return {
                "target_logits": logits,
                "auxiliary_hidden_states": hidden["auxiliary_hidden_states"],
            }
        verification = self._verify(logits, verify_inputs, sampling_params)
        proposal = self.draft_model.forward_spec_decode_graph(
            **self._build_draft_backbone_inputs(
                main_inputs["position_ids"], hidden["auxiliary_hidden_states"], verification,
                active_requests, draft_inputs,
            ),
            sampling_params=self._draft_sampling_params(sampling_params),
            sample_noise=draft_inputs["sample_noise"],
        )
        return {
            "next_tokens": verification.output_tokens,
            "accepted_num": verification.accepted_num,
            "verified_proposal_lens": verification.proposal_lens,
            "spec_tokens": proposal["spec_tokens"],
            "draft_probs": proposal["draft_probs"],
            "next_proposal_lens": confident_prefix_lengths(
                proposal["confidence"], self.next_n, self.confidence_threshold,
            ),
            "target_logits": logits,
        }

    def decode(self, main_inputs, verify_inputs, sampling_params, draft_inputs, active_requests):
        """Decode through the target and draft stages."""
        compiled_forward = getattr(self, "compiled_forward", None)
        model_call = self.fused_forward if compiled_forward is None else compiled_forward
        output = model_call(main_inputs, verify_inputs, sampling_params, draft_inputs, active_requests)
        if not self.enable_markov_head_autofuse:
            return output
        verification, backbone_inputs = self.verify_and_build_draft_inputs(
            output["target_logits"], output["auxiliary_hidden_states"], main_inputs["position_ids"],
            verify_inputs, sampling_params, draft_inputs, active_requests,
        )
        draft_call = self.draft_model.compiled_forward_spec_decode
        if draft_call is None:
            draft_call = self.draft_model.forward_spec_decode_graph
        logits, confidence_states, seed_input_ids = draft_call(**backbone_inputs)
        next_proposal_lens, spec_tokens, draft_probs = self.forward_proposal_head_autofused(
            logits, confidence_states, seed_input_ids,
            self._draft_sampling_params(sampling_params), draft_inputs["sample_noise"],
        )
        return {
            "next_tokens": verification.output_tokens,
            "accepted_num": verification.accepted_num,
            "verified_proposal_lens": verification.proposal_lens,
            "spec_tokens": spec_tokens,
            "draft_probs": draft_probs,
            "next_proposal_lens": next_proposal_lens,
            "target_logits": output["target_logits"],
        }

    @torch.compile(options={"npu_backend": "ascendc", "triton.cudagraphs": False})
    def verify_and_build_draft_inputs(
        self,
        target_logits: torch.Tensor,
        auxiliary_hidden_states: torch.Tensor,
        positions: torch.Tensor,
        verify_inputs,
        sampling_params,
        draft_inputs,
        active_requests: torch.Tensor,
    ):
        """Verify the proposal and prepare draft backbone inputs."""
        verification = self._verify(target_logits, verify_inputs, sampling_params)
        backbone_inputs = self._build_draft_backbone_inputs(
            positions, auxiliary_hidden_states, verification, active_requests, draft_inputs,
        )
        return verification, backbone_inputs

    @torch.compile(options={"npu_backend": "ascendc", "triton.cudagraphs": True})
    def forward_proposal_head_autofused(
        self,
        logits: torch.Tensor,
        confidence_states: torch.Tensor,
        seed_input_ids: torch.Tensor,
        sampling_params,
        sample_noise,
    ):
        """Fuse proposal sampling and confidence evaluation."""
        spec_tokens, confidence, draft_probs = self.draft_model.run_proposal_head(
            logits,
            confidence_states,
            seed_input_ids,
            sampling_params=sampling_params,
            sample_noise=sample_noise,
        )
        next_proposal_lens = confident_prefix_lengths(
            confidence, self.next_n, self.confidence_threshold,
        )
        return next_proposal_lens, spec_tokens, draft_probs

    def _verify(self, target_logits, verify_inputs, sampling_params):
        """Verify the previous proposal using request-local noise drawn outside."""
        verify_logits = target_logits[:self.batch_size, :self.next_n + 1]
        if sampling_params.get("zos_greedy", False):
            return self._rejection_sampler.verify_greedy(
                target_logits=verify_logits, fallback_tokens=self._fallback_tokens,
                draft_tokens=verify_inputs["draft_tokens"], proposal_lens=verify_inputs["proposal_lens"],
                eos_token_ids=verify_inputs["eos_token_ids"], observes_eos=verify_inputs["observes_eos"],
            )
        deepinfer_sampler = self.draft_model.deepinfer_sampler
        if deepinfer_sampler is not None:
            return deepinfer_sampler.sample_logits(
                verify_logits, sampling_params, batch=None, fallback_tokens=self._fallback_tokens, **verify_inputs,
            )
        return self._rejection_sampler.sample(
            batch=None, target_probs=Sampler.logits_to_probs(verify_logits, sampling_params),
            fallback_tokens=self._fallback_tokens, **verify_inputs,
        )

    def _draft_sampling_params(self, sampling_params):
        """Apply the fixed draft temperature when the config selects one."""
        if self.draft_temperature is None:
            return sampling_params
        return {
            **sampling_params, "temperature": self.draft_temperature,
            "all_greedy": self.fixed_draft_greedy, "all_random": not self.fixed_draft_greedy,
        }

    def _build_draft_backbone_inputs(self, positions, hidden_states, verification, active_requests, inputs):
        """Gather each request's seed and mark the context rows committed to its cache."""
        context_len = self.next_n + 1
        accepted_num = verification.accepted_num.reshape(-1, 1)
        main_positions = positions.long().reshape(self.batch_size, context_len)
        seed_tokens = verification.output_tokens.gather(1, accepted_num)
        last_context_pos = main_positions.gather(1, accepted_num)
        valid_context = (self.context_offsets <= accepted_num) & active_requests
        main_hidden = hidden_states.reshape(self.batch_size, context_len, hidden_states.shape[-1])
        main_hidden = main_hidden.masked_fill(~valid_context.unsqueeze(-1), 0).contiguous()
        main_positions = main_positions.masked_fill(~valid_context, 0)

        attn_metadata = dict(inputs["attn_metadata"])
        self._prepare_draft_metadata(attn_metadata, main_positions, valid_context, last_context_pos, active_requests)
        return {
            "input_ids": torch.where(self.seed_column_mask, seed_tokens, self.noise_token),
            "main_hidden": main_hidden,
            "main_next_tokens": seed_tokens,
            "attn_metadata": attn_metadata,
            "cur_topk_list": inputs["cur_topk_list"],
        }

    def _prepare_draft_metadata(self, attn_metadata, main_positions, valid_context,
                                last_context_pos, active_requests):
        context_len = self.next_n + 1
        rows = last_context_pos.clamp(min=0, max=self.draft_model.window_size).reshape(-1)
        indices = self.window_offsets.index_select(0, rows) + last_context_pos.int()
        position_ids = torch.cat((main_positions, last_context_pos + self.context_offsets[:, 1:]), dim=1)
        attn_metadata["seq_used_q"] = self.seq_used_q
        attn_metadata["position_ids"] = position_ids
        attn_metadata["kv_len"] = position_ids + 1
        attn_metadata["start_pos"] = position_ids[:, context_len]

        block_size = self.draft_model.block_size
        slots = self.draft_model.lookup_slots(attn_metadata["block_table"]["win_kv"], position_ids, block_size)
        attn_metadata["dspark_pa_inputs"] = {
            "main_slot_mapping": slots[:, :context_len].masked_fill(~valid_context, -1),
            "draft_slot_mapping": slots[:, context_len:].masked_fill(~active_requests, -1),
        }
        if self.draft_model.model.use_attn_prologue:
            draft_slots = attn_metadata["dspark_pa_inputs"]["draft_slot_mapping"]
            attn_metadata["dspark_pa_inputs"]["draft_prologue_slots"] = draft_slots.reshape(-1).long()

        attn_metadata["dspark_fused_fa_inputs"] = {
            "win_sparse_indices": indices.index_select(0, self.draft_rows).unsqueeze(1),
            "cu_seqlens_q": self.cu_seqlens_q,
            "win_topk_length": self.window_lengths.index_select(0, rows).index_select(0, self.draft_rows),
        }
