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

"""Dataset evaluation driver for the resident offline inference engine."""

from dataclasses import dataclass
import hashlib
from typing import Any, List, Sequence

import torch

from executor.core.forward_data_info import SamplingParams


@dataclass(frozen=True)
class EvalSample:
    """One evaluation sample after dataset adaptation."""

    sample_key: str
    prompt: str | List[dict]


class OfflineEvalRunner:
    """Run all samples in fixed physical batches on a resident engine."""

    def __init__(self, inference, batch_size: int | None = None, seed: int | None = None):
        self.inference = inference
        self.batch_size = batch_size or inference.infer_config.scheduler_config.batch_size
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.seed = seed
        self.dp_size = inference.dp_size
        self.eval_group = None
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            self.eval_group = torch.distributed.new_group(
                ranks=list(range(torch.distributed.get_world_size())), backend="gloo"
            )
        if self.batch_size % self.dp_size:
            raise ValueError(
                f"batch_size={self.batch_size} must be divisible by dp_size={self.dp_size}"
            )
        self.local_batch_size = self.batch_size // self.dp_size
        self._spec_totals = {
            "spec_num_accepted_tokens": 0,
            "spec_num_draft_tokens": 0,
            "spec_num_forward_ct": 0,
        }

    def run(self, samples: Sequence[EvalSample]) -> List[dict[str, Any]]:
        records: List[dict[str, Any]] = []
        for start in range(0, len(samples), self.batch_size):
            real_batch = list(samples[start:start + self.batch_size])
            if not real_batch:
                continue
            real_keys = {sample.sample_key for sample in real_batch}
            ordered_keys = [sample.sample_key for sample in real_batch]
            batch = real_batch + [
                EvalSample(
                    sample_key=f"__padding__{start + index}",
                    prompt=real_batch[-1].prompt,
                )
                for index in range(len(real_batch), self.batch_size)
            ]
            records.extend(self._run_batch(batch, real_keys, ordered_keys))
        return records

    def _run_batch(
        self,
        batch: List[EvalSample],
        real_keys: set[str],
        ordered_keys: List[str],
    ) -> List[dict[str, Any]]:
        rank = self.inference.dp_rank
        start = rank * self.local_batch_size
        local_samples = batch[start:start + self.local_batch_size]
        output_samples = local_samples
        if self.inference.cp_size > 1:
            cp_rank = self.inference.cp_rank
            output_samples = [
                sample
                for index, sample in enumerate(local_samples)
                if index % self.inference.cp_size == cp_rank
            ]
        params = [self._sampling(sample.sample_key) for sample in local_samples]
        outputs, speculative_stats, _ = self.inference.generate_batch(
            [sample.prompt for sample in local_samples], params
        )
        local_spec_stats = {
            field: sum(
                value
                for sample, value in zip(
                    output_samples, (speculative_stats or {}).get(field, [])
                )
                if sample.sample_key in real_keys
            )
            for field in self._spec_totals
        }
        include_spec_stats = self.inference.tp_rank == 0
        local_records = [
            {"sample_key": sample.sample_key, "output": output.output_text,
             "finish_reason": output.finish_reason}
            for sample, output in zip(output_samples, outputs)
            if sample.sample_key in real_keys
        ]
        return self._gather_batch_results(
            local_records, real_keys, ordered_keys, local_spec_stats, include_spec_stats
        )

    def _sampling(self, sample_key: str) -> SamplingParams:
        seed = None
        if self.seed is not None:
            digest = hashlib.blake2b(sample_key.encode("utf-8"), digest_size=8).digest()
            seed = (self.seed + int.from_bytes(digest, "big")) & 0x7FFFFFFF
        config = self.inference.infer_config.data_config
        return SamplingParams(
            temperature=config.temperature, top_p=config.top_p, top_k=config.top_k,
            seed=seed, max_tokens=self.inference.infer_config.scheduler_config.max_new_tokens,
        )

    def _gather_batch_results(
        self,
        local_records: List[dict[str, Any]],
        real_keys: set[str],
        ordered_keys: List[str],
        local_spec_stats: dict[str, int],
        include_spec_stats: bool,
    ) -> List[dict[str, Any]]:
        payload = {
            "records": local_records,
            "spec_stats": local_spec_stats,
            "include_spec_stats": include_spec_stats,
        }
        if self.eval_group is not None:
            gathered = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(gathered, payload, group=self.eval_group)
        else:
            gathered = [payload]
        merged: dict[str, dict[str, Any]] = {}
        for gathered_payload in gathered:
            records = gathered_payload["records"]
            if gathered_payload["include_spec_stats"]:
                for field, value in gathered_payload["spec_stats"].items():
                    self._spec_totals[field] += value
            for record in records:
                key = record["sample_key"]
                if key in real_keys:
                    previous = merged.setdefault(key, record)
                    if previous is not record and previous != record:
                        raise RuntimeError(f"inconsistent result for sample: {key}")
        if set(merged) != real_keys:
            missing = sorted(real_keys - set(merged))
            raise RuntimeError(f"evaluation batch is missing samples: {missing}")
        result = []
        seen = set()
        for key in ordered_keys:
            if key in merged and key not in seen:
                result.append(merged[key])
                seen.add(key)
        return result

    def spec_stats(self) -> dict[str, float | int]:
        """Return accumulated speculative decoding counters and derived metrics."""
        accepted = self._spec_totals["spec_num_accepted_tokens"]
        draft = self._spec_totals["spec_num_draft_tokens"]
        forward_ct = self._spec_totals["spec_num_forward_ct"]
        return {
            **self._spec_totals,
            "acceptance_rate": accepted / draft if draft else 0.0,
            "mean_accept_length": 1 + accepted / forward_ct if forward_ct else 1.0,
        }
