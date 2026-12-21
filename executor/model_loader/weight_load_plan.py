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

from __future__ import annotations
import re


_EXPERT_WEIGHT = re.compile(r"(?:^|\.)experts\.(\d+)\..+\.(?:weight|weight_packed)$")


class WeightLoadPlan:
    def __init__(self, model=None):
        infer_config = getattr(model, 'infer_config', None)
        model_config = getattr(infer_config, 'model_config', None)
        self.parallel_config = getattr(infer_config, 'parallel_config', None)
        self.enable_load_weight_prefetch = getattr(model_config, 'enable_load_weight_prefetch', False)
        self.enable_load_weight_stagger = getattr(model_config, 'enable_load_weight_stagger', False)
        config = getattr(model, 'config', None)
        self.num_experts = getattr(config, 'n_routed_experts', None)
        if getattr(model, 'is_mtp', False) or getattr(model, 'is_dspark', False):
            self.num_experts = getattr(config, 'dspark_n_routed_experts', 0) or self.num_experts
        self.local_expert_ids = self._compute_local_expert_ids(model)

    def _compute_local_expert_ids(self, model) -> set[int] | None:
        if model is None:
            return None
        ep_size = getattr(self.parallel_config, 'moe_ep_size', None)
        tp_size = getattr(self.parallel_config, 'moe_tp_size', None)
        if (type(self.num_experts) is not int or self.num_experts <= 0
                or type(ep_size) is not int or ep_size <= 1
                or type(tp_size) is not int or tp_size != 1
                or self.num_experts % ep_size):
            return None
        try:
            ep_rank = model.comm_manager.get_rank('moe_ep_group')
        except (AttributeError, KeyError):
            return None
        if type(ep_rank) is not int or not 0 <= ep_rank < ep_size:
            return None
        experts_per_rank = self.num_experts // ep_size
        start = ep_rank * experts_per_rank
        return set(range(start, start + experts_per_rank))

    def should_stagger_files(self) -> bool:
        return self.enable_load_weight_stagger

    def should_skip_weight(self, name: str) -> bool:
        """Skip only recognized non-local expert weights; keep metadata."""
        if self.local_expert_ids is None:
            return False
        match = _EXPERT_WEIGHT.search(name)
        if match is None:
            return False
        expert_id = int(match.group(1))
        return expert_id < self.num_experts and expert_id not in self.local_expert_ids
