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

"""Stable tensor storage for ordinary offline decode replay."""

from dataclasses import fields, is_dataclass

import torch


_NEW = object()


def _stage(value, cached=_NEW, path="inputs"):
    """Reuse tensor storage, retaining fresh per-call containers and host values."""
    capture = cached is _NEW
    if not capture and type(value) is not type(cached):
        raise ValueError(f"Decode graph input type changed at {path}")
    if isinstance(value, torch.Tensor):
        if capture:
            # The engine owns the immutable causal mask for the entire run.
            if path == "inputs.forward_metadata.attention_mask":
                return value
            return value.clone(memory_format=torch.contiguous_format)
        if value.shape != cached.shape or value.dtype != cached.dtype or value.device != cached.device:
            raise ValueError(f"Decode graph tensor signature changed at {path}")
        if value is not cached:
            cached.copy_(value)
        return cached
    if isinstance(value, dict):
        if not capture and value.keys() != cached.keys():
            raise ValueError(f"Decode graph input keys changed at {path}")
        return {
            key: _stage(item, _NEW if capture else cached[key], f"{path}.{key}")
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        if not capture and len(value) != len(cached):
            raise ValueError(f"Decode graph sequence length changed at {path}")
        return type(value)(
            _stage(item, _NEW if capture else cached[index], f"{path}[{index}]")
            for index, item in enumerate(value)
        )
    if is_dataclass(value):
        return type(value)(**{
            field.name: _stage(
                getattr(value, field.name),
                _NEW if capture else getattr(cached, field.name),
                f"{path}.{field.name}",
            )
            for field in fields(value)
        })
    return value


class DecodeGraphInputs:
    """One warmed input tree per fixed decode shape, owned by the model worker."""

    def __init__(self):
        self._buffers = {}

    def stage(self, inputs: dict, *, warmup: bool = False) -> dict:
        ids = inputs["input_ids"]
        key = (tuple(ids.shape), ids.dtype, ids.device)
        if key not in self._buffers:
            if not warmup:
                raise RuntimeError(f"Ordinary ZOS graph inputs were not warmed for {key}")
            self._buffers[key] = _stage(inputs)
            inputs = self._buffers[key]
        # Model forward may add runtime metadata to nested dictionaries. Never
        # expose the template containers, even during the first warmup.
        return _stage(inputs, self._buffers[key])
