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

"""Cross-round state used by the generic ZOS decode path.

The state in this module intentionally contains no model-specific logic.  It
keeps one decode result alive after device work has been submitted so that the
next round can consume its device token before the Host request is updated.
"""

import logging
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any, Optional

import torch

logger = logging.getLogger(__name__)


def wait_event(event: Any) -> None:
    """Wait for one device event when the backend provides one."""
    if event is not None:
        event.synchronize()


def _pinned_buffer(tensor):
    try:
        return torch.empty(tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=True)
    except RuntimeError as error:
        # PyTorch reports a missing allocator as RuntimeError. Allocation failures
        # and asynchronous device errors must still reach the caller.
        if "need to provide pin_memory allocator" in str(error).lower():
            raise NotImplementedError(str(error)) from error
        raise


class ZosHostTransfer:
    """Stage small device results on a side stream for delayed Host use."""

    def __init__(self) -> None:
        self.stream = None
        self._host_pool = {}
        self._host_entries = {}
        self._input_pool = {}
        self._sync_directions = set()
        self._use_side_stream = True

    def _fallback(self, direction, reason):
        if direction not in self._sync_directions:
            self._sync_directions.add(direction)
            logger.warning("ZOS falling back to synchronous %s transfers: %s", direction, reason)

    @staticmethod
    def _signature(tensor):
        return (tuple(tensor.shape), tensor.dtype)

    def _acquire_host(self, tensor):
        signature = self._signature(tensor)
        entries = self._host_pool.setdefault(signature, [])
        for entry in entries:
            if entry["source"] is None:
                break
        else:
            host = _pinned_buffer(tensor)
            entry = {"tensor": host}
            entries.append(entry)
            self._host_entries[id(host)] = entry
        # Keep the source alive until host writeback waits on done, even on
        # backends without Tensor.record_stream.
        entry["source"] = tensor
        return entry["tensor"]

    def _copy_stream(self, device, producer):
        """Use ordered async copies on the producer when side streams are unavailable."""
        if not self._use_side_stream:
            return None
        try:
            if self.stream is None:
                if not callable(getattr(torch.npu, "Stream", None)) or not callable(
                    getattr(torch.npu, "stream", None)
                ):
                    raise NotImplementedError("NPU streams are unavailable")
                self.stream = torch.npu.Stream(device=device)
            if not callable(getattr(self.stream, "wait_event", None)):
                raise NotImplementedError("NPU stream cannot wait for events")
            produced = torch.npu.Event()
            produced.record(producer)
            self.stream.wait_event(produced)
            return self.stream
        except NotImplementedError as error:
            self._use_side_stream = False
            logger.warning("ZOS using asynchronous D2H on the producer stream: %s", error)
            return None

    def copy(self, tensors):
        tensors = list(tensors)
        if not tensors:
            return [], None
        host_tensors = []
        device_tensors = [tensor for tensor in tensors if tensor is not None and tensor.device.type != "cpu"]
        if not device_tensors:
            return [tensor.detach().clone() if tensor is not None else None for tensor in tensors], None

        event_cls = getattr(getattr(torch, "npu", None), "Event", None)
        if not callable(event_cls):
            self._fallback("D2H", "NPU events are unavailable")
        if "D2H" in self._sync_directions:
            return [tensor.detach().cpu() if tensor is not None else None for tensor in tensors], None

        copies_started = False
        try:
            done = event_cls()
            if not callable(getattr(done, "synchronize", None)) or not callable(getattr(done, "record", None)):
                raise NotImplementedError("NPU events cannot fence D2H copies")
            device = device_tensors[0].device
            for tensor in tensors:
                if tensor is None:
                    host_tensors.append(None)
                    continue
                if tensor.device.type == "cpu":
                    host_tensors.append(tensor.detach().clone())
                    continue
                host_tensors.append(self._acquire_host(tensor))

            producer = torch.npu.current_stream(device)
            side = self._copy_stream(device, producer)
            stream = side if side is not None else producer
            with torch.npu.stream(side) if side is not None else nullcontext():
                for tensor, host in zip(tensors, host_tensors):
                    if tensor is not None and tensor.device.type != "cpu":
                        copies_started = True
                        host.copy_(tensor, non_blocking=True)
                done.record(stream)
            return host_tensors, done
        except Exception as error:
            # A partially enqueued copy must finish before either buffer is released.
            if copies_started:
                stream.synchronize()
            self.release(host_tensors)
            if not isinstance(error, NotImplementedError):
                raise
            self._fallback("D2H", error)
            return [tensor.detach().cpu() if tensor is not None else None for tensor in tensors], None

    def release(self, host_tensors) -> None:
        """Return completed D2H buffers after waiting on their ready event."""
        for host in host_tensors or ():
            entry = self._host_entries.get(id(host))
            if entry is not None:
                entry["source"] = None

    def upload(self, tensor, device):
        """Stage a cold input built during model preprocessing or sampler setup."""
        with self.inputs(device) as to_device:
            return to_device(tensor)

    @contextmanager
    def inputs(self, device, stream=None):
        """Keep pinned input buffers leased until the last H2D copy completes."""
        entries = []

        def to_device(tensor):
            pinned, entry = self.stage_host_input(tensor)
            entries.append(entry)
            return pinned.to(device, non_blocking=entry is not None)

        try:
            yield to_device
        finally:
            self.mark_input_submitted(entries, stream)

    def stage_host_input(self, tensor):
        """Copy a CPU input into a reusable pinned buffer before H2D."""
        if tensor is None or not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu":
            return tensor, None
        if not callable(getattr(getattr(torch, "npu", None), "Event", None)):
            self._fallback("H2D", "NPU events are unavailable")
        if "H2D" in self._sync_directions:
            return tensor, None
        signature = self._signature(tensor)
        # Reuse pinned storage only after the device has finished reading the previous H2D source.
        entries = self._input_pool.setdefault(signature, [])
        try:
            for entry in entries:
                if not entry["busy"] or (entry["done"] is not None and entry["done"].query()):
                    break
            else:
                entry = {"tensor": _pinned_buffer(tensor), "busy": False}
                entries.append(entry)
        except NotImplementedError as error:
            self._fallback("H2D", error)
            return tensor, None
        entry["tensor"].copy_(tensor)
        entry["done"] = None
        entry["busy"] = True
        return entry["tensor"], entry

    def mark_input_submitted(self, entries, stream=None) -> None:
        """Protect pinned input buffers until the current stream consumed them."""
        entries = [entry for entry in entries if entry is not None]
        if not entries:
            return
        stream = stream if stream is not None else torch.npu.current_stream()
        try:
            done = torch.npu.Event()
            if not callable(getattr(done, "query", None)) or not callable(getattr(done, "record", None)):
                raise NotImplementedError("NPU events cannot track H2D buffer reuse")
            done.record(stream)
            for entry in entries:
                entry["done"] = done
        except NotImplementedError as error:
            self._fallback("H2D", error)
            stream.synchronize()
            for entry in entries:
                entry["busy"] = False


@dataclass
class ZosStepState:
    """One submission, retained until device feedback and host commit have both used it."""

    step_id: int
    request_ids: tuple[int, ...]
    batch: Any
    next_tokens: torch.Tensor
    kv_len: Optional[torch.Tensor]
    logprobs: Any
    infer_time: float
    host_next_tokens: Optional[torch.Tensor] = None
    host_ready_event: Any = None
    host_buffers: Any = None
    completion_event: Any = None
    count_for_timing: bool = False
    target_call: Any = None
    # Opaque draft state is interpreted only by the speculative worker.
    draft: Any = None
    host_accepted_num: Optional[torch.Tensor] = None
    host_verified_lens: Optional[torch.Tensor] = None
    consumed: bool = False
    host_waited: bool = False

    def wait_host(self) -> None:
        if not self.host_waited:
            wait_event(self.host_ready_event)
            self.host_waited = True

    def input_rows(self, request_ids: tuple[int, ...]) -> list[tuple[int, int]]:
        previous = {rid: index for index, rid in enumerate(self.request_ids)}
        return [(row, previous[rid]) for row, rid in enumerate(request_ids) if rid in previous]

    def commit_result(self, wait: bool = True):
        if self.consumed:
            raise RuntimeError(f"ZOS step {self.step_id} was already consumed")
        if wait:
            self.wait_host()
        self.consumed = True
        return self


class ZosStateStore:
    """A single pending slot. Steady-state handoff must not wait for D2H."""

    def __init__(self) -> None:
        self.pending: Optional[ZosStepState] = None
        self._next_step_id = 0

    def submit(self, request_ids, **kwargs) -> ZosStepState:
        if self.pending is not None:
            raise RuntimeError("A previous ZOS step must be consumed before submission")
        self.pending = ZosStepState(self._next_step_id, tuple(request_ids), **kwargs)
        self._next_step_id += 1
        return self.pending

    def consume(self, wait: bool = True) -> Optional[ZosStepState]:
        if self.pending is None:
            return None
        result = self.pending.commit_result(wait=wait)
        self.pending = None
        return result

    def flush(self) -> Optional[ZosStepState]:
        return self.consume()
