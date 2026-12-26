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

"""EvalScope adapter for the resident offline P->D engine."""

from __future__ import annotations

import argparse
from copy import deepcopy
import logging
import os
import threading

import torch
import yaml
from evalscope import run_task
from evalscope.api.messages import ChatMessage
from evalscope.api.model import GenerateConfig, ModelAPI, ModelOutput
from evalscope.api.tool import ToolChoice, ToolInfo
from evalscope.config import TaskConfig

from executor.core.config import InferenceConfig
from executor.offline.eval_runner import EvalSample, OfflineEvalRunner
from executor.offline.offline_inference import OfflineInference
from executor.utils.logging_config import setup_logging

logger = logging.getLogger(__name__)


class OfflinePDModel(ModelAPI):
    """Adapt one EvalScope request to the resident offline engine."""

    def __init__(self, coordinator: BatchCoordinator, model_name: str):
        super().__init__(model_name, None, None, GenerateConfig())
        self.coordinator = coordinator
        self.model_name = model_name
        # Keep EvalScope preprocessing separate from Scheduler tokenization.
        self._tokenizer = deepcopy(coordinator.runner.inference.engine.tokenizer)
        self._tokenizer_lock = threading.Lock()
        self._counter = 0
        self._counter_lock = threading.Lock()

    def generate(
        self,
        input: list[ChatMessage],  # pylint: disable=redefined-builtin
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput:
        inference = self.coordinator.runner.inference
        with self._tokenizer_lock:
            prompt = self._process_messages(
                input,
                self._tokenizer,
                inference.infer_config.data_config.input_truncated_len,
            )
        with self._counter_lock:
            key = str(self._counter)
            self._counter += 1
        records = self.coordinator.submit(EvalSample(sample_key=key, prompt=prompt))
        return ModelOutput.from_content(
            model=self.model_name,
            content=records[0]["output"],
        )

    @staticmethod
    def _process_messages(messages, tokenizer, input_truncated_len):
        """Convert chat messages to the text prompt used by offline inference."""
        text_parts = []
        for message in messages:
            role = getattr(message, "role", "user")
            content = getattr(message, "content", str(message))
            content = OfflinePDModel._middle_truncation(
                content, tokenizer, input_truncated_len
            )
            text_parts.append(f"{role}: {content}")
        return "\n".join(text_parts)

    @staticmethod
    def _middle_truncation(prompt, tokenizer, input_truncated_len):
        if tokenizer is None:
            return prompt
        input_ids = tokenizer.encode(prompt)
        if len(input_ids) <= input_truncated_len:
            return prompt
        head_len = input_truncated_len // 2
        tail_len = input_truncated_len - head_len
        input_ids = input_ids[:head_len] + input_ids[-tail_len:]
        return tokenizer.decode(input_ids, skip_special_tokens=True)


class BatchCoordinator:
    """Synchronize EvalScope requests with the rank-wide batch loop."""

    def __init__(self, runner: OfflineEvalRunner):
        self.runner = runner
        self.pending = []
        self.condition = threading.Condition()
        self.finished = False

    def submit(self, sample: EvalSample):
        event = threading.Event()
        item = [sample, event, None]
        with self.condition:
            self.pending.append(item)
            self.condition.notify()
        event.wait()
        if isinstance(item[2], Exception):
            raise item[2]
        return item[2]

    def worker_loop(self):
        while True:
            if self.runner.inference.global_rank != 0:
                samples = self._receive()
                if samples is None:
                    return
                items = []
            else:
                with self.condition:
                    # Wait for a new request or the evaluation to finish.
                    self.condition.wait_for(lambda: self.pending or self.finished)
                    if not self.pending and self.finished:
                        # Print statistics only when speculative decoding is enabled.
                        speculative_config = self.runner.inference.infer_config.speculative_config
                        if speculative_config.enabled and speculative_config.num_speculative_tokens > 0:
                            setup_logging()
                            logger.info("Offline speculative decoding statistics: %s", self.runner.spec_stats())
                        self._broadcast(None)
                        return
                    # A bounded wait also flushes a tail batch whose callers
                    # are waiting for results before submitting more requests.
                    self.condition.wait_for(
                        lambda: len(self.pending) >= self.runner.batch_size or self.finished,
                        timeout=0.05,
                    )
                    items = self.pending[:self.runner.batch_size]
                    del self.pending[:len(items)]
                samples = [item[0] for item in items]
                self._broadcast(samples)
            try:
                records = self.runner.run(samples)
            except Exception as exc:
                for item in items:
                    item[2] = exc
                    item[1].set()
                raise
            by_key = {record["sample_key"]: record for record in records}
            for item in items:
                sample, event, _ = item
                item[2] = [by_key[sample.sample_key]]
                event.set()

    def _broadcast(self, samples):
        if self.runner.eval_group is None:
            return
        payload = [samples]
        torch.distributed.broadcast_object_list(payload, src=0, group=self.runner.eval_group)

    def _receive(self):
        payload = [None]
        torch.distributed.broadcast_object_list(payload, src=0, group=self.runner.eval_group)
        return payload[0]


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Run an offline EvalScope evaluation")
    parser.add_argument("--yaml-file-path", required=True)
    parser.add_argument("--datasets", default=None)
    parser.add_argument("--dataset-local-path", default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank_offset = int(os.environ.get("RANK_OFFSET", "0"))
    global_rank = int(os.environ.get("RANK", local_rank + rank_offset))
    with open(args.yaml_file_path, "r", encoding="utf-8") as config_file:
        yaml_dict = yaml.safe_load(config_file)
    config = InferenceConfig.from_dict(
        yaml_dict, global_rank=global_rank, local_rank=local_rank
    )
    eval_config = config.eval_config
    if not eval_config.enable or eval_config.backend != "offline":
        raise ValueError("this entry requires eval_config.enable=true and backend=offline")
    inference = OfflineInference(config)
    runner = OfflineEvalRunner(
        inference,
        batch_size=config.scheduler_config.batch_size,
        seed=config.data_config.seed,
    )
    coordinator = BatchCoordinator(runner)
    if global_rank != 0:
        coordinator.worker_loop()
        return

    model = OfflinePDModel(coordinator, config.model_config.model_name)
    dataset = args.datasets or eval_config.datasets or config.data_config.dataset
    evalscope_work_dir = os.path.join(os.getenv("WORK_DIR", "."), os.getenv("RES_PATH", ""), "evalscope")
    os.makedirs(evalscope_work_dir, exist_ok=True)
    task = TaskConfig(
        model=model,
        datasets=[dataset],
        eval_batch_size=config.scheduler_config.batch_size,
        limit=args.limit,
        work_dir=evalscope_work_dir,
        generation_config={"max_tokens": config.scheduler_config.max_new_tokens},
    )
    path = args.dataset_local_path or eval_config.dataset_local_path
    if path:
        task.dataset_args = {dataset: {"local_path": path}}
    evaluation_exception = None

    def evaluate():
        nonlocal evaluation_exception
        try:
            run_task(task_cfg=task)
        except Exception as exc:  # propagate through the main process
            evaluation_exception = exc
        finally:
            with coordinator.condition:
                coordinator.finished = True
                coordinator.condition.notify_all()

    thread = threading.Thread(target=evaluate)
    thread.start()
    coordinator.worker_loop()
    thread.join()
    if evaluation_exception is not None:
        raise evaluation_exception


if __name__ == "__main__":
    main()
