# coding=utf-8
# This code is copied from vllm implementations.
# (https://github.com/vllm-project/vllm/blob/v0.9.0/vllm/model_executor/model_loader/weight_utils.py)
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Utilities for downloading and initializing model weights."""
import asyncio
import concurrent.futures
import json
import os
import re
import threading
from typing import Generator, List, Tuple

import numpy as np
import torch
from safetensors.torch import load_file, safe_open, save_file
from tqdm.auto import tqdm
from transformers.utils import logging

from .weight_load_plan import WeightLoadPlan

logger = logging.get_logger(__name__)
DEFAULT_PREFETCH_THREADS = 8
DEFAULT_PREFETCH_BLOCK_SIZE = 16 * 1024 * 1024


# For models like Mistral-7B-v0.3, there are both sharded
# safetensors files and a consolidated safetensors file.
# Passing both of these to the weight loader functionality breaks.
# So, we use the index_file to
# look up which safetensors files should be used.
def filter_duplicate_safetensors_files(hf_weights_files: List[str],
                                       hf_folder: str,
                                       index_file: str) -> List[str]:
    # model.safetensors.index.json is a mapping from keys in the
    # torch state_dict to safetensors file holding that weight.
    index_file_name = os.path.join(hf_folder, index_file)
    if not os.path.isfile(index_file_name):
        return hf_weights_files

    # Iterate through the weight_map (weight_name: safetensors files)
    # to identify weights that we should use.
    with open(index_file_name) as f:
        weight_map = json.load(f)["weight_map"]
    weight_files_in_index = set()
    for weight_name in weight_map:
        weight_files_in_index.add(
            os.path.join(hf_folder, weight_map[weight_name]))
    # Filter out any fields that are not found in the index file.
    hf_weights_files = [
        f for f in hf_weights_files if f in weight_files_in_index
    ]
    return hf_weights_files


def filter_files_not_needed_for_inference(
        hf_weights_files: List[str]) -> List[str]:
    """
    Exclude files that are not needed for inference.

    See https://github.com/huggingface/transformers/blob/v4.34.0/src/transformers/trainer.py#L227-L233
    """
    blacklist = [
        "training_args.bin",
        "optimizer.bin",
        "optimizer.pt",
        "scheduler.pt",
        "scaler.pt",
    ]
    hf_weights_files = [
        f for f in hf_weights_files
        if not any(f.endswith(x) for x in blacklist)
    ]
    return hf_weights_files


# explicitly use pure text format, with a newline at the end
# this makes it impossible to see the animation in the progress bar
# but will avoid messing up with ray or multiprocessing, which wraps
# each line of output with some prefix.
_BAR_FORMAT = \
    "{desc}: {percentage:3.0f}% Completed | {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]\n"


def enable_tqdm(use_tqdm_on_load: bool):
    return use_tqdm_on_load


def safetensors_weights_iterator(
    hf_weights_files: List[str],
    use_tqdm_on_load: bool,
    weight_load_plan: WeightLoadPlan | None = None,
) -> Generator[Tuple[str, torch.Tensor], None, None]:
    """Iterate over the weights in the model safetensor files."""
    weight_load_plan = weight_load_plan or WeightLoadPlan()
    parallel_config = weight_load_plan.parallel_config
    if weight_load_plan.enable_load_weight_prefetch:
        _prefetch_all_checkpoint(hf_weights_files, parallel_config)

    if weight_load_plan.should_stagger_files():
        hf_weights_files = _stagger_weight_files(hf_weights_files, parallel_config)

    skipped_tensors = 0
    for st_file in tqdm(
        hf_weights_files,
        desc="Loading safetensors checkpoint shards",
        disable=not enable_tqdm(use_tqdm_on_load),
        bar_format=_BAR_FORMAT,
    ):
        with safe_open(st_file, framework="pt") as f:
            names = f.keys()
            for name in names:
                if weight_load_plan.should_skip_weight(name):
                    skipped_tensors += 1
                    continue
                param = f.get_tensor(name)
                yield name, param

    logger.info("Skipped %d tensors while loading safetensors checkpoint shards",
                skipped_tensors)


def _stagger_weight_files(hf_weights_files, parallel_config):
    if parallel_config is None or len(hf_weights_files) <= 1:
        return hf_weights_files

    size = getattr(parallel_config, "local_world_size", 0)
    local_rank = getattr(parallel_config, "local_rank", -1)

    if size <= 1 or not (0 <= local_rank < size):
        return hf_weights_files

    files = sorted(hf_weights_files)
    offset = local_rank * len(files) // size
    logger.info("Checkpoint file ordering: local_rank=%s file_count=%s offset=%s first_file=%s",
                local_rank, len(files), offset, os.path.basename(files[offset]))
    return files[offset:] + files[:offset]


def _natural_sort_key(filepath: str) -> list:
    return [
        int(s) if s.isdigit() else s.lower()
        for s in re.split(r'(\d+)', os.path.basename(filepath))
    ]


def _prefetch_file(
    path: str,
    block_size: int = DEFAULT_PREFETCH_BLOCK_SIZE
) -> None:
    with open(path, "rb") as f:
        while f.read(block_size):
            pass


def _prefetch_all_checkpoint(
    hf_weights_files: list[str],
    parallel_config,
    prefetch_threads_num: int = DEFAULT_PREFETCH_THREADS,
    block_size: int = DEFAULT_PREFETCH_BLOCK_SIZE,
) -> None:
    """Preload all checkpoint files into memory.

    This is useful for models that can reorder files, so that the first file
    read by each rank is not always the same. Preloading avoids I/O contention.
    """
    if prefetch_threads_num < 1:
        raise ValueError("Invalid safetensor prefetch thread num: must be >= 1")
    if block_size < 1:
        raise ValueError("Invalid safetensor prefetch block size: must be >= 1")

    if torch.distributed.is_initialized() and parallel_config is not None:
        local_rank, local_world_size = parallel_config.local_rank, parallel_config.local_world_size
    else:
        local_rank, local_world_size = 0, 1

    if local_world_size < 1:
        raise ValueError("Invalid local world size: must be >= 1")

    sorted_files = sorted(hf_weights_files, key=_natural_sort_key)
    paths_to_prefetch = sorted_files[local_rank::local_world_size]
    total_for_rank = len(paths_to_prefetch)

    async def _prefetch_all() -> None:
        loop = asyncio.get_running_loop()
        completed = 0
        next_log_pct = 10

        async def _prefetch_one(
            path: str,
            executor: concurrent.futures.ThreadPoolExecutor
        ) -> None:
            nonlocal completed, next_log_pct
            try:
                await loop.run_in_executor(executor, _prefetch_file, path, block_size)
                completed += 1
                if total_for_rank > 0 and next_log_pct <= 100:
                    pct = completed * 100 / total_for_rank
                    if pct >= next_log_pct:
                        logger.info("Prefetched checkpoint files (%.0f%%) (%d/%d) into page cache",
                                    pct, completed, total_for_rank)
                    while next_log_pct <= pct:
                        next_log_pct += 10
            except Exception:
                logger.warning("Failed to prefetch checkpoint file %s", path)

        with concurrent.futures.ThreadPoolExecutor(max_workers=prefetch_threads_num) as executor:
            await asyncio.gather(*[_prefetch_one(path, executor) for path in paths_to_prefetch])

    def _run_prefetch_task() -> None:
        asyncio.run(_prefetch_all())
        logger.info("Prefetching checkpoint files into page cache finished")

    logger.info(
        "Prefetching checkpoint files into page cache started in background, " \
        "num_threads=%s block_size=%s bytes",
        prefetch_threads_num, block_size)
    threading.Thread(target=_run_prefetch_task, daemon=True).start()


def default_weight_loader(param: torch.Tensor,
                          loaded_weight: torch.Tensor) -> None:
    """Default weight loader."""
    try:
        if param.numel() == 1 and loaded_weight.numel() == 1:
            # Sometimes scalar values aren't considered tensors with shapes
            # so if both param and loaded_weight are a scalar,
            # "broadcast" instead of copy
            param.data.fill_(loaded_weight.item())
        else:
            if param.size() != loaded_weight.size():
                raise ValueError(
                    f"Attempted to load weight ({loaded_weight.size()}) "
                    f"into parameter ({param.size()})")

            param.data.copy_(loaded_weight)
    except Exception as e:
        # NOTE: This exception is added for the purpose of setting breakpoint to
        # debug weight loading issues.
        logger.error(f"default weight load failed {e}")


def initialize_dummy_weights(
    model: torch.nn.Module,
    low: float = -1e-3,
    high: float = 1e-3,
    seed: int = 1234,
) -> None:
    """Initialize model weights with random values.

    The model weights must be randomly initialized for accurate performance
    measurements. Additionally, the model weights should not cause NaNs in the
    forward pass. We empirically found that initializing the weights with
    values between -1e-3 and 1e-3 works well for most models.

    We use per-parameter random seed, so that dummy weights are consistent,
    even if the model is partitioned across multiple devices. When the seed
    is fixed, the random values generated by this function only depends on
    the parameter's number of elements and its data type.
    """
    for param in model.state_dict().values():
        if torch.is_floating_point(param):
            generator = torch.Generator(device=param.data.device)
            generator.manual_seed(seed)
            if torch.finfo(param.data.dtype).bits < 16:
                # uniform_ doesn't support < 16-bit datatypes (FP8)
                dtype = param.data.dtype
                tmp_param = param.data.to(torch.float16)
                tmp_param = tmp_param.uniform_(low, high,
                                               generator=generator).to(dtype)
                param.data.copy_(tmp_param)
            else:
                param.uniform_(low, high, generator=generator)
