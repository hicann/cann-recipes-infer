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

"""Utilities for paged-attention cache sizing."""

import logging
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch_npu

from .cache_info import CacheAllocator, CacheEntry, MambaCacheEntry, ModelCacheInfo
from .kv_cache_manager import KVCacheManager
from .single_type_kv_cache_manager import ATTN_TYPE_MANAGER_MAP, MambaManager


# Cache types with fixed block count (independent of seq_len),
# e.g., sliding-window attention and Mamba state caches. Distinguished
# from paged attention types where block count scales with sequence length.
FIXED_BLOCK_ATTN_TYPES = {"SlidingWindow", "RingCache", "Mamba"}
SUPPORTED_CACHE_LAYOUTS = {"BnBsND", "BnNBsD"}


def dtype_itemsize(dtype: torch.dtype) -> int:
    """Return item size in bytes for a torch dtype."""
    return torch.empty((), dtype=dtype).element_size()


def _normalize_cache_allocator(cache: CacheEntry, layer_idx: int) -> CacheAllocator:
    try:
        return CacheAllocator(cache.allocator)
    except ValueError as exc:
        raise ValueError(
            f"cache {cache.cache_name} in layer {layer_idx} has unsupported allocator "
            f"{cache.allocator}. Supported allocators are: {[item.value for item in CacheAllocator]}"
        ) from exc


def validate_cache_info(cache_info: ModelCacheInfo) -> None:
    """Validate cache metadata before block sizing and manager creation."""
    if cache_info.num_layers != len(cache_info.layer_infos):
        raise ValueError(
            f"ModelCacheInfo.num_layers mismatch: num_layers={cache_info.num_layers}, "
            f"len(layer_infos)={len(cache_info.layer_infos)}"
        )
    supported_attn_types = set(ATTN_TYPE_MANAGER_MAP.keys())

    for layer_info in cache_info.layer_infos:
        if not layer_info.caches:
            raise ValueError(f"Layer {layer_info.layer_idx} must define at least one cache entry")

        for cache in layer_info.caches:
            if not cache.needs_block:
                continue
            block_size = cache.block_size
            if block_size is None or block_size <= 0:
                raise ValueError(
                    f"cache {cache.cache_name} in layer {layer_info.layer_idx} must have positive block_size, "
                    f"but got {block_size}"
                )

            if cache.attn_type not in supported_attn_types:
                raise ValueError(
                    f"Unsupported attn_type '{cache.attn_type}' found in layer {layer_info.layer_idx}, "
                    f"cache {cache.cache_name}. Supported attn types are: {sorted(supported_attn_types)}"
                )
            if cache.cache_layout not in SUPPORTED_CACHE_LAYOUTS:
                raise ValueError(
                    f"cache {cache.cache_name} in layer {layer_info.layer_idx} has unsupported cache_layout "
                    f"'{cache.cache_layout}'. Supported layouts are: {sorted(SUPPORTED_CACHE_LAYOUTS)}"
                )
            # Mamba state entries describe one whole state tensor via `shape`
            # instead of num_head x dim per token. MambaCacheEntry validates that
            # shape on construction; this gate only enforces the type.
            if cache.attn_type == "Mamba":
                if not isinstance(cache, MambaCacheEntry):
                    raise ValueError(
                        f"cache {cache.cache_name} in layer {layer_info.layer_idx} declares "
                        f"attn_type='Mamba' and must be a MambaCacheEntry, "
                        f"but got {type(cache).__name__}"
                    )
            elif cache.attn_type in ["FullAttention", "SlidingWindow", "RingCache"]:
                if cache.num_head <= 0:
                    raise ValueError(
                        f"cache {cache.cache_name} in layer {layer_info.layer_idx} must have positive num_head, "
                        f"but got {cache.num_head}"
                    )
                dims = cache.dim if isinstance(cache.dim, list) else [cache.dim]
                if any(d <= 0 for d in dims):
                    raise ValueError(
                        f"cache {cache.cache_name} in layer {layer_info.layer_idx} must have positive dim, "
                        f"but got {cache.dim}"
                    )
            else:
                raise ValueError(
                    f"cache {cache.cache_name} in layer {layer_info.layer_idx} has attn_type "
                    f"'{cache.attn_type}' with no metadata validation rule. "
                    f"Please add one in validate_cache_info."
                )
            _normalize_cache_allocator(cache, layer_info.layer_idx)


def _alloc_aligned_hbm_tensor(device, dtype: torch.dtype, numel: int, shape: Tuple[int, ...]) -> torch.Tensor:
    """Allocate a HIXL-aligned HBM cache tensor of `numel` elements viewed as `shape`."""
    from executor.utils import align_memory
    from executor.online.kv_transfer.buffer import HIXL_ALIGNMENT

    # HIXL_ALIGNMENT is in bytes; convert to element count for the padding.
    elem_size = dtype_itemsize(dtype)
    slack = (HIXL_ALIGNMENT + elem_size - 1) // elem_size
    raw = torch.empty(numel + slack, dtype=dtype, device=device)
    cache_tensor = align_memory(raw, HIXL_ALIGNMENT).narrow(0, 0, numel).view(shape)
    if cache_tensor.data_ptr() % HIXL_ALIGNMENT != 0:
        raise RuntimeError(
            f"cache_tensor not aligned to {HIXL_ALIGNMENT} bytes "
            f"(ptr={cache_tensor.data_ptr()})"
        )
    return cache_tensor


def allocate_cache_tensors(device, cache_info: ModelCacheInfo, block_num_by_type: Dict[str, int]) -> None:
    """Allocate per-layer cache tensors according to cache metadata.

    KV-cache tensors are 2 MiB aligned (HIXL HCCS IPC contract) via the
    over-allocate + `align_memory` slice pattern.
    """
    for layer_info in cache_info.layer_infos:
        for cache in layer_info.caches:
            if not cache.needs_block:
                continue
            if cache.tensor_setter is None:
                raise ValueError(
                    f"CacheEntry {cache.cache_name} in layer {layer_info.layer_idx} has no tensor_setter"
                )
            group_key = cache.group_key
            if group_key not in block_num_by_type:
                raise KeyError(
                    f"Missing block_num for manager_key={group_key} when allocating {cache.cache_name}"
                )

            block_num = block_num_by_type[group_key]
            allocator = CacheAllocator(cache.allocator)
            if cache.attn_type in ["FullAttention", "SlidingWindow", "RingCache"]:
                block_size = cache.storage_block_size
                dims = cache.dim if isinstance(cache.dim, list) else [cache.dim]
                if cache.cache_layout == "BnNBsD":
                    shape = (block_num, cache.num_head, block_size, *dims)
                elif cache.cache_layout == "BnBsND":
                    shape = (block_num, block_size, cache.num_head, *dims)
                else:
                    raise ValueError(
                        f"Creating cache tensor with cache_layout='{cache.cache_layout}' is not supported. "
                        f"Supported layouts are: {sorted(SUPPORTED_CACHE_LAYOUTS)}"
                    )
                numel = block_num * block_size * cache.num_head * cache.cache_dim_numel()
                if allocator == CacheAllocator.HBM:
                    cache_tensor = _alloc_aligned_hbm_tensor(device, cache.dtype, numel, shape)
                elif allocator == CacheAllocator.SWAPPED_MEMORY:
                    cache_tensor = torch_npu.empty_with_swapped_memory(shape, dtype=cache.dtype, device=device)
                else:
                    raise ValueError(
                        f"Creating cache tensor with allocator='{cache.allocator}' is not supported."
                    )
            elif cache.attn_type == "Mamba":
                shape = (block_num, *cache.shape)
                numel = block_num * cache.cache_dim_numel()
                if allocator == CacheAllocator.HBM:
                    cache_tensor = _alloc_aligned_hbm_tensor(device, cache.dtype, numel, shape)
                else:
                    raise ValueError(
                        f"Creating cache tensor with allocator='{cache.allocator}' is not supported "
                        f"for attn_type='{cache.attn_type}'."
                    )
            else:
                raise ValueError(
                    f"Creating cache tensor for attn_type='{cache.attn_type}' is not supported. "
                    f"Please add support in allocate_cache_tensors function."
                )

            cache.tensor_setter(cache_tensor)
            cache.tensor = cache_tensor


def calculate_fixed_block_memory_bytes(infer_config, cache_info: ModelCacheInfo) -> Tuple[Dict[str, int], int]:
    """Estimate reserved fixed-block cache memory by type and total footprint."""
    max_concurrency = infer_config.scheduler_config.batch_size_per_dp_rank
    per_type_block_num: Dict[str, int] = {}
    total_fixed_block_memory_bytes = 0

    for layer_info in cache_info.layer_infos:
        for cache in layer_info.caches:
            if not cache.needs_block:
                continue
            if cache.attn_type not in FIXED_BLOCK_ATTN_TYPES:
                continue

            group_key = cache.group_key
            if "SlidingWindow" in cache.attn_type:
                # In MTP (Multi-Token Prediction) scenario, ensure the cache can store all tokens
                # in the valid sliding window for both main model verification and MTP speculation.
                # Main model verification requires next_n + 1 positions, while MTP further speculates
                # next_n - 1 positions based on the main model's output, totaling 2 * next_n positions.
                # Pre-reserving 2 * next_n positions avoids frequent allocation failures during decode.
                block_size = cache.block_size
                fixed_block_num_per_batch = \
                    (2 * infer_config.model_config.next_n + cache.sliding_window + block_size - 1) \
                    // block_size
                # The additional blocks are designed for sliding window spanning across block boundaries,
                # ensuring all blocks within the window are preserved;
                fixed_block_num = max_concurrency * (fixed_block_num_per_batch + 1)
                # The additional one block is allocated for the null block.
                fixed_block_num += 1

                tmp_memory_bytes = 0
                if CacheAllocator(cache.allocator) == CacheAllocator.HBM:
                    tmp_memory_bytes = fixed_block_num * block_size * cache.num_head \
                        * cache.cache_dim_numel() * dtype_itemsize(cache.dtype)
            elif cache.attn_type == "Mamba":
                fixed_block_num = max_concurrency * (1 + cache.next_n) + 1
                tmp_memory_bytes = 0
                if CacheAllocator(cache.allocator) == CacheAllocator.HBM:
                    tmp_memory_bytes = fixed_block_num * cache.cache_dim_numel() * dtype_itemsize(cache.dtype)
            elif cache.attn_type == "RingCache":
                fixed_block_num = max_concurrency + 1  # One block per request, plus the null block.
                tmp_memory_bytes = 0
                if CacheAllocator(cache.allocator) == CacheAllocator.HBM:
                    tmp_memory_bytes = fixed_block_num * cache.block_size * cache.num_head \
                        * cache.cache_dim_numel() * dtype_itemsize(cache.dtype)
            else:
                raise AttributeError(
                        f"If other attention types {cache.attn_type} are added to FIXED_BLOCK_ATTN_TYPES, "
                        " please compute the corresponding fixed_block_num."
                    )

            if group_key in per_type_block_num and per_type_block_num[group_key] != fixed_block_num:
                raise ValueError(
                    f"Fixed-block caches sharing manager_key={group_key} must require the same block_num, "
                    f"but got {per_type_block_num[group_key]} and {fixed_block_num}."
                )
            per_type_block_num[group_key] = fixed_block_num
            total_fixed_block_memory_bytes += tmp_memory_bytes

    return per_type_block_num, total_fixed_block_memory_bytes


def calculate_block_num(
    infer_config,
    cache_info: ModelCacheInfo,
    offline_max_len=None,
    tp_group=None,
    extra_reserved_memory_bytes: int = 0,
) -> Dict[str, int]:
    """Calculate block count keyed by attention type."""
    block_num_by_type: Dict[str, int] = {}
    paged_manager_keys = set()
    paged_block_sizes_by_key: Dict[str, int] = {}
    paged_block_bytes_by_key: Dict[str, int] = {}
    cache_partition_sizes_by_key: Dict[str, int] = {}
    has_fixed_block_cache = False
    per_token_bytes = 0

    # First collect two kinds of metadata:
    # 1. fixed-block attention types, whose block count is determined by attention semantics
    #    rather than by available memory;
    # 2. non fixed-block types, whose block count is derived from the remaining memory budget.
    for layer_info in cache_info.layer_infos:
        for cache in layer_info.caches:
            if cache.attn_type in FIXED_BLOCK_ATTN_TYPES:
                has_fixed_block_cache = True
                continue
            group_key = cache.group_key
            block_size = cache.block_size
            if group_key in paged_block_sizes_by_key and paged_block_sizes_by_key[group_key] != block_size:
                raise ValueError(
                    "Caches sharing one paged attention manager must share block_size. "
                    f"manager_key={group_key}, attn_type={cache.attn_type}, block_sizes="
                    f"{sorted({paged_block_sizes_by_key[group_key], block_size})}"
                )

            cache_token_bytes = int(
                cache.cache_dim_numel() * cache.num_head * dtype_itemsize(cache.dtype) // cache.compress_ratio
            )
            paged_block_sizes_by_key[group_key] = block_size
            cache_partition_sizes_by_key[group_key] = (
                infer_config.parallel_config.offline_prefill_dp_group_size
                if infer_config.parallel_config.offline_prefill_dp_group_size > 1
                and cache.attn_type == "FullAttention"
                else 1
            )
            paged_manager_keys.add(group_key)
            if CacheAllocator(cache.allocator) == CacheAllocator.HBM:
                paged_block_bytes_by_key[group_key] = (
                    paged_block_bytes_by_key.get(group_key, 0) + block_size * cache_token_bytes
                )
                per_token_bytes += cache_token_bytes

    if has_fixed_block_cache:
        # Reserve memory for fixed-block caches first, so non fixed-block sizing only uses
        # the memory that remains after these mandatory allocations.
        fixed_block_num_by_type, fixed_block_memory_bytes = calculate_fixed_block_memory_bytes(
            infer_config=infer_config,
            cache_info=cache_info,
        )
        block_num_by_type.update(fixed_block_num_by_type)
    else:
        fixed_block_memory_bytes = 0

    if not paged_manager_keys:
        return block_num_by_type

    # In offline mode, block_num can be computed directly from the fixed token length.
    if offline_max_len:
        for manager_key in paged_manager_keys:
            paged_block_size = paged_block_sizes_by_key[manager_key]
            block_num = int((offline_max_len + paged_block_size - 1) / paged_block_size)
            local_concurrency = (
                infer_config.scheduler_config.batch_size_per_dp_rank
                // cache_partition_sizes_by_key[manager_key]
            )
            block_num = block_num * local_concurrency
            # The extra one block is allocated for the null block.
            block_num_by_type[manager_key] = block_num + 1

        # Validate that current free_memory can support all requested block memory
        paged_attention_memory_bytes = sum(
            block_num_by_type[manager_key] * paged_block_bytes_by_key.get(manager_key, 0)
            for manager_key in paged_manager_keys
        )
        required_memory_bytes = (
            paged_attention_memory_bytes
            + fixed_block_memory_bytes
            + extra_reserved_memory_bytes
        )
        free_memory, total_memory = torch.npu.mem_get_info()
        if required_memory_bytes > free_memory:
            raise MemoryError(
                f"Insufficient memory for offline mode cache allocation. "
                f"required={required_memory_bytes}, free={free_memory}, "
                f"extra_reserved={extra_reserved_memory_bytes}. "
                "Please reduce the length of requests or the total batch size."
            )
        return block_num_by_type

    # Estimate how many paged-attention tokens can fit into the configured
    # memory utilization budget after subtracting fixed-block cache memory.
    free_memory, total_memory = torch.npu.mem_get_info()
    used_memory = total_memory - free_memory

    mem_fraction_static = infer_config.scheduler_config.mem_fraction_static
    available_memory = (
        total_memory * mem_fraction_static
        - used_memory
        - fixed_block_memory_bytes
        - extra_reserved_memory_bytes
    )
    if available_memory <= 0:
        raise MemoryError(
            "No available memory for paged attention after fixed-block cache reservation. "
            f"used={used_memory}, fixed_block={fixed_block_memory_bytes}, "
            f"extra_reserved={extra_reserved_memory_bytes}, total={total_memory}, "
            f"mem_fraction_static={mem_fraction_static}, Please boost mem_fraction_static in yaml."
        )

    if per_token_bytes <= 0:
        raise MemoryError(
            "No HBM-backed paged-attention cache entry remains for dynamic block sizing. "
            "Please use offline mode or keep at least one paged cache entry in HBM."
        )

    # Convert the remaining memory budget to token capacity, then to block capacity.
    max_tokens = int(available_memory // per_token_bytes)
    if tp_group is not None and dist.is_available() and dist.is_initialized():
        # Different TP ranks may observe different free memory at startup, which can lead to
        # inconsistent paged-attention cache sizing inside the same TP domain. Synchronize the
        # locally computed token capacity with an all-reduce MIN so every rank in the TP
        # group allocates the same capacity using the most conservative memory budget.
        min_token_num_tensor = torch.tensor(
            [max_tokens],
            dtype=torch.int64,
            device=torch.device("npu", torch.npu.current_device()),
        )
        dist.all_reduce(min_token_num_tensor, op=dist.ReduceOp.MIN, group=tp_group)
        synced_max_tokens = int(min_token_num_tensor.item())
        if synced_max_tokens != max_tokens:
            logging.info(
                "Sync paged-attention token capacity across attn_tp_group: local=%s, synced_min=%s",
                max_tokens,
                synced_max_tokens,
            )
        max_tokens = synced_max_tokens

    block_num_by_type.update({
        manager_key: max_tokens // paged_block_sizes_by_key[manager_key]
        for manager_key in paged_manager_keys
    })

    # Ensure the computed paged-attention capacity can still satisfy the configured
    # maximum input length requirement.
    # Note: Although non_fixed_block_num blocks are allocated, the first block is reserved
    # as the null_block placeholder and does not participate in actual cache storage,
    # so the first block should be subtracted when calculating the supported token count.
    supported_tokens = min(
        (block_num_by_type[manager_key] - 1) * paged_block_sizes_by_key[manager_key]
        for manager_key in paged_manager_keys
    )
    required_tokens = infer_config.scheduler_config.max_prefill_tokens
    if supported_tokens - 1 < required_tokens:
        raise MemoryError(
            "Current memory cannot satisfy max input length requirement. "
            f"supported max tokens={supported_tokens}, required max tokens={required_tokens}, "
            f"fixed_block_memory_gb={fixed_block_memory_bytes / 1024**3:.2f}, "
            f"extra_reserved_memory_gb={extra_reserved_memory_bytes / 1024**3:.2f}"
        )

    return block_num_by_type


def _prepare_mamba_block_tables(
    requests: Sequence,
    mamba_manager: MambaManager,
    device: torch.device,
    batch_size: int = 0,
    is_prefill: bool = False,
) -> torch.Tensor:
    """Prepare request-state block table for Mamba caches."""
    table_width = 1 if is_prefill else 1 + mamba_manager.next_n
    null_block_id = mamba_manager.block_pool.get_null_block()
    block_table_tensor = torch.full(
        [batch_size, table_width],
        null_block_id,
        dtype=torch.int32,
        device=device,
    )
    if requests is None:
        return block_table_tensor

    block_table_list: List[List[int]] = []
    for request in requests:
        request_id = request.request_id
        block_ids = list(mamba_manager.req_to_blocks.get(request_id, []))
        valid_block_ids = block_ids[:table_width]
        if len(valid_block_ids) < table_width:
            # Dummy padding requests (request_id=-1, see scheduler._build_dummy_batch)
            # carry no allocation; a real request missing state blocks is a bug.
            if request_id < 0:
                valid_block_ids = valid_block_ids + [null_block_id] * (table_width - len(valid_block_ids))
            else:
                raise ValueError(
                    f"Mamba block table requires {table_width} blocks "
                    f"for request {request_id}, but got {len(valid_block_ids)} blocks: {valid_block_ids}."
                )
        block_table_list.append(valid_block_ids)

    actual_batch = len(block_table_list)
    if actual_batch > 0:
        block_table_tensor[:actual_batch, :] = torch.tensor(
            block_table_list,
            dtype=torch.int32,
            device=device,
        ).view(actual_batch, table_width)
    return block_table_tensor


class DecodeQueryLayout:
    """Read-only query metadata for a fixed-width, padded decode graph."""

    def __init__(self, batch_size, width, device, excluded_keys=()):
        self.shape = (batch_size, width)
        self.excluded_keys = excluded_keys
        self.lengths = torch.full((batch_size,), width, dtype=torch.long, device=device)
        self.cumulative = self.lengths.cumsum(0)
        self.rows = torch.arange(batch_size, device=device).repeat_interleave(width)
        self.offsets = torch.arange(width, device=device).repeat(batch_size)


def _append_decode_column(rows, previous_rows, table, null_id, upload):
    """Handle one new page per growing row when they share a column."""
    if len(rows) != len(previous_rows):
        return None

    column = None
    snapshot = previous_rows.copy()
    for i, (row, old) in enumerate(zip(rows, previous_rows)):
        if row == old:
            continue
        if len(row) != len(old) + 1 or (column is not None and column != len(old)):
            return None
        column = len(old)
        # Validate the entire prefix: SWA can also retire a page on append.
        snapshot[i] = old + [row[-1]]
        if snapshot[i] != row:
            return None

    if column is None:
        return previous_rows, table

    # Keep the upload shape fixed even for partially populated batches.
    values = [row[column] if len(row) > column else null_id for row in rows]
    values.extend([0] * (table.size(0) - len(rows)))
    patch = upload(torch.tensor(values, dtype=torch.int32, device="cpu").view(-1, 1))
    # The previous decode may still be reading table on another stream.
    updated = table.clone()
    updated[:, column:column + 1].copy_(patch)
    return snapshot, updated


def _stage_decode_table(manager, requests, batch_size, width, upload, cache):
    """Keep the graph shape fixed without converting unused columns from Python."""
    key = manager.manager_key
    null_id = manager.block_pool.get_null_block()
    rows = [manager.req_to_blocks.get(req.request_id, []) for req in requests or ()]
    signature = (batch_size, width, null_id)
    used = max(map(len, rows), default=0)
    if used > width:
        index = next(i for i, row in enumerate(rows) if len(row) > width)
        raise ValueError(
            f"block table for manager_key={key}, request_id={requests[index].request_id} exceeds max_block_num: "
            f"blocks={len(rows[index])}, max_block_num={width}"
        )
    if cache is not None and key in cache:
        previous_shape, previous_rows, table = cache[key]
        if signature == previous_shape:
            result = _append_decode_column(rows, previous_rows, table, null_id, upload)
            if result is not None:
                snapshot, updated = result
                cache[key] = (signature, snapshot, updated)
                return updated

    host = torch.zeros((batch_size, width), dtype=torch.int32, device="cpu")
    if null_id and used < width:
        host[:len(rows), used:].fill_(null_id)
    if used:
        values = [list(row) + [null_id] * (used - len(row)) for row in rows]
        host[:len(rows), :used] = torch.tensor(values, dtype=torch.int32, device="cpu")
    table = upload(host)
    if cache is not None:
        # These inputs are read-only. Never patch a device table still in flight.
        cache[key] = (signature, [list(row) for row in rows], table)
    return table


def prepare_block_tables(
    requests: Sequence,
    kv_cache_manager: KVCacheManager,
    max_block_num: Dict[str, int],
    device: torch.device,
    batch_size: int = 0,
    is_prefill: bool = False,
    *,
    host_to_device: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    table_cache: dict | None = None,
    layout: DecodeQueryLayout | None = None,
) -> Dict[str, torch.Tensor]:
    """Build padded tables locally before an optional asynchronous H2D transfer."""
    block_tables_by_key: Dict[str, torch.Tensor] = {}

    for manager in kv_cache_manager.single_type_managers:
        manager_key = manager.manager_key
        if layout is not None and manager_key in layout.excluded_keys:
            continue
        if manager.attn_type == "Mamba":
            block_tables_by_key[manager_key] = _prepare_mamba_block_tables(
                requests=requests,
                mamba_manager=manager,
                device=torch.device("cpu") if host_to_device else device,
                batch_size=batch_size,
                is_prefill=is_prefill,
            )
            if host_to_device is not None:
                block_tables_by_key[manager_key] = host_to_device(block_tables_by_key[manager_key])
            continue
        cur_max_block_num = max_block_num.get(manager_key) if isinstance(max_block_num, dict) else max_block_num
        if cur_max_block_num is None:
            raise ValueError(f"max_block_num is required for manager_key={manager_key}")

        if host_to_device is not None:
            block_tables_by_key[manager_key] = _stage_decode_table(
                manager, requests, batch_size, cur_max_block_num, host_to_device, table_cache,
            )
            continue
        null_block_id = manager.block_pool.get_null_block()
        block_table_tensor = torch.zeros([batch_size, cur_max_block_num], dtype=torch.int32, device=device)
        if requests is not None:
            block_table_list: List[List[int]] = []
            for request in requests:
                request_id = request.request_id
                blocks = manager.req_to_blocks.get(request_id, [])

                # Pad with null_block_id to max_block_num
                padded_blocks = list(blocks)
                if len(padded_blocks) > cur_max_block_num:
                    raise ValueError(
                        f"block table for manager_key={manager_key}, request_id={request_id} exceeds max_block_num: "
                        f"blocks={len(padded_blocks)}, max_block_num={cur_max_block_num}"
                    )
                if len(padded_blocks) < cur_max_block_num:
                    padded_blocks.extend([null_block_id] * (cur_max_block_num - len(padded_blocks)))

                block_table_list.append(padded_blocks)

            # Convert to tensor
            actual_batch = len(block_table_list)
            block_table_tensor[:actual_batch, :] = torch.tensor(block_table_list, dtype=torch.int32, device=device
                                                                ).view(actual_batch, -1)
        block_tables_by_key[manager_key] = block_table_tensor

    return block_tables_by_key


def prepare_slot_mapping(
    position_ids: torch.Tensor,
    actual_seq_lengths_cu_q: torch.Tensor,
    kv_cache_manager: KVCacheManager,
    block_tables: Dict[str, torch.Tensor],
    *,
    layout: DecodeQueryLayout | None = None,
) -> Dict[str, torch.Tensor]:
    """Compute slot mapping for each cache type from position_ids and block_tables."""
    slot_mapping_by_key: Dict[str, torch.Tensor] = {}

    if layout is not None:
        rows = layout.rows
    else:
        # Everything stays on device: no host sync per step. `output_size` is passed
        # so repeat_interleave does not reduce the repeat counts to infer the length.
        cu_q = actual_seq_lengths_cu_q
        row_starts = torch.cat([cu_q.new_zeros(1), cu_q[:-1]])
        q_lens = cu_q - row_starts
        num_tokens = position_ids.numel()
        rows = torch.repeat_interleave(
            torch.arange(q_lens.shape[0], device=position_ids.device),
            q_lens,
            output_size=num_tokens,
        )

    for manager in kv_cache_manager.single_type_managers:
        manager_key = manager.manager_key
        # Mamba state is addressed by block_table directly (one state block per
        # request), so it has no per-token slot mapping and emits no entry here.
        if manager.attn_type == "Mamba" or (layout is not None and manager_key in layout.excluded_keys):
            continue
        block_table = block_tables.get(manager_key)
        if block_table is None:
            raise ValueError(f"block_table is required for manager_key={manager_key}")
        cur_block_size = manager.block_size
        if block_table.shape[1] == 0:
            raise ValueError(f"block_table for manager_key={manager_key} must have non-zero width")
        compress_ratio = getattr(manager, "compress_ratio", 1)
        if compress_ratio > 1:
            continue

        null_block = manager.block_pool.get_null_block()
        if manager.attn_type == "RingCache":
            block_ids = block_table[rows, 0]
            slot_mapping = block_ids * cur_block_size + position_ids % cur_block_size
            # Only the current tail of each request survives; older writes would
            # collide after wrapping.
            invalid = block_ids == null_block
            if layout is None:
                within_request = torch.arange(num_tokens, device=position_ids.device) - row_starts[rows]
                invalid = invalid | (within_request < q_lens[rows] - cur_block_size)
            elif layout.shape[1] > cur_block_size:
                invalid = invalid | (layout.offsets < layout.shape[1] - cur_block_size)
            slot_mapping_by_key[manager_key] = slot_mapping.masked_fill(invalid, -1)
            continue

        block_indices = position_ids // cur_block_size
        flat_block_table = block_table.view(-1)
        block_ids = flat_block_table.gather(
            0,
            rows * block_table.shape[1] + block_indices,
        )
        slot_mapping = block_ids * cur_block_size + position_ids % cur_block_size
        slot_mapping_by_key[manager_key] = slot_mapping

    return slot_mapping_by_key
