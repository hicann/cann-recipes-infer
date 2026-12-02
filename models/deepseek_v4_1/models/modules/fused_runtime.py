# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0.
"""Decode runtime helpers for fused RoPE caching, metadata preparation, and warmup."""

import torch

from executor.utils.stream_utils import npu_stream_switch, record_event, record_stream, wait_event


def wait_fused_metadata(metadata):
    ready = metadata.pop("fused_rope_ready", None)
    if ready is not None:
        ready.wait()


def get_fused_rope(metadata, key, half=False):
    wait_fused_metadata(metadata)
    cache = metadata.setdefault("fused_rope", {})
    signature = (key, half)
    if signature not in cache:
        pair = (value.reshape(-1, 64) for value in metadata["cos_sin"][key])
        if half:
            pair = (value[:, ::2] for value in pair)
        cache[signature] = tuple(value.float().contiguous() for value in pair)
    return cache[signature]


def register_decode_backend(owner, name, warmup, *, rope_specs=(), prepare=None, needs_metadata=True):
    model = owner.model
    if not hasattr(model, "decode_backend_warmups"):
        model.decode_backend_warmups = {}
        model.warmup_needs_metadata = False
        model.decode_rope_specs = set()
        model.decode_metadata_steps = []
        model.decode_metadata_events = []
    model.decode_backend_warmups[name] = warmup
    model.warmup_needs_metadata |= needs_metadata
    model.decode_rope_specs.update(rope_specs)
    if prepare is not None:
        model.decode_metadata_steps.append(prepare)
    if ((rope_specs or prepare is not None) and not model.decode_metadata_events
            and owner.enable_multi_streams and owner.infer_config.model_config.exe_mode != "ge_graph"):
        model.decode_metadata_events = [torch.npu.Event() for _ in range(2)]


def prepare_decode_metadata(model, metadata):
    metadata["fused_rope"] = {}
    metadata["fused_rope_ready"] = None
    if not model.decode_rope_specs and not model.decode_metadata_steps:
        return
    events = model.decode_metadata_events
    enabled = bool(events)
    stream = metadata["metadata_stream"]
    main_stream = torch.npu.current_stream() if enabled else None
    record_event(enabled, events, 0)
    with npu_stream_switch(enabled, stream):
        wait_event(enabled, events, 0)
        for key, half in sorted(model.decode_rope_specs):
            for tensor in metadata["cos_sin"][key]:
                record_stream(enabled, tensor, stream)
            for tensor in get_fused_rope(metadata, key, half):
                record_stream(enabled, tensor, main_stream)
        for prepare in model.decode_metadata_steps:
            prepare(metadata, enabled, stream, main_stream)
        record_event(enabled, events, 1)
    metadata["fused_rope_ready"] = events[1] if enabled else None


def warmup_decode(owner, model_inputs):
    model = owner.model
    metadata = dict(model_inputs["attn_metadata"])
    x = metadata["position_ids"].reshape(-1)
    if model.warmup_needs_metadata:
        metadata["kernel_metadata"] = {}
        x = torch.full((x.numel(), owner.config.hidden_size), 0.01, dtype=torch.bfloat16, device=x.device)
        metadata["cos_sin"] = model.generate_cos_sin(metadata, x)
        owner.generate_kernel_metadata(metadata)
        torch.npu.synchronize()
        prepare_decode_metadata(model, metadata)
    for layer in model.layers:
        attention = layer.attn
        cache = model.kv_cache_by_layer[attention.layer_idx]
        for warmup in model.decode_backend_warmups.values():
            warmup(attention, cache, x, metadata)
