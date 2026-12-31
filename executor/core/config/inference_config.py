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

"""Unified inference configuration.

This module contains all configuration classes for the inference framework:
- DataConfig: Data and sequence configuration
- ModelConfig: Model-specific configuration
- SpeculativeConfig: Speculative decoding method and draft-model configuration
- ParallelConfig: Parallel execution configuration
- SchedulerConfig: Request scheduler configuration
- InferenceConfig: Unified configuration container
"""
import logging
import os
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
from typing import Literal
import torch
import torch_npu  # noqa: F401  # Registers torch.npu device APIs.

from executor.core.support_models import apply_model_parallel_config


# Default profiling windows: decode skips the first 3 steps and profiles the next 3;
# prefill and multimodal encoding each profile one scheduler step.
DEFAULT_PROFILER_CONFIG = {
    "decode": {
        "skip_first": 3,
        "active": 3,
    },
    "prefill": {
        "skip_first": 0,
        "active": 1,
    },
    "mm_encode": {
        "skip_first": 0,
        "active": 1,
    },
}


class PlatformVersion(Enum):
    """Supported platform versions for the refactored executor."""

    A2 = "A2"
    A3 = "A3"
    ASCEND_950 = "950"

    def is_ascend_950(self) -> bool:
        """Return whether the platform is Ascend 950."""
        return self is PlatformVersion.ASCEND_950

    @classmethod
    @lru_cache(maxsize=1)
    def get_device_name(cls) -> str:
        try:
            return torch.npu.get_device_name()
        except Exception:
            return ""

    @classmethod
    def detect(cls) -> "PlatformVersion | None":
        """Detect platform from current NPU device name."""
        device_name = cls.get_device_name()
        if "950" in device_name:
            return cls.ASCEND_950
        if "910_93" in device_name:
            return cls.A3
        if "910B" in device_name:
            return cls.A2
        logging.error("Failed to detect platform version from NPU device name: %r", device_name)
        return None

    @classmethod
    def from_value(cls, value: "PlatformVersion | str") -> "PlatformVersion":
        """Normalize YAML/string input to a platform enum."""
        if isinstance(value, cls):
            return value
        try:
            return cls(value)
        except ValueError as exc:
            expected = [member.value for member in cls]
            raise ValueError(
                f"platform_version={value!r} is not supported, expected one of {expected}"
            ) from exc


def parse_profiler_config(raw_config=None):
    """Validate phase windows and merge defaults without mutating the input."""
    raw_config = {} if raw_config is None else raw_config
    if not isinstance(raw_config, dict) or raw_config.keys() - DEFAULT_PROFILER_CONFIG.keys():
        raise ValueError("model_config.profiler_config must be a mapping of decode, prefill, mm_encode")
    result = {}
    for phase, defaults in DEFAULT_PROFILER_CONFIG.items():
        window = raw_config.get(phase, {})
        if not isinstance(window, dict) or window.keys() - {"skip_first", "active"}:
            raise ValueError(f"model_config.profiler_config.{phase} must be a mapping of skip_first, active")
        window = {**defaults, **window}
        if type(window["skip_first"]) is not int or window["skip_first"] < 0:
            raise ValueError(f"model_config.profiler_config.{phase}.skip_first must be an integer >= 0")
        if type(window["active"]) is not int or window["active"] < 1:
            raise ValueError(f"model_config.profiler_config.{phase}.active must be an integer >= 1")
        result[phase] = window
    return result


@dataclass
class DataConfig:
    """Data configuration for inference.

    Attributes:
        dataset: Dataset name (e.g., "default", "LongBench") (default: "default")
        dataset_path: Path to the dataset (default: "")
        input_truncated_len: Max prompt length passed to the tokenizer for
            truncation; None disables truncation (default: 256)
        temperature: Sampling temperature. Use 0 for greedy decoding. (default: 0.0)
    """
    dataset: str = "default"
    dataset_path: str = ""
    input_truncated_len: int = 256
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    seed: int | None = None

    @classmethod
    def from_dict(cls, data_config_dict: dict) -> "DataConfig":
        """Create DataConfig from YAML-parsed dictionary."""
        data_config = cls(
            dataset=data_config_dict.get("dataset", "default"),
            dataset_path=data_config_dict.get("dataset_path", ""),
            input_truncated_len=data_config_dict.get("input_truncated_len", 256),
            temperature=data_config_dict.get("temperature", 0.0),
            top_p=data_config_dict.get("top_p", 1.0),
            top_k=data_config_dict.get("top_k", 0),
            seed=data_config_dict.get("seed", None)
        )
        data_config._validate()
        return data_config

    def _validate(self):
        """Validate data configuration parameters."""
        if self.temperature < 0.0:
            raise ValueError(
                f"temperature must be non-negative, got {self.temperature}"
            )
        if not 0 <= self.top_p <= 1:
            raise ValueError(
                f"top_p must be in [0, 1], got {self.top_p}"
            )
        if self.top_k < 0:
            raise ValueError(
                f"top_k must be non-negative, got {self.top_k}"
            )


@dataclass
class ModelConfig:
    """Model-specific configuration for inference.

    Attributes:
        model_name: Name of the model (default: "model")
        model_path: Path to the model weights (default: "")
        output_path: Path to save the output, log, profiling, graph cache etc. (default: "")
        dtype: Data type for model weights and computation (default: "bfloat16")
        with_ckpt: Whether to load checkpoint (default: True)
        enable_load_weight_prefetch: Prefetch safetensors files into the host page cache (default: False)
        enable_load_weight_stagger: Stagger safetensors file loading order by local rank (default: False)
        next_n: Legacy native-MTP proposal width (default: 0). When
            ``speculative_config`` is absent, a positive value is normalized to
            ``method="mtp"``. An explicit ``speculative_config`` takes
            precedence and its ``num_speculative_tokens`` value is backfilled
            here for model-side compatibility.

        exe_mode: Execution mode (eager, ge_graph, npugraph_ex) (default: "eager")
        enable_cache_compile: Enable cache compilation (default: False)
        enable_static_kernel: Enable static kernel acceleration for npugraph_ex inference (default: False)
        enable_dynamic_graph: Whether to use dynamic graph compilation (default: True)
        force_eplb: Whether to enable force expert load balancing for MoE models (default: False)

        enable_profiler: Enable profiler (default: False)
        profiler_config: Profiler windows (default: (skip_first, active): decode=(3, 3), prefill/mm_encode=(0, 1))
        enable_weight_nz: Whether to enable NZ format for weights (default: True)
        enable_hadamard: Whether to enable Hadamard transform for supported quantized models (default: False)
        hadamard_weight_path: Path to offline Hadamard transform weights (default: "")
    """
    model_name: str = "model"
    model_path: str = ""
    output_path: str = ""
    dtype: str = "bfloat16"
    with_ckpt: bool = True
    next_n: int = 0
    platform_version: PlatformVersion = PlatformVersion.A3

    exe_mode: str = "eager"
    enable_cache_compile: bool = False
    enable_static_kernel: bool = False
    enable_dynamic_graph: bool = True
    force_eplb: bool = False

    enable_profiler: bool = False
    profiler_config: dict = field(default_factory=dict)

    enable_weight_nz: bool = True
    enable_hadamard: bool = False
    hadamard_weight_path: str = ""

    custom_params: dict = field(default_factory=dict)
    enable_load_weight_prefetch: bool = False
    enable_load_weight_stagger: bool = False

    @classmethod
    def from_dict(cls, model_config_dict: dict) -> "ModelConfig":
        """Create ModelConfig from YAML-parsed dictionary."""
        # Priority: YAML > detected NPU device name > default "A3"
        platform_version_raw = model_config_dict.get("platform_version")
        if platform_version_raw is None:
            detected_platform = PlatformVersion.detect()
            if detected_platform is not None:
                platform_version_raw = detected_platform.value
            else:
                platform_version_raw = PlatformVersion.A3.value
                logging.warning(
                    "Platform version is not configured and auto detection failed; using default %s.",
                    platform_version_raw,
                )
        model_config_dict["platform_version"] = platform_version_raw
        model_config = cls(
            model_name=model_config_dict.get("model_name", "model"),
            model_path=model_config_dict.get("model_path", ""),
            output_path=model_config_dict.get("output_path", ""),
            dtype=model_config_dict.get("dtype", "bfloat16"),
            with_ckpt=model_config_dict.get("with_ckpt", True),
            enable_load_weight_prefetch=model_config_dict.get("enable_load_weight_prefetch", False),
            enable_load_weight_stagger=model_config_dict.get("enable_load_weight_stagger", False),
            next_n=model_config_dict.get("next_n", 0),
            platform_version=PlatformVersion.from_value(platform_version_raw),
            exe_mode=model_config_dict.get("exe_mode", "eager"),
            enable_cache_compile=model_config_dict.get("enable_cache_compile", False),
            enable_static_kernel=model_config_dict.get("enable_static_kernel", False),
            enable_dynamic_graph=model_config_dict.get("enable_dynamic_graph", True),
            force_eplb=model_config_dict.get("force_eplb", False),
            enable_profiler=model_config_dict.get("enable_profiler", False),
            profiler_config=parse_profiler_config(model_config_dict.get("profiler_config")),
            enable_weight_nz=model_config_dict.get("enable_weight_nz", True),
            enable_hadamard=model_config_dict.get("enable_hadamard", False),
            hadamard_weight_path=model_config_dict.get("hadamard_weight_path", ""),
            custom_params=model_config_dict.get("custom_params", {}),
        )
        model_config._validate()
        return model_config

    def _validate(self):
        """Validate model configuration consistency."""
        if not isinstance(self.enable_load_weight_prefetch, bool):
            raise ValueError("enable_load_weight_prefetch must be a boolean")
        if not isinstance(self.enable_load_weight_stagger, bool):
            raise ValueError("enable_load_weight_stagger must be a boolean")
        self.platform_version = PlatformVersion.from_value(self.platform_version)
        if self.exe_mode not in ["eager", "ge_graph", "npugraph_ex"]:
            raise ValueError(
                f"exe_mode={self.exe_mode} is not supported, expected one of ['eager', 'ge_graph', 'npugraph_ex']"
            )
        if self.enable_static_kernel and self.exe_mode != "npugraph_ex":
            raise ValueError("enable_static_kernel only supports exe_mode='npugraph_ex'")

        if self.exe_mode == "npugraph_ex" or self.platform_version.is_ascend_950():
            os.environ["TASK_QUEUE_ENABLE"] = "1"  # npugraph_ex only supports TASK_QUEUE_ENABLE 0 or 1
        else:
            os.environ["TASK_QUEUE_ENABLE"] = "2"  # 2: default value, opt host perf in eager

        if self.exe_mode == "ge_graph" and self.enable_dynamic_graph:
            logging.warning(
                "When exe_mode is set to 'ge_graph', only static graph mode is supported; "
                "enable_dynamic_graph=True will be ignored."
            )

        if self.custom_params.get("enable_prefix_cache", False):
            if self.model_name != "deepseek_v4_1":
                raise ValueError("enable_prefix_cache only supports model_name='deepseek_v4_1'.")
            prefix_cache_hit_ratio = self.custom_params.get("prefix_cache_hit_ratio", 0.0)
            if not 0.0 < prefix_cache_hit_ratio < 1.0:
                raise ValueError("prefix_cache_hit_ratio must be in the open interval (0, 1)")
            if any(
                self.custom_params.get(name, False)
                for name in ("enable_prefill_skip", "enable_afd", "enable_ced_prefill_tail")
            ):
                raise ValueError(
                    "enable_prefix_cache conflicts with enable_prefill_skip, enable_afd, or enable_ced_prefill_tail."
                )


@dataclass
class SpeculativeConfig:
    """Configuration shared by speculative decoding backends.

    ``num_speculative_tokens`` is the feature switch: zero disables speculative
    decoding and a positive value requires a backend ``method``. ``mtp`` selects
    the model's native MTP implementation; other values are resolved by the
    speculative backend registry. ``confidence_threshold`` must be in
    ``[0.0, 1.0]`` when speculation is enabled. ``draft_temperature`` selects
    the proposal distribution independently from each request's target
    temperature; ``None`` preserves the target temperature. An empty
    ``draft_model_path`` reuses ``model_config.model_path``.
    ``enable_drafter_fused_decode`` runs target verification and the next DSpark proposal in one decode call.
    """

    num_speculative_tokens: int = 0
    method: str | None = None
    draft_model_path: str | None = None
    confidence_threshold: float = 0.0
    draft_temperature: float | None = None
    markov_lmhead_tp_size: int = 1
    enable_drafter_fused_decode: bool = False

    @property
    def enabled(self) -> bool:
        return self.num_speculative_tokens > 0

    def uses_method(self, method: str) -> bool:
        """Return whether speculative decoding is enabled with ``method``."""
        return self.enabled and self.method == method

    @classmethod
    def from_dict(cls, speculative_config_dict: dict) -> "SpeculativeConfig":
        if not isinstance(speculative_config_dict, dict):
            raise TypeError("speculative_config must be a mapping")
        method = speculative_config_dict.get("method")
        config = cls(
            num_speculative_tokens=int(speculative_config_dict.get("num_speculative_tokens", 0)),
            method=str(method).lower() if method is not None else None,
            draft_model_path=speculative_config_dict.get("draft_model_path"),
            confidence_threshold=float(
                speculative_config_dict.get("confidence_threshold", 0.0)
            ),
            draft_temperature=(
                float(speculative_config_dict["draft_temperature"])
                if speculative_config_dict.get("draft_temperature") is not None
                else None
            ),
            markov_lmhead_tp_size=int(
                speculative_config_dict.get("markov_lmhead_tp_size", 1)
            ),
            enable_drafter_fused_decode=speculative_config_dict.get("enable_drafter_fused_decode", False),
        )
        config.validate()
        return config

    @classmethod
    def from_legacy_model_config(cls, model_config_dict: dict) -> "SpeculativeConfig":
        next_n = int(model_config_dict.get("next_n", 0))
        config = cls(
            num_speculative_tokens=next_n,
            method="mtp" if next_n > 0 else None,
        )
        config.validate()
        return config

    def validate(self):
        """Validate speculative options for factories and enclosing configurations."""
        if not isinstance(self.enable_drafter_fused_decode, bool):
            raise TypeError("speculative_config.enable_drafter_fused_decode must be a bool.")
        if self.num_speculative_tokens < 0:
            raise ValueError(
                "speculative_config.num_speculative_tokens must be non-negative, "
                f"got {self.num_speculative_tokens}"
            )
        if self.draft_temperature is not None and self.draft_temperature < 0.0:
            raise ValueError(
                "speculative_config.draft_temperature must be non-negative, "
                f"got {self.draft_temperature}"
            )
        if isinstance(self.markov_lmhead_tp_size, bool) or self.markov_lmhead_tp_size <= 0:
            raise ValueError(
                "speculative_config.markov_lmhead_tp_size must be a positive integer, "
                f"got {self.markov_lmhead_tp_size}"
            )
        if not self.enabled:
            return
        if not self.method or self.method == "none":
            raise ValueError(
                "speculative_config.method must select a draft backend when "
                "num_speculative_tokens is greater than 0"
            )
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError(
                "speculative_config.confidence_threshold must be "
                f"in [0.0, 1.0], got {self.confidence_threshold}"
            )


@dataclass
class ParallelConfig:
    """Unified parallel configuration for distributed inference.

    Attributes:
        world_size: Total number of processes (default: 1)
        global_rank: Global rank of this process (default: 0)
        local_rank: Local rank on the node (default: 0)
        local_world_size: Number of local processes supplied by the launcher (0 if unknown)
        attn_tp_size: Tensor parallelism size for attention (default: 1)
        offline_prefill_dp_group_size: Number of ranks sharing an offline Prefill batch (default: 1)
        moe_tp_size: Tensor parallelism size for MoE (default: 1)
        embed_tp_size: Tensor parallelism size for embedding (default: 1)
        lmhead_tp_size: Tensor parallelism size for LM head (default: 1)
        dense_tp_size: Tensor parallelism size for dense layers (default: 1)
        shared_tp_size: Tensor parallelism size for shared expert layers (default: 1)
        o_proj_tp_size: Tensor parallelism size for output projection (default: 1)
        moe_ep_size: Expert parallelism size for MoE (default: 1)
        cp_size: context parallelism size (default: 1)
    """
    # Basic info
    world_size: int = 1
    global_rank: int = 0
    local_rank: int = 0

    attn_tp_size: int = 1
    attn_dp_size: int = 1  # This will be calculated based on world_size and attn_tp_size
    offline_prefill_dp_group_size: int = 1
    cp_prefill_dp_size: int = 1  # This will be calculated based on world_size, attn_tp_size and cp_size
    embed_tp_size: int = 1
    embed_dp_size: int = 1  # This will be calculated based on world_size and embed_tp_size
    moe_tp_size: int = 1
    moe_ep_size: int = 1  # This will be calculated based on world_size and moe_tp_size
    lmhead_tp_size: int = 1
    dense_tp_size: int = 1
    shared_tp_size: int = 1
    o_proj_tp_size: int = 1

    # Other parallelism
    cp_size: int = 1
    local_world_size: int = 0

    @classmethod
    def from_dict(cls, parallel_config_dict: dict, global_rank: int, local_rank: int,
                  local_world_size: int = 0) -> "ParallelConfig":
        """Create ParallelConfig from YAML-parsed dictionary."""
        parallel_config = cls(
            global_rank=global_rank,
            local_rank=local_rank,
            local_world_size=local_world_size,
            world_size=parallel_config_dict.get("world_size", 1),
            attn_tp_size=parallel_config_dict.get("attn_tp_size", 1),
            offline_prefill_dp_group_size=parallel_config_dict.get(
                "offline_prefill_dp_group_size", 1
            ),
            moe_tp_size=parallel_config_dict.get("moe_tp_size", 1),
            embed_tp_size=parallel_config_dict.get("embed_tp_size", 1),
            lmhead_tp_size=parallel_config_dict.get("lmhead_tp_size", 1),
            dense_tp_size=parallel_config_dict.get("dense_tp_size", 1),
            shared_tp_size=parallel_config_dict.get("shared_tp_size", 1),
            o_proj_tp_size=parallel_config_dict.get("o_proj_tp_size", 1),
            cp_size=parallel_config_dict.get("cp_size", 1),
        )
        parallel_config._validate()

        parallel_config.attn_dp_size = parallel_config.world_size // parallel_config.attn_tp_size
        # CP prefill uses all CP ranks to process the same request batch, so the
        # prefill DP view must include cp_size in the partitioning.
        parallel_config.cp_prefill_dp_size = (
            parallel_config.world_size // (parallel_config.attn_tp_size * parallel_config.cp_size)
        )
        parallel_config.moe_ep_size = parallel_config.world_size // parallel_config.moe_tp_size
        parallel_config.embed_dp_size = parallel_config.world_size // parallel_config.embed_tp_size
        return parallel_config

    def _validate(self):
        """Validate parallel configuration consistency."""
        if self.world_size <= 0:
            raise ValueError(f"world_size must be positive, got {self.world_size}")

        if self.world_size % self.attn_tp_size != 0:
            raise ValueError(f"world_size={self.world_size} not divisible by attn_tp_size={self.attn_tp_size}")
        if (
            self.offline_prefill_dp_group_size <= 0
            or self.world_size % self.offline_prefill_dp_group_size != 0
        ):
            raise ValueError(
                "offline_prefill_dp_group_size="
                f"{self.offline_prefill_dp_group_size} must be positive and divide "
                f"world_size={self.world_size}"
            )
        if self.world_size % self.moe_tp_size != 0:
            raise ValueError(f"world_size={self.world_size} not divisible by moe_tp_size={self.moe_tp_size}")
        if self.world_size % self.embed_tp_size != 0:
            raise ValueError(f"world_size={self.world_size} not divisible by embed_tp_size={self.embed_tp_size}")
        if self.world_size % self.lmhead_tp_size != 0:
            raise ValueError(f"world_size={self.world_size} not divisible by lmhead_tp_size={self.lmhead_tp_size}")
        if self.world_size % self.dense_tp_size != 0:
            raise ValueError(f"world_size={self.world_size} not divisible by dense_tp_size={self.dense_tp_size}")
        if self.world_size % self.shared_tp_size != 0:
            raise ValueError(f"world_size={self.world_size} not divisible by shared_tp_size={self.shared_tp_size}")
        if self.world_size % self.o_proj_tp_size != 0:
            raise ValueError(f"world_size={self.world_size} not divisible by o_proj_tp_size={self.o_proj_tp_size}")
        if self.world_size % self.cp_size != 0:
            raise ValueError(f"world_size={self.world_size} not divisible by cp_size={self.cp_size}")
        if self.cp_size > 1:
            if self.cp_size != self.world_size:
                raise ValueError(
                    f"Phase1 prefill CP requires cp_size == world_size, "
                    f"got cp_size={self.cp_size}, world_size={self.world_size}"
                )
            if self.attn_tp_size != 1:
                raise ValueError(
                    f"Phase1 prefill CP does not support attention TP, "
                    f"got attn_tp_size={self.attn_tp_size}"
                )

    def validate_model_config(self, hf_config):
        """Validate against model-specific configuration."""
        if hasattr(hf_config, "num_experts"):
            num_experts = getattr(hf_config, "num_experts", None)
            if num_experts is not None and self.moe_ep_size > 0:
                if num_experts % self.moe_ep_size != 0:
                    raise ValueError(f"num_experts={num_experts} not divisible by moe_ep_size={self.moe_ep_size}")

        if hasattr(hf_config, "num_attention_heads"):
            num_heads = getattr(hf_config, "num_attention_heads", None)
            if num_heads is not None and self.attn_tp_size > 0:
                if num_heads % self.attn_tp_size != 0:
                    raise ValueError(
                        f"num_attention_heads={num_heads} not divisible by attn_tp_size={self.attn_tp_size}"
                    )


@dataclass
class SchedulerConfig:
    """Configuration for the request scheduler.

    Attributes:
        batch_size: Global batch size across all ranks (default: 1)
        max_new_tokens: Maximum number of tokens to generate per request (default: 32)
        max_prefill_tokens: Maximum packed prompt tokens per prefill batch (default: 0, disabled)
        max_mm_encode_tokens: Global multimodal token packing target for one MM Encode step.
            A value <= 0 disables the target. With multiple Prefill DP replicas,
            each replica uses this value divided by cp_prefill_dp_size and rounded up.
        batch_size_per_dp_rank: Batch size per rank for distributed inference (default: 1)
        mem_fraction_static: Fraction of device memory reserved for static allocation (default: 0.85)
        block_size: Number of tokens contained in one KV cache block (default: 128)
        cp_mini_batch: Maximum number of requests scheduled in each CP prefill step.
            A value < 0 disables this extra cap.
        num_reserved_decode_tokens: Per-in-flight-request KV reservation used by
            online PD decode admission control.  Each request in the prealloc /
            transfer / running pipeline reserves this many tokens of KV space
            for its near-future decode steps; new requests are not admitted if
            granting their input + reservation would push the pool below this
            margin.  Smaller value = higher throughput but more retraction
            churn under bursty load.
        prefill_timing_rounds: Number of prefill executions used for average
            latency measurement when the request is not split into minibatches.
    """
    batch_size: int = 1
    max_new_tokens: int = 32
    max_prefill_tokens: int = 0
    batch_size_per_dp_rank: int = 1  # This will be calculated based on batch_size and parallel config
    mem_fraction_static: float = 0.85
    block_size: int = 128
    num_reserved_decode_tokens: int = 64
    cp_mini_batch: int = -1
    max_mm_encode_tokens: int = 0
    prefill_timing_rounds: int = 3
    rand_prompt_rate: float = 0.0
    zos_enabled: bool = False  # Overlap offline decode with the previous host update.

    def __post_init__(self):
        if not isinstance(self.zos_enabled, bool):
            raise ValueError("scheduler_config.zos_enabled must be a boolean")
        self.rand_prompt_rate = float(self.rand_prompt_rate)
        if not 0 <= self.rand_prompt_rate <= 1:
            raise ValueError("rand_prompt_rate must be in [0, 1]")

    @classmethod
    def from_dict(cls, scheduler_config_dict: dict) -> "SchedulerConfig":
        """Create SchedulerConfig from YAML-parsed dictionary."""
        return cls(
            batch_size=scheduler_config_dict.get("batch_size", 1),
            max_new_tokens=scheduler_config_dict.get("max_new_tokens", 32),
            max_prefill_tokens=scheduler_config_dict.get("max_prefill_tokens", 0),
            max_mm_encode_tokens=scheduler_config_dict.get("max_mm_encode_tokens", 0),
            mem_fraction_static=scheduler_config_dict.get("mem_fraction_static", 0.85),
            block_size=scheduler_config_dict.get("block_size", 128),
            num_reserved_decode_tokens=scheduler_config_dict.get(
                "num_reserved_decode_tokens", 64
            ),
            cp_mini_batch=scheduler_config_dict.get("cp_mini_batch", -1),
            prefill_timing_rounds=max(1, scheduler_config_dict.get("prefill_timing_rounds", 3)),
            zos_enabled=scheduler_config_dict.get("zos_enabled", False),
            rand_prompt_rate=scheduler_config_dict.get(
                "rand_prompt_rate", 0.0
            ),
        )


@dataclass
class DisaggConfig:
    """Configuration for PD disaggregation runtime."""

    disaggregation_mode: str = "NONE"
    bootstrap_host: str = "0.0.0.0"
    bootstrap_port: int = 18800
    # Selects which TransferEngine subclass KVTransferManager constructs via
    # build_transfer_engine() (in executor/online/kv_transfer/transfer_engine.py):
    #   "memfabric" (default) -> AscendTransferEngine using memfabric_hybrid
    #   "mooncake"            -> MooncakeAscendTransferEngine using
    #                            mooncake.engine.TransferEngine (HIXL backend)
    # Default keeps current behaviour byte-for-byte; mooncake is opt-in.
    engine_backend: Literal["memfabric", "mooncake"] = "memfabric"
    # MemFabric config store address, tcp://<P primary IP>:<port>. All ranks
    # (prefill + decode, all instances) must agree on this single URL.
    # Memfabric-specific: ignored when engine_backend == "mooncake".
    store_url: str = ""
    # True only on the PREFILL instance-0 leader node — the sole node that
    # should run create_config_store. Set explicitly by server.py based on
    # node_index/role; combining with local_rank==0 inside the engine picks
    # exactly one worker out of the whole service.
    # Memfabric-specific: ignored when engine_backend == "mooncake".
    is_store_creator_node: bool = False
    # Local IP advertised to PD peers as this rank's contact address. Sourced
    # from the launch config (--ips[node_index]) so the auto-detection magic
    # never sees ambiguous multi-NIC hosts.
    local_ip: str = ""


@dataclass
class EvalConfig:
    """Configuration for optional offline dataset evaluation."""

    enable: bool = False
    backend: Literal["offline", "online"] = "offline"
    datasets: str = ""
    dataset_local_path: str = ""

    @classmethod
    def from_dict(cls, values: dict | None) -> "EvalConfig":
        values = values or {}
        result = cls(**{key: values[key] for key in (
            "enable", "backend", "datasets", "dataset_local_path",
        ) if key in values})
        if result.backend not in ("offline", "online"):
            raise ValueError(f"unsupported evaluation backend: {result.backend}")
        return result


@dataclass
class InferenceConfig:
    """Unified inference configuration loaded from YAML with structured access."""
    # Nested configuration objects
    model_config: ModelConfig
    data_config: DataConfig
    parallel_config: ParallelConfig
    scheduler_config: SchedulerConfig
    disagg_config: DisaggConfig = field(default_factory=DisaggConfig)
    speculative_config: SpeculativeConfig | None = None
    eval_config: EvalConfig = field(default_factory=EvalConfig)

    def __post_init__(self):
        if self.speculative_config is None:
            self.speculative_config = SpeculativeConfig.from_legacy_model_config(
                {"next_n": self.model_config.next_n},
            )
        else:
            self.speculative_config.validate()
        self.model_config.next_n = self.speculative_config.num_speculative_tokens
        if self.scheduler_config.zos_enabled and self.model_config.model_name != "deepseek_v4_1":
            raise ValueError(f"ZOS only supports deepseek_v4_1, got {self.model_config.model_name}.")
        if self.model_config.custom_params.get("enable_autofuse", False):
            model = self.model_config
            if model.model_name != "deepseek_v4_1" or not self.speculative_config.uses_method("dspark"):
                raise ValueError(
                    "AutoFuse requires deepseek_v4_1 with speculative_config.method=dspark, "
                    f"got {model.model_name}/{self.speculative_config.method}."
                )
        if self.speculative_config.enable_drafter_fused_decode:
            model = self.model_config
            if model.model_name != "deepseek_v4_1" or not self.speculative_config.uses_method("dspark"):
                raise ValueError("Fused decode requires deepseek_v4_1, method=dspark and num_speculative_tokens > 0.")
            if model.exe_mode not in ("eager", "npugraph_ex"):
                raise ValueError("Fused DSpark decode requires eager or npugraph_ex.")
            if self.disagg_config.disaggregation_mode in ("PREFILL", "DECODE") or model.custom_params.get("enable_afd"):
                raise ValueError("Fused DSpark decode does not support PD or attention/FFN disaggregation.")
        if self.model_config.custom_params.get("enable_prefix_cache", False) and self.parallel_config.cp_size > 1:
            raise ValueError("enable_prefix_cache does not support cp_size > 1.")

    @classmethod
    def from_dict(
        cls,
        yaml_dict: dict,
        global_rank: int,
        local_rank: int,
        disagg_config: "DisaggConfig | None" = None,
        local_world_size: int = 0,
    ) -> "InferenceConfig":
        """Create InferenceConfig from YAML-parsed dictionary."""

        model_config_dict = yaml_dict.get("model_config", {})
        if "next_n" in model_config_dict:
            logging.warning(
                "model_config.next_n is deprecated and will be removed in a future release; "
                "use speculative_config.num_speculative_tokens and speculative_config.method instead."
            )
        if "speculative_config" in yaml_dict:
            speculative_config = SpeculativeConfig.from_dict(yaml_dict["speculative_config"])
            if ("next_n" in model_config_dict
                    and int(model_config_dict["next_n"]) != speculative_config.num_speculative_tokens):
                raise ValueError(
                    "model_config.next_n conflicts with speculative_config.num_speculative_tokens; "
                    "remove the legacy next_n setting."
                )
        else:
            speculative_config = SpeculativeConfig.from_legacy_model_config(model_config_dict)

        model_config = ModelConfig.from_dict(model_config_dict)
        # Keep the normalized proposal width visible to legacy model-side code
        # that still consumes model_config.next_n.
        model_config.next_n = speculative_config.num_speculative_tokens

        infer_config = cls(
            model_config=model_config,
            speculative_config=speculative_config,
            data_config=DataConfig.from_dict(yaml_dict.get("data_config", {})),
            parallel_config=ParallelConfig.from_dict(
                yaml_dict.get("parallel_config", {}),
                global_rank=global_rank,
                local_rank=local_rank,
                local_world_size=local_world_size
            ),
            scheduler_config=SchedulerConfig.from_dict(yaml_dict.get("scheduler_config", {})),
            disagg_config=disagg_config or DisaggConfig(),
            eval_config=EvalConfig.from_dict(yaml_dict.get("eval_config")),
        )
        infer_config._validate_attn_projection_config()

        windows = infer_config.model_config.profiler_config
        scheduler = infer_config.scheduler_config
        cp_split = infer_config.parallel_config.cp_size > 1 and scheduler.cp_mini_batch > 0
        default_window = {"skip_first": 0, "active": 1}
        if windows["prefill"] != default_window and (scheduler.max_prefill_tokens <= 0 and not cp_split):
            raise ValueError("model_config.profiler_config.prefill window cannot be produced by the scheduler")
        if scheduler.max_new_tokens <= windows["decode"]["skip_first"]:
            logging.warning(
                "model_config.profiler_config.decode produces no profile data: "
                "max_new_tokens=%s <= skip_first=%s", scheduler.max_new_tokens, windows["decode"]["skip_first"]
            )
        decode_window_steps = windows["decode"]["skip_first"] + windows["decode"]["active"]
        if decode_window_steps >= scheduler.max_new_tokens:
            raise ValueError(
                f"window_steps={decode_window_steps}, max_new_tokens={scheduler.max_new_tokens}; "
                f"requires max_new_tokens > window_steps; increase max_new_tokens or reduce skip_first/active"
            )
        if windows["mm_encode"] != default_window and scheduler.max_mm_encode_tokens <= 0:
            raise ValueError(
                "model_config.profiler_config.mm_encode requires max_mm_encode_tokens for nondefault windows"
            )

        apply_model_parallel_config(infer_config)
        attn_dp_size = infer_config.parallel_config.attn_dp_size
        infer_config.scheduler_config.batch_size_per_dp_rank = \
            infer_config.scheduler_config.batch_size // attn_dp_size
        owner_group_size = infer_config.parallel_config.offline_prefill_dp_group_size
        if (
            owner_group_size > 1
            and infer_config.scheduler_config.batch_size_per_dp_rank % owner_group_size != 0
        ):
            raise ValueError(
                "batch_size_per_dp_rank must be divisible by offline_prefill_dp_group_size: "
                f"batch_size_per_dp_rank={infer_config.scheduler_config.batch_size_per_dp_rank}, "
                f"offline_prefill_dp_group_size={owner_group_size}"
            )

        if infer_config.scheduler_config.max_prefill_tokens == 0:
            prefill_batch_size = infer_config.scheduler_config.batch_size_per_dp_rank
            if infer_config.parallel_config.cp_size > 1:
                prefill_batch_size = (
                    infer_config.scheduler_config.batch_size
                    // infer_config.parallel_config.cp_prefill_dp_size
                )
                if infer_config.scheduler_config.cp_mini_batch > 0:
                    prefill_batch_size = min(
                        prefill_batch_size,
                        infer_config.scheduler_config.cp_mini_batch,
                    )
            infer_config.scheduler_config.max_prefill_tokens = \
                infer_config.data_config.input_truncated_len * prefill_batch_size

        return infer_config

    # Mega MLA compressed-KV decode strategy options (indexed / predecode / auto) and page constraints.
    MEGA_MLA_CMP_DECODE_STRATEGIES = ("auto", "predecode", "indexed")
    DEFAULT_MEGA_MLA_CMP_DECODE_STRATEGY = "indexed"
    MEGA_MLA_BLOCK_SIZE = 128

    def _validate_attn_projection_config(self):
        """Validate attn_prologue, attn_epilogue, and attn_mode YAML options before model loading."""
        model_config = self.model_config
        custom_params = model_config.custom_params
        kernels = custom_params.get("kernel_config", {})
        attn_mode = kernels.get("attn_mode")
        backends = {name: kernels.get(name, "native") for name in ("attn_prologue", "attn_epilogue")}
        for name, backend in backends.items():
            if backend not in ("native", "ascendc"):
                raise ValueError(f"kernel_config.{name} must be native or ascendc, got {backend!r}")
        if bool(custom_params.get("low_latency_tp", False)):
            if (model_config.platform_version != PlatformVersion.ASCEND_950
                    or model_config.exe_mode not in ("eager", "npugraph_ex")):
                raise ValueError(
                    "low_latency_tp fusion kernels require Ascend 950 in eager or npugraph_ex mode")
        if attn_mode is None and "ascendc" not in backends.values():
            return
        is_supported_platform = model_config.platform_version == PlatformVersion.ASCEND_950
        is_supported_exe_mode = model_config.exe_mode in ("eager", "npugraph_ex")
        if not is_supported_platform or not is_supported_exe_mode:
            raise ValueError("Fused attention kernels require Ascend 950 in eager or npugraph_ex mode")
        if attn_mode != "mega_mla":
            return
        if self.scheduler_config.block_size != self.MEGA_MLA_BLOCK_SIZE or self.parallel_config.cp_size != 1:
            raise ValueError(f"Paged Mega attention requires block_size={self.MEGA_MLA_BLOCK_SIZE} and cp_size=1")
        cmp_decode_strategy = custom_params.get(
            "mega_cmp_decode_strategy", self.DEFAULT_MEGA_MLA_CMP_DECODE_STRATEGY
        )
        if cmp_decode_strategy not in self.MEGA_MLA_CMP_DECODE_STRATEGIES:
            raise ValueError(
                f"mega_cmp_decode_strategy must be one of {self.MEGA_MLA_CMP_DECODE_STRATEGIES}, "
                f"got {cmp_decode_strategy!r}"
            )

    def validate(self, hf_config=None):
        """Validate all configuration sections."""
        self.parallel_config.validate_model_config(hf_config)
