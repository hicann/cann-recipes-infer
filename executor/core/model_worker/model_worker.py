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

"""Model Worker for managing model loading and inference operations.

This module provides the ModelWorker class that handles low-level model operations
for a single model (either main model or MTP model), including:
- Model loading
- Weight processing and KV cache initialization
- Model inference execution
- Model compilation for graph mode
"""

import logging
import time
from dataclasses import dataclass
from functools import wraps
from typing import Dict, Optional, Tuple

import torch
import torch_npu  # noqa: F401  # Registers torch.npu device APIs.
import torch.distributed as dist
from transformers import GenerationConfig

from executor.core.config import InferenceConfig, CommManager
from executor.core.tokenizer_registry import get_tokenizer
from executor.core.kv_cache.cache_info import OffloadWorkspaceMemoryInfo
from executor.utils.forward_metadata import get_forward_metadata
from executor.utils.verification_graph import DecodeGraphInputs
from executor.model_loader.default_loader import DefaultModelLoader
from executor.model_loader.dummy_loader import DummyModelLoader
from module.quantization import (QUANTIZATION_METHODS, get_quant_config)

logger = logging.getLogger(__name__)


@dataclass
class AsyncModelCall:
    """A model call submitted without waiting for device completion."""

    output: object
    completion_event: object
    submitted_at: float
    start_event: object = None
    waited: bool = False
    elapsed: float = 0.0
    submit_seconds: float = 0.0
    device_seconds: Optional[float] = None

    def wait(self, assume_complete: bool = False):
        if not self.waited:
            if not assume_complete:
                synchronize = getattr(self.completion_event, "synchronize", None)
                if callable(synchronize):
                    synchronize()
                else:
                    # Fallback for backends without a per-call completion event.
                    torch.npu.synchronize()
            self.device_seconds = _elapsed_seconds(self.start_event, self.completion_event)
            self.elapsed = (self.device_seconds if self.device_seconds is not None
                            else time.perf_counter() - self.submitted_at)
            self.waited = True
        return self.output, self.elapsed

    def synchronize(self):
        self.wait()


def _elapsed_seconds(start, end):
    """Read a completed NPU event pair. Missing timing support is not zero latency."""
    if start is None or end is None or not hasattr(start, "elapsed_time"):
        return None
    try:
        return float(start.elapsed_time(end)) / 1000.0
    except (RuntimeError, TypeError, NotImplementedError):
        return None


def _record_timing_event(event=None):
    if event is not None:
        event.record()
        return event
    event_cls = getattr(torch.npu, "Event", None)
    if event_cls is None:
        return None
    try:
        event = event_cls(enable_timing=True)
    except TypeError:
        event = event_cls()
    event.record()
    return event


def main_decode(self, **kwargs):
    return self.forward(**kwargs)


def mtp_decode(self, **kwargs):
    return self.forward(**kwargs)


def _measure_model_execution(before_execute):
    """Measure completed device execution outside the compiled model graph."""
    def decorate(execute):
        @wraps(execute)
        def wrapped(self, *args, **kwargs):
            before_execute(self)
            torch.npu.synchronize()
            # Synchronous calls can reuse their pair after the existing fence.
            # Each in-flight ZOS call instead owns its events until host commit.
            start_time = time.perf_counter()
            with torch.no_grad():
                start, end = self._event_pair
                start = _record_timing_event(start)
                output = execute(self, *args, **kwargs)
                end = _record_timing_event(end)
                self._event_pair = (start, end)
            torch.npu.synchronize()
            elapsed = time.perf_counter() - start_time
            if self.device_times is not None:
                self.device_times.append(_elapsed_seconds(start, end))
            return output, elapsed
        return wrapped
    return decorate


class ModelWorker:
    """Worker class for managing a single model's loading and inference operations.

    This class encapsulates all low-level model operations that directly
    interact with the model, providing a clean separation between the
    execution engine orchestration and the actual model work.

    Each ModelWorker instance is responsible for one model.

    Member Variables:
        Config:
            infer_config: Inference configuration containing all runtime settings.
            hf_config: HuggingFace model configuration loaded from pretrained.
            model_name: Name of the model.
            model_path: Path to the model weights.
            exe_mode: Execution mode (eager, npugraph_ex, etc.).
            dtype: Data type for tensors (default: bfloat16).

        Model Components:
            device: NPU device for computation.
            model: Loaded inference model instance.
            model_compiled: Compiled model for graph mode (if enabled).
            comm_manager: Communication manager for distributed operations.
            quantization: Quantization method name (if applicable).

        Parallel Settings:
            global_rank: Global rank for distributed training.
            attn_tp_size: Attention tensor parallelism size.
            attn_dp_size: Attention data parallelism size.
            moe_ep_size: Mixture of Experts expert parallelism size.
            moe_tp_size: Mixture of Experts tensor parallelism size.

        MoE Load Balance:
            force_eplb: Flag for force expert per-token load balance.
            prefill_topk_list: Cached expert indices for prefill phase.
            decode_topk_list: Cached expert indices for decode phase.

        Runtime Flags:
            use_pretrained_model: Whether to load pretrained weights.
            enable_cache_compile: Whether to enable compiled graph cache.
    """

    def __init__(
        self,
        infer_config: InferenceConfig,
        device,
        is_mtp: bool = False,
        *,
        is_draft_model: bool | None = None,
        model_path: str | None = None,
    ):
        """Initialize a model execution worker.

        ``is_draft_model`` selects the draft compile interface without assuming
        a particular speculative method. ``model_path`` allows that worker to
        load an independent checkpoint. Main models and integrated draft
        checkpoints omit the path and continue to use
        ``model_config.model_path``.
        """
        # Config
        self.is_draft_model = is_mtp if is_draft_model is None else is_draft_model
        self.infer_config = infer_config
        self.model_name = self.infer_config.model_config.model_name
        self.model_path = model_path or self.infer_config.model_config.model_path
        self.exe_mode = self.infer_config.model_config.exe_mode
        self.enable_static_kernel = self.infer_config.model_config.enable_static_kernel
        self.use_pretrained_model = self.infer_config.model_config.with_ckpt
        self.enable_cache_compile = self.infer_config.model_config.enable_cache_compile

        # Model Components
        self.device = device
        self.model = None
        self.model_compiled: Optional[torch.nn.Module] = None
        self._zos_graph_inputs = DecodeGraphInputs()
        self._event_pair = (None, None)
        self.device_times = None
        self.kv_cache: Optional[torch.Tensor] = None
        self.hf_config = None
        self.comm_manager = None
        self.dtype = torch.bfloat16
        self.quant_cache_dtype = None
        self.quantization = None
        self.hf_generation_config = None

        # MoE Load Balance
        self.force_eplb = self.infer_config.model_config.force_eplb
        if self.force_eplb:
            self.prefill_topk_list = None
            self.decode_topk_list = None

        # Parallel Settings
        self.global_rank = self.infer_config.parallel_config.global_rank
        self.attn_tp_size = self.infer_config.parallel_config.attn_tp_size
        self.attn_dp_size = self.infer_config.parallel_config.attn_dp_size
        self.cp_size = self.infer_config.parallel_config.cp_size
        self.moe_ep_size = self.infer_config.parallel_config.moe_ep_size
        self.moe_tp_size = self.infer_config.parallel_config.moe_tp_size

    def init(
        self,
        model_cls,
        config_cls,
        comm_manager: Optional[CommManager] = None,
    ) -> None:
        """Bring the worker to ready: load HF config, build (or reuse) the
        comm_manager, instantiate model layers, and load weights.

        When ``comm_manager`` is None this worker creates one — that's the primary worker.
        Secondary workers (e.g. the MTP draft model worker) pass the main worker's
        comm_manager to share the single process-wide instance.
        """
        # Phase 1: HF config (cpu-only) + custom_params override + quant metadata + validation
        # Load HuggingFace config
        self.hf_config = config_cls.from_pretrained(
            self.model_path,
            low_cpu_mem_usage=True,
            ignore_mismatched_sizes=True,
            runner_settings=self.infer_config
        )
        self.hf_generation_config = self._load_generation_config()
        self.hf_config.tokenizer = get_tokenizer(
            self.model_name,
            self.model_path,
            padding_side="right",
            truncation_side="right",
            trust_remote_code=True,
        )

        # Allow custom_params to override hf_config fields (e.g. num_hidden_layers for reduced-layer testing)
        custom_params = self.infer_config.model_config.custom_params
        if "num_hidden_layers" in custom_params:
            self.hf_config.num_hidden_layers = int(custom_params["num_hidden_layers"])

        # Handle quantization configuration
        self._verify_quantization()
        if self.quantization is not None:
            self.hf_config.quant_config = get_quant_config(self.hf_config, self.quantization, self.model_path)
            # Set dtype to int8 if KV cache quant mode is explicitly set to "int8"
            if self.hf_config.quant_config.kv_cache_quant_mode is not None and \
                self.hf_config.quant_config.kv_cache_quant_mode == "int8":
                self.quant_cache_dtype = torch.int8

        # Validate configuration
        self.infer_config.validate(self.hf_config)

        # Let model-specific code adjust HF config before model initialization.
        if hasattr(model_cls, "update_model_cfg"):
            model_cls.update_model_cfg(self.hf_config, self.infer_config)

        # Run model-specific validation before constructing model layers or loading weights.
        if hasattr(model_cls, "check_model_config_before_loading"):
            model_cls.check_model_config_before_loading(self.hf_config, self.infer_config)

        # Phase 2: comm_manager. Secondary workers (MTP) pass the main worker's
        # comm_manager so we don't recreate process-wide state.
        if comm_manager is None:
            comm_manager = self._build_comm_manager()
        self.comm_manager = comm_manager

        # Phase 3: build model layers and load weights
        self._load_weights(model_cls)

    def _load_generation_config(self) -> Optional[GenerationConfig]:
        try:
            return GenerationConfig.from_pretrained(
                self.model_path,
                trust_remote_code=True,
            )
        except OSError:
            logger.debug("generation_config.json not found, skip generation config loading.")
            return None
        except Exception as e:
            logger.warning(
                f"Failed to load generation_config.json from {self.model_path}: {e}. "
                "Using default EOS configuration. If the model requires multiple EOS tokens "
                "(e.g., GLM), ensure generation_config.json is valid."
            )
            return None

    def _build_comm_manager(self) -> CommManager:
        """Construct and initialize the process-wide CommManager."""
        cfg = self.infer_config.parallel_config
        platform_version = self.infer_config.model_config.platform_version
        comm_manager = CommManager(
            cfg,
            platform_version=platform_version,
        )
        return comm_manager

    def _load_weights(self, model_cls) -> None:
        """Build model layers (using comm_manager) and load weights into them."""
        # Select appropriate loader based on configuration
        if self.use_pretrained_model:
            logger.info("Try to load pretrained model in path: %s", self.model_path)
            loader = DefaultModelLoader()
        else:
            loader = DummyModelLoader()

        # Load model
        self.model = loader.load_model(
            config=self.hf_config,
            model_cls=model_cls,
            runner_settings=self.infer_config,
            model_path=self.model_path,
            comm_manager=self.comm_manager,
        )
        # Check model settings
        if hasattr(self.model, "check_model_settings"):
            self.model.check_model_settings()

        if hasattr(self.model, "offload_weights"):
            self.model.offload_weights()

        self.model.to(self.device)

        # Process weights after loading (transpose for NPU)
        self._process_weights_after_loading()

    def _process_weights_after_loading(self):
        """Process weights after loading (transpose for NPU format)."""
        if hasattr(self.model, "process_weights_after_loading"):
            self.model.process_weights_after_loading()
            self.model.to(self.device)

    def _ensure_compile_interface(self):
        """Provide a framework-side forward wrapper for graph compilation."""
        if self.exe_mode not in ["ge_graph", "npugraph_ex"]:
            return

        if self.is_draft_model:
            compile_func_name = "mtp_decode"
        else:
            compile_func_name = "main_decode"

        if hasattr(self.model, compile_func_name):
            return

        model_cls = self.model.__class__
        compile_func = {
            "main_decode": main_decode,
            "mtp_decode": mtp_decode,
        }[compile_func_name]
        setattr(model_cls, compile_func_name, compile_func)
        logger.info("Add framework-side compile interface: %s.%s", model_cls.__name__, compile_func_name)

    def get_cache_info(self):
        """Get the model's overall cache information."""
        if hasattr(self.model, "get_cache_info"):
            return self.model.get_cache_info()
        else:
            return None

    def get_offload_workspace_memory_info(self) -> Optional[OffloadWorkspaceMemoryInfo]:
        """Get model-owned offload workspace memory that must be reserved in HBM."""
        if hasattr(self.model, "get_offload_workspace_memory_info"):
            return self.model.get_offload_workspace_memory_info()
        return None

    def init_offload_workspace(self):
        """Initialize model-owned offload workspace after framework KV cache allocation."""
        if hasattr(self.model, "init_offload_workspace"):
            self.model.init_offload_workspace(self.device)

    def init_kvcache(self):
        """Initialize pre-allocated KV cache tensors."""
        batch_size = self.infer_config.scheduler_config.batch_size_per_dp_rank
        cache_seq_len = self.infer_config.data_config.input_truncated_len + \
            self.infer_config.scheduler_config.max_new_tokens

        # Bind kv_cache to model modules
        if hasattr(self.model, "init_cache"):
            self.model.init_cache(self.device)
        else:
            for module in self.model.modules():
                # Standard KV cache
                if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                    module.k_cache = torch.empty((batch_size, cache_seq_len, *module.cache_unit), dtype=self.dtype,
                                                device=self.device)
                    module.v_cache = torch.empty((batch_size, cache_seq_len, *module.cache_unit), dtype=self.dtype,
                                                device=self.device)

    # Copied from vllm.config._parse_quant_hf_config
    def _parse_quant_hf_config(self):
        """Parse quantization configuration from HuggingFace config."""
        quant_cfg = getattr(self.hf_config, "quantization_config", None)
        if quant_cfg is None:
            # compressed-tensors uses a "compression_config" key
            quant_cfg = getattr(self.hf_config, "compression_config", None)
        return quant_cfg

    # Adapted from vllm.config._verify_quantization
    def _verify_quantization(self) -> None:
        """Verify quantization configuration is supported."""
        supported_quantization = QUANTIZATION_METHODS

        # Parse quantization method from the HF model config, if available.
        quant_cfg = self._parse_quant_hf_config()

        if quant_cfg is not None and quant_cfg:
            quant_method = quant_cfg.get("quant_method", "").lower()
            quant_method = quant_method.replace("compressed_tensors", "compressed-tensors")
            self.quantization = quant_method

        # Verify quantization is supported
        if self.quantization is not None:
            if self.quantization not in supported_quantization:
                raise ValueError(
                    f"Unknown quantization method: {self.quantization}. Must "
                    f"be one of {supported_quantization}.")

    def _barrier_before_timing(self) -> None:
        if not getattr(self.model, "requires_global_timing_barrier", True):
            return
        if self.infer_config.parallel_config.world_size <= 1:
            return
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("dist.barrier requires an initialized default process group.")
        dist.barrier()

    @_measure_model_execution(_barrier_before_timing)
    def encode_multimodal(self, mm_inputs):
        """Execute the model's multimodal encoder as an independent stage."""
        if not any(item is not None for item in mm_inputs):
            return [None] * len(mm_inputs)
        encode_multimodal = getattr(self.model, "encode_multimodal", None)
        if not callable(encode_multimodal):
            raise TypeError(f"{self.model.__class__.__name__} does not implement encode_multimodal")
        return encode_multimodal(mm_inputs)

    @property
    def is_mtp(self) -> bool:
        """Compatibility alias for the former draft-worker flag."""
        return self.is_draft_model

    @is_mtp.setter
    def is_mtp(self, value: bool) -> None:
        self.is_draft_model = value

    @_measure_model_execution(_barrier_before_timing)
    def execute_model_call(self, model_call, *args, **kwargs):
        """Execute a callable and return its output and device-complete duration."""
        return model_call(*args, **kwargs)

    def prepare_model_inputs(self, model_inputs: Dict, is_prefill: bool, is_mtp: bool = False) -> Dict:
        """Prepare model-specific inputs before entering a compiled forward."""
        # Generate expert indices for force EPLB if enabled
        if self.force_eplb:
            input_ids = model_inputs["input_ids"]
            total_tokens = input_ids.numel() if input_ids.dim() == 1 else input_ids.shape[0] * input_ids.shape[1]
            if is_prefill:
                cp_metadata = getattr(model_inputs.get("forward_metadata"), "cp_metadata", None)
                if cp_metadata is not None and cp_metadata.enabled:
                    total_tokens = cp_metadata.local_token_num
            if is_prefill:
                self.prefill_topk_list = self.gen_force_eplb_topk_idx(is_prefill, total_tokens)
            elif self.decode_topk_list is None:
                # Only generate once for decode phase
                self.decode_topk_list = self.gen_force_eplb_topk_idx(is_prefill, total_tokens)
            model_inputs.update({"cur_topk_list": self.prefill_topk_list if is_prefill else self.decode_topk_list})

        if hasattr(self.model, "preprocess_model_inputs"):
            model_inputs = self.model.preprocess_model_inputs(
                model_inputs,
                is_prefill=is_prefill,
                is_mtp=is_mtp,
            )
            forward_metadata = model_inputs["forward_metadata"]
            # MTP may use a separate ForwardMetaData because its kv_len has
            # different semantics. Synchronize only per-forward communication
            # metadata for consumers that read the global object.
            get_forward_metadata().parallel_comm_metadata = (
                forward_metadata.parallel_comm_metadata
            )
        return model_inputs

    def execute_model_call_async(self, model_call, *args, **kwargs) -> AsyncModelCall:
        """Record completion after the full callable without blocking the host."""
        submitted_at = time.perf_counter()
        with torch.no_grad():
            start = _record_timing_event()
            output = model_call(*args, **kwargs)
            end = _record_timing_event()
        return AsyncModelCall(output, end, submitted_at, start_event=start,
                              submit_seconds=time.perf_counter() - submitted_at)

    def preprocess_zos_graph_inputs(self, model_inputs: Dict, *, is_mtp: bool = False) -> Dict:
        """Consume host-side request history before staging decode inputs."""
        prepared = self.prepare_model_inputs(model_inputs, is_prefill=False, is_mtp=is_mtp)
        prepared.pop("batch", None)
        metadata = prepared["forward_metadata"]
        metadata.zos_active = False
        metadata.decode_history = None
        return prepared

    def stage_zos_graph_inputs(self, model_inputs: Dict, *, warmup: bool = False) -> Dict:
        """Refresh captured buffers only after the previous call released them."""
        return self._zos_graph_inputs.stage(model_inputs, warmup=warmup)

    def inference(
        self,
        model_inputs: Dict,
        is_prefill: bool,
        is_mtp: bool = False,
        *,
        async_call: bool = False,
        zos_warmup: bool = False,
        preprocessed: bool = False,
    ) -> Tuple[torch.Tensor, float] | AsyncModelCall:
        """Submit an inference call using the standard or staged decode inputs."""
        decode_graph = not is_prefill and self.exe_mode in ("ge_graph", "npugraph_ex")
        if not preprocessed:
            if decode_graph and (async_call or zos_warmup):
                model_inputs = self.preprocess_zos_graph_inputs(model_inputs, is_mtp=is_mtp)
                model_inputs = self.stage_zos_graph_inputs(model_inputs, warmup=zos_warmup)
            else:
                model_inputs = self.prepare_model_inputs(model_inputs, is_prefill, is_mtp)

        def model_call():
            if decode_graph:
                # Use compiled model for decode phase
                compiled_model = self.model_compiled
                forward_metadata = model_inputs.get("forward_metadata")
                is_warm_up = getattr(
                    forward_metadata,
                    "is_warm_up",
                    model_inputs.get("is_warm_up", False),
                )
                if self.exe_mode == "npugraph_ex" and self.enable_cache_compile and not is_warm_up:
                    with torch.compiler.set_stance(skip_guard_eval_unsafe=True):
                        return compiled_model(**model_inputs)
                return compiled_model(**model_inputs)
            # Use eager execution for prefill or non-graph mode
            return self.model(**model_inputs)

        if async_call:
            return self.execute_model_call_async(model_call)
        return self.execute_model_call(model_call)

    def compile_model(
        self,
        decode_q_len: Optional[int] = None,
        interface_name: Optional[str] = None,
        compiled_attr: Optional[str] = None,
        cache_namespace: Optional[str] = None,
    ):
        """Compile and bind one model decode interface for graph mode.

        ``interface_name`` lets model-specific workers reuse the framework's
        compile path without importing graph utilities themselves. When
        ``compiled_attr`` is provided, the compiled callable is bound to that
        model attribute instead of the worker's standard decode slot.
        """
        from executor.utils.graph_utils import compile_model_forward

        logger.info("The final model structure is: \n %s", self.model)
        if self.exe_mode in ["ge_graph", "npugraph_ex"]:
            if interface_name is None:
                self._ensure_compile_interface()
            logger.info("Try to compile model")
            # For cache compile, the main model and draft model must use
            # different compile interfaces; otherwise they may trigger unnecessary recompilation.
            compile_func_name = interface_name or (
                "mtp_decode" if self.is_draft_model else "main_decode"
            )

            # In graph mode, forward should be wrapped by a compiled method to avoid
            # the effect of @torch.inference_mode.
            model_forward = getattr(self.model, compile_func_name, None)
            if not callable(model_forward):
                raise RuntimeError(
                    f"{self.model.__class__.__name__} must implement {compile_func_name}() "
                    "for graph mode."
                )
            logger.info("Compile model interface: %s.%s", self.model.__class__.__name__, compile_func_name)

            if cache_namespace is None and decode_q_len is not None:
                cache_namespace = f"decode_q_len_{decode_q_len}"
            model_namespace = getattr(self.model, "graph_cache_namespace", None)
            if model_namespace:
                cache_namespace = (f"{model_namespace}/{cache_namespace}" if cache_namespace else model_namespace)
            compiled_model = compile_model_forward(
                model_forward,
                self.infer_config,
                cache_namespace=cache_namespace,
            )
            if compiled_attr is not None:
                setattr(self.model, compiled_attr, compiled_model)
            else:
                self.model_compiled = compiled_model
        elif compiled_attr is None:
            self.model_compiled = None

    def gen_force_eplb_topk_idx(
        self,
        is_prefill: bool,
        total_tokens: int,
    ) -> Optional[torch.Tensor]:
        """Generate expert indices for force EPLB (Expert Per-Token Load Balance).

        This function uses round-robin allocation to evenly distribute tokens
        across experts, ensuring perfect load balance. The allocation pattern
        depends on the phase (prefill/decode) and parallel configuration.
        """
        # Validate model has required MoE attributes
        if not hasattr(self.model, "num_experts"):
            raise AttributeError(
                f"Model {self.model.__class__.__name__} must configure 'num_experts' attribute for EPLB. "
                f"Please add 'self.num_experts = <value>' in the model's __init__ method."
            )

        if not hasattr(self.model, "num_experts_per_tok"):
            raise AttributeError(
                f"Model {self.model.__class__.__name__} must configure 'num_experts_per_tok' attribute for EPLB. "
                f"Please add 'self.num_experts_per_tok = <value>' in the model's __init__ method."
            )

        num_experts = self.model.num_experts
        num_experts_per_tok = self.model.num_experts_per_tok
        experts_per_rank = num_experts // self.moe_ep_size

        if is_prefill:
            # Prefill phase: allocate experts with rank-aware distribution
            tokens_per_rank_prefill = (total_tokens + self.attn_tp_size - 1) // self.attn_tp_size \
                if self.moe_ep_size != 1 else total_tokens * self.attn_dp_size
            step_prefill = tokens_per_rank_prefill * num_experts_per_tok
            cur_topk_list_prefill = [
                (i + self.global_rank) % num_experts for i in range(step_prefill)]
            cur_topk_list = torch.tensor(
                cur_topk_list_prefill, dtype=torch.int, device=self.device
            ).view(tokens_per_rank_prefill, num_experts_per_tok)
        else:
            # In the TP+DP path, the model slices input tokens by TP rank before MoE.
            # Force EPLB topk is generated before model forward, so use the token count
            # that each TP rank will actually feed into MoE.
            if self.attn_tp_size > 1 and self.attn_dp_size > 1:
                total_tokens = total_tokens // self.attn_tp_size
            # Decode phase: allocation depends on MoE tensor parallelism
            if self.moe_tp_size > 1:
                # MoE TP mode: contiguous expert ranges per EP rank
                expanded_tokens = total_tokens * num_experts_per_tok
                cur_topk_list_decode = []
                for offset in range(self.moe_ep_size):
                    expert_start = offset * experts_per_rank
                    expert_end = expert_start + expanded_tokens
                    cur_topk_list_decode = cur_topk_list_decode + [i for i in range(expert_start, expert_end)]
                cur_topk_list = torch.tensor(
                    cur_topk_list_decode, dtype=torch.int, device=self.device
                ).view(total_tokens, self.moe_ep_size * num_experts_per_tok)
            else:
                # Non-TP mode: round-robin allocation across EP ranks
                expanded_tokens = total_tokens * num_experts_per_tok
                step_gap = num_experts // self.moe_ep_size
                expanded_offset = expanded_tokens * self.global_rank + self.global_rank

                cur_topk_list_decode = []
                # Allocate experts using round-robin algorithm
                for idx in range(expanded_tokens):
                    col = (expanded_offset + idx) % self.moe_ep_size
                    row = (expanded_offset + idx) // self.moe_ep_size % step_gap
                    expert_idx = row + col * step_gap
                    cur_topk_list_decode.append(expert_idx)
                cur_topk_list = torch.tensor(
                    cur_topk_list_decode, dtype=torch.int, device=self.device
                ).view(total_tokens, num_experts_per_tok)
        return cur_topk_list
