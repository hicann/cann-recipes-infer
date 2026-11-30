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

import torch
from torch import nn
import torch.nn.functional as F
import torch_npu

from executor.core.config.comm_manager import CommManager
from executor.core.config.inference_config import InferenceConfig
from executor.utils.stream_utils import wait_event
from module.fuse_moe_gmm import FusedMoEGMM
from module.linear import MergedColumnParallelLinear, RowParallelLinear, UnquantizedLinearMethod
from module.quantization.utils.quant_utils import _ensure_custom_swiglu_registered


class FusedSharedExpert(nn.Module):
    """
    Shared expert FFN selecting its activation path from mm_quant_mode.
    """
    def __init__(self, config, infer_config: InferenceConfig, comm_manager: CommManager,
                 is_moe_layer=False, prefix=""):
        """
        Initialize shared expert projections and activation dispatch.

        Args:
            config (object): Model dimensions and quantization configuration.
            infer_config (InferenceConfig): Parallel, execution, and kernel settings.
            comm_manager (CommManager): Communication manager used to query the TP rank.
            is_moe_layer (bool): Layer marker retained for caller compatibility.
            prefix (str): Shared expert weight prefix.
        """
        super().__init__()

        self.config = config
        self.infer_config = infer_config
        self.model_name = infer_config.model_config.model_name.lower().replace("-", "_").replace(".", "_")
        self.comm_manager = comm_manager

        self.is_moe_layer = is_moe_layer
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.moe_intermediate_size * config.n_shared_experts
        self.mm_quant_mode = (
            config.quant_config.mm_quant_mode if config.quant_config is not None else "w16a16"
        )

        self.tp_size = infer_config.parallel_config.moe_tp_size
        self.tp_rank = self.comm_manager.get_rank("moe_tp_group") if self.tp_size > 1 else 0
        self.event_exe_mode = infer_config.model_config.exe_mode
        self.swiglu_limit = config.swiglu_limit if hasattr(config, "swiglu_limit") else None

        kernel_config = infer_config.model_config.custom_params.get("kernel_config", {})
        self.enable_custom_swiglu = kernel_config.get("swiglu", "cann_ops_nn") == "custom"
        self.group_quant_is_mx = "mx" in self.mm_quant_mode

        self._init_projections(config.quant_config, prefix)

        # Ignored projections and static FP8 own their input quantization.
        self._use_linear_activation_quant = (
            isinstance(self.gate_up_proj.quant_method, UnquantizedLinearMethod)
            or isinstance(self.down_proj.quant_method, UnquantizedLinearMethod)
            or getattr(self.down_proj.quant_method, "is_per_tensor", False)
        )
        self._use_int8_activation_quant = (
            self.mm_quant_mode == "w8a8int8" and not self._use_linear_activation_quant
        )
        forward_methods = {
            "w8a8int8": (self.forward_w8a8int8, self._swiglu_w8a8int8),
            "w8a8float8": (self.forward_a8float8, self._swiglu_a8float8),
            "w8a8mxfloat8": (self.forward_a8float8, self._swiglu_a8float8),
            "w8a8hifloat8": (self.forward_a8float8, self._swiglu_a8float8),
        }
        normal_methods = (self.forward_normal, self._swiglu_normal)
        self._forward_impl, self._activation_impl = forward_methods.get(self.mm_quant_mode, normal_methods)
        if self.mm_quant_mode == "w8a8int8" and not self._use_int8_activation_quant:
            self._forward_impl, self._activation_impl = normal_methods

    def _init_projections(self, quant_config, prefix):
        """
        Create gate/up and down projections for the local TP partition.
        """
        align = FusedMoEGMM.TP_INTERMEDIATE_ALIGN
        self.enable_nonuniform_tp_split = (
            self.tp_size > 1
            and "mxfloat" in self.mm_quant_mode
            and self.intermediate_size % align == 0
            and (self.intermediate_size // self.tp_size) % align != 0
        )
        shard_kwargs = {}
        if self.enable_nonuniform_tp_split:
            split_sizes = FusedMoEGMM.split_intermediate_aligned(self.intermediate_size, self.tp_size, align)
            if min(split_sizes) <= 0:
                raise ValueError("FusedSharedExpert nonuniform TP would create an empty shard")
            self.intermediate_size_per_partition = split_sizes[self.tp_rank]
            self.intermediate_offset = sum(split_sizes[:self.tp_rank])
            linear_tp_size, linear_tp_rank = 1, 0
            linear_intermediate_size = self.intermediate_size_per_partition
            shard_kwargs = {
                "shard_full_size": self.intermediate_size,
                "shard_offset": self.intermediate_offset,
            }
        else:
            if self.intermediate_size % self.tp_size != 0:
                raise ValueError("FusedSharedExpert intermediate_size must be divisible by tp_size")
            self.intermediate_size_per_partition = self.intermediate_size // self.tp_size
            self.intermediate_offset = self.intermediate_size_per_partition * self.tp_rank
            linear_tp_size, linear_tp_rank = self.tp_size, self.tp_rank
            linear_intermediate_size = self.intermediate_size
        self.gate_up_proj = MergedColumnParallelLinear(
            input_size=self.hidden_size,
            output_sizes=[linear_intermediate_size] * 2,
            bias=False,
            tp_size=linear_tp_size,
            tp_rank=linear_tp_rank,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
            **shard_kwargs,
        )
        self.down_proj = RowParallelLinear(
            linear_intermediate_size,
            self.hidden_size,
            bias=False,
            tp_size=linear_tp_size,
            tp_rank=linear_tp_rank,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
            **shard_kwargs,
        )

    def _swiglu_a8float8(self, merged_x, activation_scale=None):
        """
        Apply clipped SwiGLU with group quantization or floating-point fallback.
        """
        if self.mm_quant_mode == "w8a8hifloat8" or self._use_linear_activation_quant:
            # HiFloat8 Linear casts BF16 itself; an E4M3 payload/MX scale is incompatible.
            return self._swiglu_with_limit(merged_x), None
        quant_kwargs = {
            "dst_type": torch.float8_e4m3fn,
            "round_scale": self.group_quant_is_mx,
            "quant_mode": 1 if self.group_quant_is_mx else 0,
        }
        width = merged_x.shape[-1]
        d_limit = 64 if self.group_quant_is_mx else 256
        if self.enable_custom_swiglu and width % d_limit == 0:
            _ensure_custom_swiglu_registered()
            intermediate, scale, _ = torch.ops.custom.npu_swiglu_group_quant(
                merged_x, clamp_limit=self.swiglu_limit, **quant_kwargs,
            )
            return intermediate, scale
        # The mainline kernel requires a 256-aligned input tail, including MXFP8.
        if width % 256 == 0:
            import cann_ops_nn

            limit_kwargs = {} if self.swiglu_limit is None else {"clamp_limit": self.swiglu_limit}
            intermediate, scale, _ = torch.ops.cann_ops_nn.swiglu_group_quant(
                merged_x, **quant_kwargs, **limit_kwargs,
            )
            return intermediate, scale
        return self._swiglu_with_limit(merged_x), None

    def _swiglu_normal(self, merged_x, activation_scale=None):
        return torch_npu.npu_swiglu(merged_x), None

    def _swiglu_w8a8int8(self, merged_x, activation_scale):
        limit_kwargs = {}
        if self.swiglu_limit is not None:
            limit_kwargs = {
                "swiglu_mode": 2, "clamp_limit": self.swiglu_limit, "glu_alpha": 1, "glu_bias": 0,
            }
        return torch_npu.npu_dequant_swiglu_quant(
            merged_x, weight_scale=self.gate_up_proj.weight_scale,
            quant_scale=self.down_proj.smooth_scales,
            quant_mode=1, activate_left=True, activation_scale=activation_scale,
            **limit_kwargs,
        )

    def _wait_before_down(self, enable_decode_stream, shared_expert_event):
        """
        Wait for the shared expert dependency before the down projection.
        """
        wait_event(
            enable_decode_stream and shared_expert_event is not None,
            shared_expert_event, 0, exe_mode=self.event_exe_mode,
        )

    def _swiglu_with_limit(self, merged_x):
        gate, up = merged_x.chunk(2, dim=-1)
        if self.swiglu_limit is not None:
            gate = gate.clamp(max=self.swiglu_limit)
            up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        return F.silu(gate) * up

    def forward(self, x, enable_decode_stream=False, shared_expert_event=None):
        """
        Run the configured shared expert activation path.
        """
        return self._forward_impl(x, enable_decode_stream, shared_expert_event)

    def forward_normal(self, x, enable_decode_stream=False, shared_expert_event=None):
        """
        Run the shared FFN with SwiGLU and optional clipping.
        """
        merged_x = self.gate_up_proj(x)
        intermediate, _ = self._swiglu_normal(merged_x)
        self._wait_before_down(enable_decode_stream, shared_expert_event)
        return self.forward_down(intermediate)

    def forward_w8a8int8(self, x, enable_decode_stream=False, shared_expert_event=None):
        """
        Run the shared FFN with fused INT8 activation quantization.
        """
        merged_x, scale = self.gate_up_proj(x, out_dtype=torch.int32)
        intermediate, scale = self._swiglu_w8a8int8(merged_x, scale)
        self._wait_before_down(enable_decode_stream, shared_expert_event)
        return self.forward_down(intermediate, scale)

    def forward_a8float8(self, x, enable_decode_stream=False, shared_expert_event=None):
        """
        Run FP8/MXFP8 group quantization or HiFloat8 Linear input conversion.
        """
        intermediate, scale = self._swiglu_a8float8(self.gate_up_proj(x))
        self._wait_before_down(enable_decode_stream, shared_expert_event)
        return self.forward_down(intermediate, scale)

    def forward_gate_up(self, x):
        """Return gate/up output and optional INT8 input scale for staged execution."""
        if self._use_int8_activation_quant:
            return self.gate_up_proj(x, out_dtype=torch.int32)
        return self.gate_up_proj(x), None

    def forward_activation(self, merged_x, activation_scale=None):
        """Apply the same activation and quantization used by the complete forward."""
        return self._activation_impl(merged_x, activation_scale)

    def forward_down(self, intermediate, scale=None):
        """Run down with a scale only when activation quantization produced one."""
        if scale is None:
            return self.down_proj(intermediate)
        return self.down_proj(intermediate, scale)
