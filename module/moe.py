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

from torch import nn
import torch
import torch.distributed as dist
import torch_npu

from executor.core.config.comm_manager import CommManager
from executor.core.config.inference_config import InferenceConfig, PlatformVersion
from executor.utils.stream_utils import (
    npu_stream_switch,
    record_event,
    wait_event,
    record_stream,
    create_event,
)
from executor.utils import npu_wait_tensor
from module.fuse_moe_gmm import FusedMoEGMM
from module.fuse_shared_expert import FusedSharedExpert
from module.linear import ReplicatedLinear
from module.quantization.mxfp4 import W4A8MxFp4MoEGMMMethod
from module.quantization.utils.quant_utils import reshape_mx_scale
from module.utils import split_moe_tensors


def one_hot(tensor, num_classes):
    index = torch.arange(0, num_classes, dtype=tensor.dtype, device=tensor.device)
    return (
        tensor.view([*tensor.shape, 1]) == index.view([1] * tensor.ndim + [num_classes])
    ).to(torch.float32)


class MoE(nn.Module):
    """
    Common mixture-of-experts layer for DeepSeek and GLM models.
    """

    def __init__(
        self,
        config,
        infer_config: InferenceConfig,
        comm_manager: CommManager,
        layer_idx=None,
        prefix="",
        enable_multi_streams=None,
        shared_expert_stream=None,
        n_routed_experts=None,
        num_experts_per_tok=None,
        mc2_group_name="moe_ep_group_mc2",
        **kwargs,
    ):
        """
        Initialize routed experts, shared experts, and gating.

        Args:
            config (object): Model structure, routing, and quantization configuration.
            infer_config (InferenceConfig): Parallel, platform, and execution settings.
            comm_manager (CommManager): Manager for TP/EP ranks and communication groups.
            layer_idx (int, optional): Current layer index used by layer-specific routing.
            prefix (str): Weight prefix for the gate and experts.
            enable_multi_streams (bool, optional): Multi-stream override; None reads custom_params.
                Enables staged shared expert execution during decode.
            shared_expert_stream (object, optional): Externally managed shared expert stream.
            n_routed_experts (int, optional): Routed expert count override; None reads config.
            num_experts_per_tok (int, optional): Top-k override; None reads config.
            mc2_group_name (str): Logical MC2 group registered with comm_manager.
                Defaults to "moe_ep_group_mc2"; the caller selects any model-specific group.
            **kwargs (dict): Gate options and an optional MegaMoE backend.
        """
        super().__init__()

        # Configuration inputs and layer identifiers.
        self.config = config
        self.infer_config = infer_config
        self.comm_manager = comm_manager
        self.layer_idx = layer_idx
        self.mc2_group_name = mc2_group_name

        model_config = infer_config.model_config
        parallel_config = infer_config.parallel_config
        custom_params = model_config.custom_params
        self.swiglu_limit = config.swiglu_limit if hasattr(config, "swiglu_limit") else None
        kernel_config = custom_params.get("kernel_config", {})
        self.enable_custom_swiglu = kernel_config.get("swiglu", "cann_ops_nn") == "custom"
        self.megamoe_backend = kwargs.get("megamoe_backend")
        self.enable_prefill_megamoe = kwargs.get("enable_prefill_megamoe", False)
        self.enable_decode_megamoe = kwargs.get("enable_decode_megamoe", False)

        # Expert dimensions, effective expert count for this layer, and routing top-k.
        self.hidden_dim = config.hidden_size
        self.intermediate_size = config.moe_intermediate_size
        self.n_routed_experts = (
            config.n_routed_experts if n_routed_experts is None else n_routed_experts
        )
        self.num_experts_per_tok = (
            config.num_experts_per_tok if num_experts_per_tok is None else num_experts_per_tok
        )
        # Preserve model attribute aliases used by routing and communication.
        self.num_experts = self.n_routed_experts
        self.top_k = self.num_experts_per_tok
        self.n_shared_experts = config.n_shared_experts

        # Tensor parallelism (TP) and expert parallelism (EP) for expert FFNs.
        self.moe_tp_size = parallel_config.moe_tp_size
        self.moe_ep_size = parallel_config.moe_ep_size
        self.low_latency_tp = bool(
            self.infer_config.model_config.custom_params.get("low_latency_tp", False)
        )
        self.intermediate_size_per_rank = self.intermediate_size // self.moe_tp_size
        self.experts_per_rank = self.n_routed_experts // self.moe_ep_size
        self.shared_expert_rank_num = 0

        # Quantization settings: GMM for routed experts and MM for linear layers.
        quant_config = config.quant_config
        self.gmm_quant_mode = (
            quant_config.gmm_quant_mode if quant_config is not None else "w16a16"
        )
        self.mm_quant_mode = (
            quant_config.mm_quant_mode if quant_config is not None else "w16a16"
        )
        # Identify integer A8 quantization paths, excluding floating-point modes.
        self.gmm_int_quant = "a8" in self.gmm_quant_mode and "float" not in self.gmm_quant_mode

        # Select routing quantization independently of expert quantization, preserving each model's supported modes.
        self.enable_sparse_grouplist = custom_params.get("enable_sparse_grouplist", False)

        # Execution mode and multi-stream settings.
        self.platform_version = model_config.platform_version
        self.exe_mode = model_config.exe_mode
        self.enable_multi_streams = (
            custom_params.get("enable_multi_streams", False)
            if enable_multi_streams is None else enable_multi_streams
        )
        self.shared_expert_stream = shared_expert_stream

        self.enable_gegraph = self.exe_mode == "ge_graph"
        self.enable_npugraph_ex = self.exe_mode == "npugraph_ex"
        self.enable_gegraph_and_multistream = self.enable_multi_streams and self.enable_gegraph
        self.enable_npugraphex_and_multistream = self.enable_multi_streams and self.enable_npugraph_ex
        self.npu_events = tuple(
            create_event(self.exe_mode, self.enable_multi_streams) for _ in range(2))
        self.shared_expert_internal_event = (create_event(self.exe_mode, self.enable_multi_streams),)
        self.shared_pipeline_events = (create_event(self.exe_mode, self.enable_multi_streams),)
        self.moe_gmm1_events = (create_event(self.exe_mode, self.enable_multi_streams),)

        # Routing override flag; model execution paths handle externally supplied expert indices.
        self.force_eplb = model_config.force_eplb

        tp_rank = comm_manager.get_rank("moe_tp_group") if self.moe_tp_size > 1 else 0
        ep_rank = comm_manager.get_rank("moe_ep_group") if self.moe_ep_size > 1 else 0

        self.experts = FusedMoEGMM(
            num_experts=self.n_routed_experts,
            hidden_size=self.hidden_dim,
            intermediate_size=self.intermediate_size,
            bias=True if self.gmm_quant_mode == "w4a8int4" else False,
            quant_config=quant_config,
            tp_size=self.moe_tp_size,
            tp_rank=tp_rank,
            ep_size=self.moe_ep_size,
            ep_rank=ep_rank,
            prefix=f"{prefix}.experts",
            swiglu_limit=self.swiglu_limit,
            enable_custom_swiglu=self.enable_custom_swiglu
        )
        self.moe_ffn = self.experts_w4a8int4 if self.gmm_quant_mode == "w4a8int4" else self.experts
        # MXFP4 backends (including subclasses) record the GMM1 completion event.
        self.is_mxfp4_gmm = isinstance(self.experts.quant_method, W4A8MxFp4MoEGMMMethod)

        self.shared_experts = None
        if config.n_shared_experts is not None:
            self.shared_experts = FusedSharedExpert(
                config,
                infer_config=self.infer_config,
                comm_manager=self.comm_manager,
                is_moe_layer=True,
                prefix=f"{prefix}.shared_experts",
            )

        # Gate options.
        self.gate_init_kwargs = dict(kwargs.get("gate_kwargs") or {})
        self._init_gate(prefix)

        # Cached communication arguments.
        self.dispatch_quant_mode = {
            "w16a16": 0,
            "w8a8int8": 2,
            "w4a8int4": 2,
            "w8a8float8": 3,
            "w8a8mxfloat8": 4,
            "w4a8mxfloat4": 4,
            "w4a4mxfloat4": 4,
        }
        self.dispatch_kwargs = None
        self.combine_kwargs = None

    def _init_gate(self, prefix):
        """
        Create the gate projection, correction bias, and optional hash mapping.
        """
        options = self.gate_init_kwargs
        params_dtype = options.get("params_dtype", torch.float32)
        self.hash = options.get("use_hash_routing", False) and (self.layer_idx < self.config.num_hash_layers)

        # Gate settings reuse the effective expert count and top-k resolved by the common constructor.
        self.routed_scaling_factor = self.config.routed_scaling_factor
        self.scoring_func = self.config.scoring_func
        self.topk_method = self.config.topk_method
        self.n_group = self.config.n_group
        self.topk_group = self.config.topk_group
        self.norm_topk_prob = self.config.norm_topk_prob

        self.gate = ReplicatedLinear(
            self.hidden_dim,
            self.n_routed_experts,
            bias=False,
            quant_config=None,
            params_dtype=params_dtype,
            prefix=f"{prefix}.gate",
        )

        # Optional vision bias, separate from the linear bias and expert correction bias.
        enable_vision = (
            getattr(self.config, "vision_n_layers", 0) > 0
            and self.infer_config.disagg_config.disaggregation_mode != "DECODE"
        )
        self.gate.bias_vl = (
            nn.Parameter(torch.empty(self.n_routed_experts, dtype=torch.float32))
            if enable_vision else None
        )

        # Hash routing map and standard expert correction bias.
        self.tid2eid = None
        if self.hash:
            self.gate.e_score_correction_bias = None
            self.tid2eid = nn.Parameter(
                torch.randint(
                    high=self.n_routed_experts,
                    size=(self.config.vocab_size, self.top_k),
                    dtype=torch.int32,
                ),
                requires_grad=False,
            )
        elif self.topk_method == "noaux_tc":
            self.gate.e_score_correction_bias = nn.Parameter(
                torch.empty(self.n_routed_experts, dtype=torch.float32)
            )
        else:
            self.gate.e_score_correction_bias = None

    def _build_mc2_common_kwargs(self):
        """Build common MC2 dispatch and combine arguments."""
        global_rank = dist.get_rank()
        moe_ep_group_name = self.comm_manager.get_group_name(self.mc2_group_name)
        return {
            "x_active_mask": None,
            "expert_shard_type": 0,
            "shared_expert_rank_num": self.shared_expert_rank_num,
            "moe_expert_num": self.n_routed_experts,
            "global_bs": 0,
            "group_ep": moe_ep_group_name,
            "ep_world_size": self.moe_ep_size,
            "ep_rank_id": global_rank // self.moe_tp_size,
            "group_tp": moe_ep_group_name,
            "tp_world_size": self.moe_tp_size,
            "tp_rank_id": global_rank % self.moe_tp_size,
        }

    def _set_mc2_kwargs(self):
        """
        Configure MC2 dispatch and combine arguments.
        """
        common_kwargs = self._build_mc2_common_kwargs()
        if self.gmm_quant_mode not in self.dispatch_quant_mode:
            quant_mode = self.dispatch_quant_mode["w16a16"]
        else:
            quant_mode = self.dispatch_quant_mode[self.gmm_quant_mode]
        enable_smooth_scale = quant_mode == self.dispatch_quant_mode["w8a8int8"]
        self.dispatch_kwargs = {
            **common_kwargs,
            "scales": self.experts.smooth_scale_1 if enable_smooth_scale else None,
            "quant_mode": quant_mode,
        }
        if self.gmm_quant_mode == "w4a4mxfloat4":
            self.dispatch_kwargs['y_dtype'] = torch_npu.float4_e2m1fn_x2
        elif quant_mode in (self.dispatch_quant_mode["w8a8float8"], self.dispatch_quant_mode["w8a8mxfloat8"]):
            self.dispatch_kwargs['y_dtype'] = torch.float8_e4m3fn
        self.combine_kwargs = common_kwargs
        if self.platform_version != PlatformVersion.ASCEND_950:
            self.dispatch_kwargs["comm_alg"] = "fullmesh_v2"

    def _get_shared_expert_gate_up_proj(self, hidden_states, topk_idx, shared_expert_events):
        """
        Run the shared gate/up projection on the shared stream for decode overlap.
        """
        shared_merged_x = None
        pertoken_scale = None

        if (self.shared_experts is None
            or self.n_shared_experts <= 0):
            return shared_merged_x, pertoken_scale

        if not self.enable_gegraph:
            record_stream(self.enable_multi_streams, hidden_states, self.shared_expert_stream, exe_mode=self.exe_mode)
            record_event(self.enable_multi_streams, shared_expert_events, 0, exe_mode=self.exe_mode)

        with npu_stream_switch(self.enable_multi_streams, self.shared_expert_stream, exe_mode=self.exe_mode):
            if self.enable_gegraph:
                hidden_states = npu_wait_tensor(self.enable_multi_streams, hidden_states, topk_idx)
            else:
                wait_event(self.enable_multi_streams, shared_expert_events, 0, exe_mode=self.exe_mode)

            shared_merged_x, pertoken_scale = self.shared_experts.forward_gate_up(
                hidden_states.view(-1, hidden_states.shape[-1])
            )
        return shared_merged_x, pertoken_scale

    def _get_shared_expert_swiglu(self, shared_merged_x, pertoken_scale,
                                  expanded_x, moe_events):
        """
        Activate and optionally quantize shared gate/up output after routed input preparation.
        """
        shared_pipeline_events = moe_events.get("shared_pipeline", self.shared_pipeline_events)
        if not self.enable_gegraph:
            record_event(self.enable_multi_streams, shared_pipeline_events, 0, exe_mode=self.exe_mode)

        with npu_stream_switch(self.enable_multi_streams, self.shared_expert_stream, exe_mode=self.exe_mode):
            if self.enable_gegraph:
                shared_merged_x = npu_wait_tensor(self.enable_multi_streams, shared_merged_x, expanded_x)
            else:
                wait_event(self.enable_multi_streams, shared_pipeline_events, 0, exe_mode=self.exe_mode)
            intermediate_hidden_states, pertoken_scale = self.shared_experts.forward_activation(
                shared_merged_x, pertoken_scale
            )
        return intermediate_hidden_states, pertoken_scale

    def _get_shared_expert_down_proj(self, intermediate_hidden_states, expert_output,
                                     pertoken_scale, moe_events, *, wait_for_gmm1=False, wait_for_output=True):
        """
        Run the shared down projection after its routed expert dependency.
        """
        shared_expert_events = moe_events.get("shared_expert", self.npu_events)
        if not self.enable_gegraph:
            main_stream = torch.npu.current_stream()
            if wait_for_gmm1:
                dependency_events = moe_events.get("moe_gmm1", self.moe_gmm1_events)
            else:
                dependency_events = moe_events.get("shared_expert_internal", self.shared_expert_internal_event)
                record_event(self.enable_multi_streams, dependency_events, 0, exe_mode=self.exe_mode)

        with npu_stream_switch(self.enable_multi_streams, self.shared_expert_stream, exe_mode=self.exe_mode):
            if self.enable_gegraph:
                intermediate_hidden_states = npu_wait_tensor(
                    self.enable_multi_streams, intermediate_hidden_states, expert_output
                )
            else:
                wait_event(self.enable_multi_streams, dependency_events, 0, exe_mode=self.exe_mode)

            hidden_states_share = self.shared_experts.forward_down(intermediate_hidden_states, pertoken_scale)

            if not self.enable_gegraph:
                record_stream(self.enable_multi_streams, hidden_states_share, main_stream, exe_mode=self.exe_mode)
                record_event(self.enable_multi_streams, shared_expert_events, 1, exe_mode=self.exe_mode)

        if wait_for_output:
            wait_event(self.enable_multi_streams and hidden_states_share is not None,
                       shared_expert_events, 1, exe_mode=self.exe_mode)
        return hidden_states_share

    def _prepare_hidden_states_share(self, hidden_states, shared_expert_events):
        """
        Compute the complete shared FFN outside the staged decode path.
        """
        if self.shared_experts is None or self.n_shared_experts <= 0:
            return None

        return self.forward_shared_expert(
            hidden_states, self.shared_expert_stream, shared_expert_events)

    def _compute_forward_gate(self, hidden_states, input_ids=None, image_mask=None, *, is_prefill=False,
                              gate_topk_fn=None):
        """Select experts with the default gate or a supplied callback."""
        if gate_topk_fn is None:
            return self._forward_gate(hidden_states)

        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        if (self.platform_version == PlatformVersion.ASCEND_950
                and self.gate.weight.dtype in (torch.float16, torch.bfloat16)):
            logits = torch_npu.npu_fused_matmul(
                hidden_states, self.gate.weight, fused_op_type="16cast32"
            )
        elif self.gate.weight.dtype != torch.float32:
            logits = torch.matmul(hidden_states.float(), self.gate.weight.float())
        else:
            logits = self.gate(hidden_states.float())
        return gate_topk_fn(
            self, logits.float(), input_ids, image_mask=image_mask, is_prefill=is_prefill
        )

    def _build_moe_tp_routing_args(self, topk_ids):
        """Build initial routing arguments for the TP path."""
        quant_mode = self._get_routing_quant_mode()
        routing_args = {
            "expert_idx": topk_ids,
            "active_num": topk_ids.numel(),
            "expert_num": self.num_experts,
            "expert_tokens_num_type": 2 if quant_mode == 1 or self.enable_sparse_grouplist else 1,
            "expert_tokens_num_flag": True,
            "active_expert_range": [0, self.num_experts],
            "quant_mode": quant_mode,
        }
        if quant_mode == 1:
            routing_args.update({
                "scale": self.experts.smooth_scale_1,
                "row_idx_type": 0,
                "drop_pad_mode": 0,
            })
        routing_quantizes_input = quant_mode != -1
        return routing_args, routing_quantizes_input

    def _build_moe_tp_gmm_args(self, expanded_x, tokens_per_expert, pertoken_scale, routing_quantizes_input):
        """Build grouped matmul arguments for routed TP tokens."""
        quant_mode = self._get_routing_quant_mode()
        gmm_args = {
            "x": expanded_x,
            "expert_tokens": tokens_per_expert,
            "group_list_type": 2 if quant_mode == 1 or self.enable_sparse_grouplist else 1,
            "swiglu_limit": self.swiglu_limit,
            "swiglu_expert_tokens": tokens_per_expert if self.enable_sparse_grouplist else None
        }

        if routing_quantizes_input:
            if pertoken_scale is None:
                raise ValueError("Quantized routing must provide its activation scale")
            # Forward FP8/FP4 scales so the expert does not quantize packed input again.
            # Routing may already return MX scales in paired [R, G, 2] layout.
            gmm_args["pertoken_scale"] = (
                reshape_mx_scale(pertoken_scale)
                if quant_mode in (3, 9) and pertoken_scale.dim() == 2
                else pertoken_scale
            )
        return gmm_args

    def _get_routing_quant_mode(self) -> int:
        """Select the initial-routing quantization mode."""
        if "w8a8float8" in self.gmm_quant_mode:
            return 5  # FLOAT8_E4M3FN
        elif "a4mxfloat4" in self.gmm_quant_mode:
            return 9  # FLOAT4_E2M1
        elif "a8mxfloat" in self.gmm_quant_mode:
            return 3  # FLOAT8_E4M3FN
        elif "a8int" in self.gmm_quant_mode:
            return 1  # INT8
        else:
            return -1

    def _build_moe_ep_routing_args(self):
        """Build initial routing arguments for EP dispatch."""
        quant_mode = self._get_routing_quant_mode()
        scale = self.experts.smooth_scale_1 if quant_mode == 1 else None
        routing_args = {
            "quant_mode": quant_mode,
            "scale": scale,
            "row_idx_type": 0,
            "drop_pad_mode": 0,
        }
        return routing_args

    def _moe_infer_double_routing(self, x, topk_ids, topk_weight, hidden_states_share,
                                  shared_expert_events, prefill_moe_global_chunks=None):
        """Run EP experts with all-to-all dispatch and combine."""
        num_tokens, h = x.shape
        routing_args = self._build_moe_ep_routing_args()

        hidden_states_list = []
        for hidden_states, topk_ids, topk_weight, hidden_states_share in zip(
            *split_moe_tensors(x, topk_ids, topk_weight, hidden_states_share, num_chunks=prefill_moe_global_chunks)):
            expanded_x, expanded_row_idx, tokens_per_expert, pertoken_scale = torch_npu.npu_moe_init_routing_v2(
                hidden_states,
                expert_idx=topk_ids,
                active_num=topk_ids.shape[0] * topk_ids.shape[1],
                expert_num=self.num_experts,
                expert_tokens_num_type=1,  # 0: cumsum mode(not supported now); 1: count mode
                expert_tokens_num_flag=True,
                active_expert_range=[0, self.num_experts],
                **routing_args
            )

            tokens_per_expert_group, gathered_tokens, gathered_pertoken_scale, input_splits, output_splits =\
                self.dispatch_double_routing(tokens_per_expert, expanded_x, pertoken_scale)

            new_x = self.forward_expert(gathered_tokens, tokens_per_expert_group, gathered_pertoken_scale)

            gathered_tokens = self.forward_combine_double_routing(new_x, expanded_x, input_splits, output_splits)

            wait_event(self.enable_multi_streams, shared_expert_events, 1, exe_mode=self.exe_mode)

            hidden_states = torch_npu.npu_moe_finalize_routing(
                gathered_tokens, skip1=hidden_states_share, skip2=None, bias=None,
                scales=topk_weight.to(gathered_tokens.dtype),
                expanded_src_to_dst_row=expanded_row_idx,
                export_for_source_row=None, drop_pad_mode=2
            )
            if hidden_states.shape[0] > 0:
                hidden_states_list.append(hidden_states)

        if len(hidden_states_list) == 0:
            return x.new_empty(0, h)
        hidden_states = torch.cat(hidden_states_list, dim=0) if len(hidden_states_list) > 1 else hidden_states_list[0]

        return hidden_states.view(num_tokens, h)

    def _moe_infer_dispatch_combine(self, x, topk_ids, topk_weight, hidden_states_share, moe_events,
                                   shared_merged_x=None, pertoken_scale=None, engram_resource_events=None):
        """
        Run decode experts with MC2 dispatch and combine.
        """
        num_tokens, _ = x.shape
        hidden_states = x
        use_shared_pipeline = self.enable_multi_streams and shared_merged_x is not None
        self._set_mc2_kwargs()

        # moe dispatch
        dispatch_args = {
            "x": hidden_states,
            "expert_ids": topk_ids, # [n*topk]
            **self.dispatch_kwargs
        }
        # Resource boundary 4: dispatch is MIX_AIV (Vector window for wkv).
        if engram_resource_events is not None:
            record_event(True, engram_resource_events, 4,
                         self.infer_config.model_config.exe_mode)

        output = torch_npu.npu_moe_distribute_dispatch_v2(**dispatch_args)
        expand_x, dynamic_scale, expand_idx, expert_token_num, ep_recv_counts, tp_recv_counts = output[:6]

        if use_shared_pipeline:
            intermediate_hidden_states, pertoken_scale = self._get_shared_expert_swiglu(
                shared_merged_x, pertoken_scale, expand_x, moe_events)

        # build gmm args
        gmm_args = {
            "x": expand_x,
            "expert_tokens": expert_token_num,
            "group_list_type": 1,
        }
        # MC2 quantization modes: 2 = per-token, 3 = per-group, 4 = MX.
        quant_mode = dispatch_args["quant_mode"]
        if quant_mode in (2, 3, 4):
            gmm_args["pertoken_scale"] = (
                reshape_mx_scale(dynamic_scale) if quant_mode == 4 else dynamic_scale
            )

        # Resource boundary 5: GroupedMM is Cube-heavy, releases Vector window.
        if engram_resource_events is not None:
            record_event(True, engram_resource_events, 5,
                         self.infer_config.model_config.exe_mode)

        # compute experts
        hidden_states_ordered_by_experts = self.moe_ffn(**gmm_args)

        shared_expert_events = moe_events.get("shared_expert", self.npu_events)
        if use_shared_pipeline:
            hidden_states_share = self._get_shared_expert_down_proj(
                intermediate_hidden_states, hidden_states_ordered_by_experts, pertoken_scale, moe_events,
                wait_for_output=False)

        # moe combine
        combine_args = {
            "expand_x": hidden_states_ordered_by_experts,
            "expert_ids": topk_ids,
            "assist_info_for_combine": expand_idx,
            "expert_scales": topk_weight.to(torch.float32), # [n*topk]
            "ep_send_counts": ep_recv_counts,
            "tp_send_counts": tp_recv_counts,
            **self.combine_kwargs
        }

        hidden_states = torch_npu.npu_moe_distribute_combine_v2(**combine_args)

        wait_event(self.enable_multi_streams and hidden_states_share is not None,
                   shared_expert_events, 1, exe_mode=self.exe_mode)

        if hidden_states_share is not None:
            hidden_states = hidden_states + hidden_states_share
        hidden_states = hidden_states.view(num_tokens, self.hidden_dim)
        return hidden_states

    def _moe_infer_tp(self, x, topk_ids, topk_weight, hidden_states_share, moe_events, is_prefill,
                      shared_merged_x=None, pertoken_scale=None, engram_resource_events=None):
        """
        Run routed TP experts and reduce the combined output.
        """
        enable_npugraphex_and_multistream = self.enable_npugraphex_and_multistream and not is_prefill
        use_shared_pipeline = self.enable_multi_streams and not is_prefill and shared_merged_x is not None

        routing_args, routing_quantizes_input = self._build_moe_tp_routing_args(topk_ids)
        if engram_resource_events is not None:
            record_event(True, engram_resource_events, 4, self.exe_mode)
        expanded_x, row_idx, tokens_per_expert, dynamic_scale = torch_npu.npu_moe_init_routing_v2(x, **routing_args)
        if engram_resource_events is not None:
            record_event(True, engram_resource_events, 5, self.exe_mode)

        if use_shared_pipeline:
            intermediate_hidden_states, pertoken_scale = self._get_shared_expert_swiglu(shared_merged_x, pertoken_scale,
                                                                                        expanded_x, moe_events)

        gmm_args = self._build_moe_tp_gmm_args(expanded_x, tokens_per_expert, dynamic_scale, routing_quantizes_input)
        if (enable_npugraphex_and_multistream
            and use_shared_pipeline
            and self.is_mxfp4_gmm):
            self.experts.gmm1_events = moe_events.get("moe_gmm1", self.moe_gmm1_events)
        else:
            self.experts.gmm1_events = None
        expert_output = self.moe_ffn(**gmm_args)

        if use_shared_pipeline:
            hidden_states_share = self._get_shared_expert_down_proj(intermediate_hidden_states, expert_output,
                                                                    pertoken_scale, moe_events,
                                                                    wait_for_gmm1=self.experts.gmm1_events is not None)
        else:
            shared_expert_events = moe_events.get("shared_expert", self.npu_events)
            wait_event(
                self.enable_multi_streams and hidden_states_share is not None, shared_expert_events, 1, self.exe_mode
            )

        output = torch_npu.npu_moe_finalize_routing(
            expert_output, skip1=hidden_states_share, skip2=None, bias=None,
            scales=topk_weight.to(expert_output.dtype),
            expanded_src_to_dst_row=row_idx,
            export_for_source_row=None, drop_pad_mode=2)
        dist.all_reduce(output, group=self.comm_manager.get_group("moe_tp_group"))
        return output

    def experts_w4a8int4(
        self,
        x: torch.Tensor,
        expert_tokens: torch.Tensor,
        group_list_type: int,
        pertoken_scale: torch.Tensor = None,
        final_output_dtype: torch.dtype = torch.bfloat16,
        **kwargs,
    ):
        """
        Run W4A8 INT4 expert matmuls with fused SwiGLU quantization.
        """
        hidden_size = x.size(-1)

        if pertoken_scale is None:
            x, pertoken_scale = torch_npu.npu_dynamic_quant(x)

        if pertoken_scale.dim() > 1:
            pertoken_scale = pertoken_scale.reshape(-1)
            x = x.view(-1, hidden_size)

        mm1_mm3 = torch_npu.npu_grouped_matmul(
            [x], [self.experts.w13_weight], bias=[self.experts.w13_bias],
            scale=[self.experts.w13_weight_scale], per_token_scale=[pertoken_scale],
            group_list=expert_tokens, split_item=3,
            output_dtype=final_output_dtype, group_type=0,
            group_list_type=group_list_type,
            act_type=0
        )[0]

        # fusion kernel: swiglu + clip + dynamic_quant
        # To enhance quantization accuracy, a clip kernel has been introduced prior to the dynamic_quant kernel
        swiglu_limit_args = {}
        if self.swiglu_limit is not None:
            swiglu_limit_args.update({
                # 2: contiguous [gate, up] split with the clamped SwiGLU computation.
                "swiglu_mode": 2,
                "clamp_limit": self.swiglu_limit,
                "glu_alpha": 1,
                "glu_bias": 0
            })
        intermediate_h, pertoken_scale = torch_npu.npu_dequant_swiglu_quant(
            mm1_mm3,
            quant_scale=self.experts.smooth_scale_2,
            group_index=expert_tokens,
            activate_left=True,
            quant_mode=1,
            **swiglu_limit_args,
            )

        out_hidden = torch_npu.npu_grouped_matmul(
            [intermediate_h], [self.experts.w2_weight], bias=[self.experts.w2_bias],
            scale=[self.experts.w2_weight_scale], per_token_scale=[pertoken_scale],
            group_list=expert_tokens, split_item=3,
            output_dtype=final_output_dtype, group_type=0,
            group_list_type=group_list_type,
            act_type=0
        )[0]

        return out_hidden

    def forward(self, hidden_states, is_prefill=False, cur_topk_list=None, *, gate_topk_fn=None, **kwargs):
        """
        Route tokens through experts and merge the shared branch.
        """
        # 1. gate
        input_ids = kwargs.get("input_ids")
        image_mask = kwargs.get("image_mask")
        topk_idx, topk_weight, _ = self._compute_forward_gate(
            hidden_states, input_ids=input_ids, image_mask=image_mask, is_prefill=is_prefill,
            gate_topk_fn=gate_topk_fn,
        )
        if self.force_eplb:
            topk_idx = cur_topk_list
        topk_idx = topk_idx.to(torch.int32)

        # 2. Shared expert computation and gate/up projection
        is_tp_path = self.low_latency_tp or self.moe_tp_size > 1
        use_megamoe = self.enable_prefill_megamoe if is_prefill else self.enable_decode_megamoe
        moe_events = kwargs.get("moe_events") or {}
        shared_expert_events = moe_events.get("shared_expert", self.npu_events)
        hidden_states_share, shared_merged_x, pertoken_scale = None, None, None
        # Only the MegaMoE EP path computes shared experts internally.
        if is_tp_path or not use_megamoe:
            if self.enable_multi_streams and not is_prefill:
                shared_merged_x, pertoken_scale = self._get_shared_expert_gate_up_proj(
                    hidden_states, topk_idx, shared_expert_events)
            else:
                hidden_states_share = self._prepare_hidden_states_share(
                    hidden_states, shared_expert_events)

        # 3. Dispatch tokens for expert computation
        # MOE TP
        engram_resource_events = kwargs.get("engram_resource_events")
        if is_tp_path:
            return self._moe_infer_tp(hidden_states, topk_idx, topk_weight,
                                      hidden_states_share, moe_events, is_prefill,
                                      shared_merged_x, pertoken_scale, engram_resource_events)

        # MOE EP
        if use_megamoe:
            output = self.megamoe_backend.forward_megamoe(self, hidden_states, topk_idx, topk_weight)
            if engram_resource_events is not None:
                record_event(True, engram_resource_events, 5, self.exe_mode)
            return output

        if is_prefill:
            prefill_moe_global_chuncks = kwargs.get("prefill_moe_global_chunks")
            return self._moe_infer_double_routing(hidden_states, topk_idx, topk_weight, hidden_states_share,
                                                  shared_expert_events, prefill_moe_global_chuncks)

        return self._moe_infer_dispatch_combine(hidden_states, topk_idx, topk_weight, hidden_states_share,
                                                moe_events, shared_merged_x, pertoken_scale, engram_resource_events)

    def forward_shared_expert(self, hidden_states, shared_expert_stream=None, shared_expert_events=None,
                              *, input_prepared=False, **kwargs):
        """
        Run the full shared FFN on its assigned stream.
        """
        main_stream = torch.npu.current_stream() if self.enable_multi_streams else None
        if not input_prepared:
            record_stream(self.enable_multi_streams, hidden_states, shared_expert_stream, exe_mode=self.exe_mode)
            record_event(self.enable_multi_streams, shared_expert_events, 0, exe_mode=self.exe_mode)
        with npu_stream_switch(self.enable_multi_streams, shared_expert_stream, exe_mode=self.exe_mode):
            wait_event(self.enable_multi_streams, shared_expert_events, 0, exe_mode=self.exe_mode)
            hidden_states_share = self.shared_experts(hidden_states.view(-1, hidden_states.shape[-1]), **kwargs)
            record_event(self.enable_multi_streams, shared_expert_events, 1, exe_mode=self.exe_mode)
            record_stream(self.enable_multi_streams, hidden_states_share, main_stream, exe_mode=self.exe_mode)
        return hidden_states_share

    def forward_expert(self, gathered_tokens, tokens_per_expert_group, gathered_pertoken_scale):
        """
        Regroup received tokens, run local experts, and restore receive order.
        """
        # reroute
        if "mx" in self.gmm_quant_mode:
            gathered_pertoken_scale = gathered_pertoken_scale.flatten(1)
        hidden_states_ordered_by_experts, gathered_pertoken_scale, gathered_ids_unsort, tokens_per_local_expert = \
                torch_npu.npu_moe_re_routing(gathered_tokens, tokens_per_expert_group.view(self.moe_ep_size, -1),
                per_token_scales=gathered_pertoken_scale)

        # Small EP prefill batches can leave a rank with no tokens. Expert
        # kernels may reject an empty M dimension after rerouting.
        if hidden_states_ordered_by_experts.shape[0] == 0:
            quantized_activation = "a8" in self.gmm_quant_mode or "a4mxfloat4" in self.gmm_quant_mode
            output_dtype = torch.bfloat16 if quantized_activation else hidden_states_ordered_by_experts.dtype
            return hidden_states_ordered_by_experts.new_empty((0, self.hidden_dim), dtype=output_dtype)

        # build gmm args
        gmm_args = {
            "x": hidden_states_ordered_by_experts,
            "expert_tokens": tokens_per_local_expert,
            "group_list_type": 1,
        }

        quant_mode = self._get_routing_quant_mode()
        if quant_mode in (1, 3, 5, 9):
            gmm_args["pertoken_scale"] = (
                reshape_mx_scale(gathered_pertoken_scale)
                if quant_mode in (3, 9) and gathered_pertoken_scale.dim() == 2
                else gathered_pertoken_scale
        )

        # compute experts
        hidden_states_ordered_by_experts = self.moe_ffn(**gmm_args)

        # finalize-rerouting
        new_x = torch.index_select(hidden_states_ordered_by_experts, 0, gathered_ids_unsort.float().argsort().int())
        return new_x

    def forward_combine_double_routing(self, new_x, expanded_x, input_splits, output_splits):
        """
        Return expert outputs to their source EP ranks.
        """
        moe_ep_group = self.comm_manager.get_group("moe_ep_group")
        gathered_tokens = new_x.new_empty(
            (expanded_x.shape[0], new_x.shape[1])
        )
        dist.all_to_all_single(gathered_tokens, new_x, input_splits, output_splits, group=moe_ep_group)
        return gathered_tokens

    def dispatch_double_routing(self, tokens_per_expert, expanded_x, pertoken_scale):
        """
        Dispatch expert tokens and activation scales across EP ranks.
        """
        moe_ep_group = self.comm_manager.get_group("moe_ep_group")
        tokens_per_expert_group = tokens_per_expert.new_empty(tokens_per_expert.shape[0])
        # (total_experts,)->(total_ranks*n_routed_experts_per_rank)
        dist.all_to_all_single(tokens_per_expert_group, tokens_per_expert, group=moe_ep_group)
        # combine tensors, do reduceSum and D2H togather
        combine_tokens = torch.stack([tokens_per_expert_group, tokens_per_expert], dim=0)
        # view: EP, E // EP
        combine_tokens = combine_tokens.view(2, self.moe_ep_size, -1).sum(2)
        all_tokens = combine_tokens[0].sum()
        combine_tokens_cpu = combine_tokens.cpu().tolist()
        input_splits = combine_tokens_cpu[1]
        output_splits = combine_tokens_cpu[0]
        if "a4mxfloat4" in self.gmm_quant_mode:
            expanded_x = expanded_x.view(torch.float8_e4m3fn)
        gathered_tokens = expanded_x.new_empty(all_tokens.item(), expanded_x.shape[1])
        dist.all_to_all_single(gathered_tokens, expanded_x, output_splits, input_splits, group=moe_ep_group)

        gathered_pertoken_scale = self._dispatch_activation_scales(
            pertoken_scale, gathered_tokens.shape[0], input_splits, output_splits, moe_ep_group
        )

        return tokens_per_expert_group, gathered_tokens, gathered_pertoken_scale, input_splits, output_splits

    def _dispatch_activation_scales(self, pertoken_scale, num_received_tokens,
                                    input_splits, output_splits, moe_ep_group):
        """
        Exchange activation scales using the token dispatch splits.
        """
        quant_mode = self._get_routing_quant_mode()
        if quant_mode not in (1, 3, 5, 9):
            return None

        # INT8: FP32 per-token scales, [R]; distinct from smooth_scale_1 smoothing factors.
        # MXFP8: E8M0-encoded scales, [R, M], where M is ceil(H/32) rounded up to an even number.
        # FP8: FP32 per-group scales, [R, ceil(H/128)], with 128 channels per group.
        # MXFP4: E8M0 scales stored as uint8, [R, ceil(H/64), 2].
        # The output's first dimension becomes R; remaining dimensions and the final dtype match the input scales.
        is_mx = quant_mode in (3, 9)
        scale_dtype = pertoken_scale.dtype
        send_scale = pertoken_scale.contiguous()
        if is_mx:
            send_scale = send_scale.view(torch.int8)
        gathered_pertoken_scale = send_scale.new_empty(
            (num_received_tokens, *send_scale.shape[1:])
        )
        dist.all_to_all_single(
            gathered_pertoken_scale, send_scale,
            output_splits, input_splits, group=moe_ep_group,
        )
        if is_mx:
            gathered_pertoken_scale = gathered_pertoken_scale.view(scale_dtype)
        return gathered_pertoken_scale

    def _forward_gate(self, hidden_states):
        """
        Compute routing scores and select weighted top-k experts.
        """
        # compute gating score
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        token_num = hidden_states.shape[0]
        logits = self.gate(hidden_states.float())

        # noaux_tc uses the fused top-k operator.
        if self.topk_method == "noaux_tc":
            topk_weight, topk_idx, _ = torch_npu.npu_moe_gating_top_k(
                logits,
                k=self.top_k,
                bias=self.gate.e_score_correction_bias.float(),
                k_group=self.topk_group,
                group_count=self.n_group,
                group_select_mode=1,
                renorm=0,       # 0: softmax->topk; 1: topk->softmax
                norm_type=1,    # 0: softmax; 1: sigmoid
                routed_scaling_factor=self.routed_scaling_factor,
                eps=float(1e-20)
            )
            return topk_idx, topk_weight, None

        if self.scoring_func == "sigmoid":
            scores = logits.sigmoid()
        elif self.scoring_func == "softmax":
            scores = logits.softmax(dim=-1, dtype=torch.float32)
        else:
            raise NotImplementedError(
                f"insupportable scoring function for MoE gating: {self.scoring_func}"
            )

        # select top-k experts
        if self.topk_method == "greedy":
            topk_weight, topk_idx = torch.topk(
                scores, k=self.top_k, dim=-1, sorted=False
            )
        elif self.topk_method == "group_limited_greedy":
            group_scores = (
                scores.view(token_num, self.n_group, -1).max(dim=-1).values
            )  # [n, n_group]
            group_idx = torch.topk(
                group_scores, k=self.topk_group, dim=-1, sorted=False
            )[
                1
            ]  # [n, top_k_group]
            group_mask = torch.zeros_like(group_scores)  # [n, n_group]
            group_mask.scatter_(1, group_idx, 1)  # [n, n_group]
            score_mask = (
                group_mask.unsqueeze(-1)
                .expand(
                    token_num, self.n_group, self.n_routed_experts // self.n_group
                )
                .reshape(token_num, -1)
            )  # [n, e]
            tmp_scores = scores.masked_fill(~score_mask.bool(), 0.0)  # [n, e]
            topk_weight, topk_idx = torch.topk(
                tmp_scores, k=self.top_k, dim=-1, sorted=False
            )
        else:
            raise NotImplementedError(
                f"insupportable TopK function for MoE gating: {self.topk_method}"
            )

        # norm gate to sum 1
        if self.top_k > 1 and self.norm_topk_prob:
            denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20
            topk_weight = topk_weight / denominator
        topk_weight = topk_weight * self.routed_scaling_factor # must multiply the scaling factor

        return topk_idx, topk_weight, None

    def forward_gate_init_routing(self, hidden_states, cur_topk_list=None):
        """
        Select experts and expand tokens for initial routing.
        """
        # gate
        topk_idx, topk_weight, _ = self._forward_gate(hidden_states)
        if self.force_eplb:
            topk_idx = cur_topk_list
        topk_idx = topk_idx.to(torch.int32)

        # init_routing
        h = hidden_states.shape[-1]
        hidden_states = hidden_states.view(-1, h)
        expanded_x, expanded_row_idx, tokens_per_expert, pertoken_scale = torch_npu.npu_moe_init_routing_v2(
            hidden_states,
            expert_idx=topk_idx,
            active_num=topk_idx.shape[0] * topk_idx.shape[1],
            scale=self.experts.smooth_scale_1 if "a8" in self.gmm_quant_mode else None,
            expert_num=self.num_experts,
            expert_tokens_num_type=1,
            expert_tokens_num_flag=True, active_expert_range=[0, self.num_experts],
            quant_mode=1 if "a8" in self.gmm_quant_mode else -1
        )
        return expanded_x, expanded_row_idx, tokens_per_expert, pertoken_scale, topk_weight

    def forward_finalize_routing(self, hidden_states, gathered_tokens, hidden_states_share,
                                 topk_weight, expanded_row_idx):
        """
        Restore token order and merge weighted routed and shared outputs.
        """
        hidden_states = torch_npu.npu_moe_finalize_routing(
            gathered_tokens, skip1=hidden_states_share, skip2=None, bias=None,
            scales=topk_weight.to(gathered_tokens.dtype),
            expanded_src_to_dst_row=expanded_row_idx,
            export_for_source_row=None, drop_pad_mode=2
        )

        return hidden_states
