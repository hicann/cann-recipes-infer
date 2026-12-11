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


"""Lazy registry mapping model names to model and config classes."""

import importlib

_specs: dict[str, list[tuple[str, str]]] = {
    "bailing_2_5": [
        ("models.bailing_2_5.models.modeling_bailing_moe_v2_5", "BailingMoeV25ForCausalLM"),
        ("models.bailing_2_5.models.configuration_bailing_moe_v2_5", "BailingMoeV25Config"),
    ],
    "deepseek_r1": [
        ("models.deepseek_r1.models.modeling_deepseek", "DeepseekV3ForCausalLM"),
        ("models.deepseek_r1.models.modeling_deepseek", "DeepseekV3ModelMTP"),
        ("models.deepseek_r1.models.configuration_deepseek", "DeepseekV3Config"),
    ],
    "deepseek_v3_2_exp": [
        ("models.deepseek_v3_2_exp.models.modeling_deepseek", "DeepseekV3ForCausalLM"),
        ("models.deepseek_v3_2_exp.models.modeling_deepseek", "DeepseekV3ModelMTP"),
        ("models.deepseek_v3_2_exp.models.configuration_deepseek", "DeepseekV3IndexConfig"),
    ],
    "deepseek_v4": [
        ("models.deepseek_v4.models.modeling_deepseek", "DeepseekV3ForCausalLM"),
        ("models.deepseek_v4.models.modeling_deepseek", "DeepseekV3ModelMTP"),
        ("models.deepseek_v4.models.configuration_deepseek", "DeepseekV3Config"),
    ],
    "deepseek_v4_1": [
        ("models.deepseek_v4_1.models.modeling_deepseek", "DeepseekV41VisionForCausalLM"),
        ("models.deepseek_v4_1.models.configuration_deepseek", "DeepseekV41Config"),
    ],
    "deepseek_v2_lite": [
        ("models.deepseek_r1.models.modeling_deepseek", "DeepseekV3ForCausalLM"),
        ("models.deepseek_r1.models.configuration_deepseek", "DeepseekV3Config"),
    ],
    "gemma_4_e2b": [
        ("models.gemma_4_e2b.models.modeling_gemma4_e2b", "Gemma4E2BForCausalLM"),
        ("models.gemma_4_e2b.models.configuration_gemma4_e2b", "Gemma4E2BConfig"),
    ],
    "gemma_4": [
        ("models.gemma_4.models.modeling_gemma4", "Gemma4ForCausalLM"),
        ("models.gemma_4.models.configuration_gemma4", "Gemma4TextConfig"),
    ],
    "gpt_oss": [
        ("models.gpt_oss.models.modeling_gpt_oss", "GptOssForCausalLM"),
        ("models.gpt_oss.models.configuration_gpt_oss", "GptOssConfig"),
    ],
    "glm_5": [
        ("models.glm_5.models.modeling_glm", "GlmMoeDsaForCausalLM"),
        ("models.glm_5.models.modeling_glm", "GlmMoeDsaModelMTP"),
        ("models.glm_5.models.configuration_glm", "GlmMoeDsaConfig"),
    ],
    "glm_5_3": [
        ("models.glm_5_3.models.modeling_glm53", "Glm53ForCausalLM"),
        ("models.glm_5_3.models.configuration_glm53", "Glm53Config"),
    ],
    "hy3": [
        ("models.hy3.models.modeling_hy_v3", "HYV3ForCausalLM"),
        ("models.hy3.models.modeling_hy_v3", "HYV3ModelMTP"),
        ("models.hy3.models.configuration_hy_v3", "HYV3Config"),
    ],
    "kimi_k2": [
        ("models.deepseek_r1.models.modeling_deepseek", "DeepseekV3ForCausalLM"),
        ("models.deepseek_r1.models.configuration_deepseek", "DeepseekV3Config"),
    ],
    "kimi_k2_thinking": [
        ("models.kimi_k2_thinking.models.modeling_deepseek", "DeepseekV3ForCausalLM"),
        ("models.kimi_k2_thinking.models.modeling_deepseek", "DeepseekV3ModelMTP"),
        ("models.kimi_k2_thinking.models.configuration_deepseek", "DeepseekV3Config"),
    ],
    "kimi_k3": [
        ("models.kimi_k3_1.models.modeling_kimi_k3", "KimiLinearForCausalLM"),
        ("models.kimi_k3_1.models.configuration_kimi_k3", "KimiLinearConfig"),
    ],
    "kimi_k3_1": [
        ("models.kimi_k3_1.models.modeling_kimi_k3", "KimiLinearForCausalLM"),
        ("models.kimi_k3_1.models.configuration_kimi_k3", "KimiLinearConfig"),
    ],
    "longcat_flash_lite": [
        ("models.longcat_flash_lite.models.modeling_longcat_flash_lite", "LongcatFlashNgramForCausalLM"),
        ("models.longcat_flash_lite.models.configuration_longcat_flash_lite", "LongcatFlashNgramConfig"),
    ],
    "qwen25_7b_instruct": [
        ("models.qwen.models.modeling_qwen", "QwenForCausalLM"),
        ("models.qwen.models.configuration_qwen", "Qwen2Config"),
    ],
    "qwen3_1_7b": [
        ("models.qwen.models.modeling_qwen", "QwenForCausalLM"),
        ("models.qwen.models.configuration_qwen", "Qwen3Config"),
    ],
    "qwen3_8b": [
        ("models.qwen.models.modeling_qwen", "QwenForCausalLM"),
        ("models.qwen.models.configuration_qwen", "Qwen3Config"),
    ],
    "qwen3_moe": [
        ("models.qwen3_moe.models.modeling_qwen3_moe", "Qwen3MoeForCausalLM"),
        ("models.qwen3_moe.models.configuration_qwen3_moe", "Qwen3MoeConfig"),
    ],
    "step3p7_flash": [
        ("models.step3p7_flash.models.modeling_step3p7", "Step3p5ForCausalLM"),
        ("models.step3p7_flash.models.configuration_step3p7", "Step3p7TextConfig"),
    ],
    "qwen3.5": [
        ("models.qwen3_5.models.modeling_qwen3_5_moe", "Qwen3_5MoeForCausalLM"),
        ("models.qwen3_5.models.configuration_qwen3_5_moe", "Qwen3_5MoeTextConfig"),
    ],
    "longcat_flash": [
        ("models.longcat_flash.models.modeling_longcat_flash", "LongcatFlashForCausalLM"),
        ("models.longcat_flash.models.modeling_longcat_flash", "LongcatFlashModelMTP"),
        ("models.longcat_flash.models.configuration_longcat_flash", "LongcatFlashConfig"),
    ],
    "longcat_flash_ffn": [
        ("models.longcat_flash.models.ffn", "FFNForCausalLM"),
        ("models.longcat_flash.models.configuration_longcat_flash", "LongcatFlashConfig"),
    ],
    "longcat_next": [
        ("models.longcat_next.models.modeling_longcat_next", "LongcatNextForCausalLM"),
        ("models.longcat_next.models.configuration_longcat_next", "LongcatNextConfig"),
    ],
}

_speculative_specs: dict[tuple[str, str], tuple[tuple[str, str], tuple[str, str]]] = {
    ("deepseek_v4", "dspark"): (
        ("models.deepseek_v4.models.modeling_dspark", "DeepseekV4DSparkProposalModel"),
        ("models.deepseek_v4.models.configuration_deepseek", "DeepseekV3Config"),
    ),
    ("deepseek_v4_1", "dspark"): (
        ("models.deepseek_v4_1.models.modeling_dspark", "DeepseekV41DSparkProposalModel"),
        ("models.deepseek_v4_1.models.configuration_deepseek", "DeepseekV41Config"),
    ),
}


def load_model_classes(name: str) -> tuple:
    if name not in _specs:
        raise ValueError(f"Unsupported model: {name}")
    try:
        return tuple(getattr(importlib.import_module(m), a) for m, a in _specs[name])
    except Exception as e:
        raise ImportError(f"failed to load model '{name}': {e}") from e


def load_speculative_model_classes(name: str, speculative_method: str):
    """Load the model and config classes for a speculative backend."""
    if speculative_method == "mtp":
        model_classes = load_model_classes(name)
        if len(model_classes) != 3:
            raise ValueError(f"Model {name!r} does not provide a native MTP implementation")
        _, draft_model_class, config_class = model_classes
        return draft_model_class, config_class

    class_specs = _speculative_specs.get((name, speculative_method))
    if class_specs is None:
        supported = sorted(method for model, method in _speculative_specs if model == name)
        raise ValueError(
            f"Model {name!r} does not support speculative method "
            f"{speculative_method!r}; supported methods: {supported}"
        )
    try:
        return tuple(getattr(importlib.import_module(m), a) for m, a in class_specs)
    except Exception as e:
        raise ImportError(
            f"failed to load speculative method {speculative_method!r} "
            f"for {name!r}: {e}"
        ) from e


def apply_model_parallel_config(config):
    if config.model_config.custom_params.get("enable_afd", False):
        from models.longcat_flash.afd import apply_parallel_config
        apply_parallel_config(config)


def get_model_prompt_dp_rank(config, global_rank: int) -> int:
    if config.model_config.custom_params.get("enable_afd", False):
        from models.longcat_flash.afd import get_prompt_dp_rank
        return get_prompt_dp_rank(config, global_rank)
    return global_rank // config.parallel_config.attn_tp_size


def create_model_offline_engine(config):
    """Create the model-specific engine, falling back to the standard engine."""
    if config.model_config.custom_params.get("enable_afd", False):
        from models.longcat_flash.afd import create_offline_engine
        engine = create_offline_engine(config)
        if engine is not None:
            return engine
    from executor.core.engine import ExecutionEngine
    return ExecutionEngine(config)
