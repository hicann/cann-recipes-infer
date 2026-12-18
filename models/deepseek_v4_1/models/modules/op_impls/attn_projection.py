# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0.
"""Op registry selection for the fused attention prologue/epilogue backends."""

from ..registry import register_op_impl


@register_op_impl(op_type="attn_prologue", func_key="attn_prologue_ascendc")
def attn_prologue_ascendc(attention, role):
    from ..attn_prologue import AttnPrologueBackend
    return AttnPrologueBackend(attention, role)


@register_op_impl(op_type="attn_prologue", func_key="attn_prologue_native")
def attn_prologue_native(attention, role):
    return None


@register_op_impl(op_type="attn_epilogue", func_key="attn_epilogue_ascendc")
def attn_epilogue_ascendc(attention):
    from ..attn_epilogue import AttnEpilogueBackend
    return AttnEpilogueBackend(attention)


@register_op_impl(op_type="attn_epilogue", func_key="attn_epilogue_native")
def attn_epilogue_native(attention):
    return None
