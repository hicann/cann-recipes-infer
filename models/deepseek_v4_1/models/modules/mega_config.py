# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0.
"""Helper for querying Mega kernel backend switches from inference config."""

from executor.core.config import PlatformVersion


def use_mega_kernel(infer_config, name):
    model = infer_config.model_config
    backend = model.custom_params.get("kernel_config", {}).get(name, "native")
    if backend not in ("native", "ascendc"):
        raise ValueError(f"kernel_config.{name} must be native or ascendc")
    if backend == "ascendc" and (model.platform_version != PlatformVersion.ASCEND_950
                                 or model.exe_mode not in ("eager", "npugraph_ex")):
        raise ValueError(f"{name} requires Ascend 950 in eager or npugraph_ex mode")
    return backend == "ascendc"
