# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0.
"""Helper for querying Mega kernel backend switches from inference config."""


def use_mega_kernel(infer_config, name):
    backend = infer_config.model_config.custom_params.get("kernel_config", {}).get(name, "native")
    return backend == "ascendc"
