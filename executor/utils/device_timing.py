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

"""NPU event durations in seconds, aligned to the existing inference samples."""


def sum_device_times(samples):
    """Missing events invalidate the measurement, including partial batches."""
    if any(value is None for value in samples):
        return None
    return sum(samples)


def device_suffix(seconds, *, zos=False):
    if seconds is None:
        return ""
    # The ZOS primary duration already comes from this event pair.
    return " (device)" if zos else f" | device: {seconds * 1000:.2f} ms"
