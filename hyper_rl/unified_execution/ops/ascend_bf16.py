# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Hardware requirements for the DeepSeek-V4.1 BF16 roles."""

import torch


def require_ascend_950(device: torch.device | None = None) -> None:
    """Validate the role-local NPU before loading operators or allocating model weights."""
    if (device is not None and device.type != "npu") or not hasattr(torch, "npu"):
        raise RuntimeError("DeepSeek-V4.1 BF16 unified execution requires Ascend 950")
    name = torch.npu.get_device_name() if device is None else torch.npu.get_device_name(device)
    # Some runtimes expose the 950 family through its SoC identifier.
    if not name.startswith(("Ascend950", "Ascend910_95")):
        raise RuntimeError(f"DeepSeek-V4.1 BF16 unified execution requires Ascend 950, got {name}")
