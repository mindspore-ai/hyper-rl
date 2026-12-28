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
"""Ascend 950 device admission and local training limits."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from hyper_rl.unified_execution.modules.shifted_mhc import minimum_sequence_length
from hyper_rl.unified_execution.ops.ascend_bf16 import require_ascend_950


@pytest.mark.parametrize("name", ["Ascend950DT_9582", "Ascend910_95"])
def test_role_device(name: str) -> None:
    """Check the explicit role device and the active trainer device separately."""
    device = SimpleNamespace(type="npu", index=3)
    npu = Mock()
    npu.get_device_name.return_value = name
    with patch.object(torch, "npu", npu, create=True):
        require_ascend_950(device)
        npu.get_device_name.assert_called_once_with(device)
        require_ascend_950()
        npu.get_device_name.assert_called_with()


@pytest.mark.parametrize("name", ["Ascend910B3", "Ascend910_93", "unknown"])
def test_reject_unsupported_device(name: str) -> None:
    """Never route unsupported devices to a different operator family."""
    with patch.object(torch, "npu", Mock(), create=True) as npu:
        npu.get_device_name.return_value = name
        with pytest.raises(RuntimeError, match="requires Ascend 950"):
            require_ascend_950()
        with pytest.raises(RuntimeError, match="requires Ascend 950"):
            require_ascend_950(SimpleNamespace(type="npu", index=2))


@pytest.mark.parametrize("cores,local", [(32, 40), (64, 64)])
def test_training_minimum(cores, local):
    """Use the active HMC kernel's lower bound per CP rank."""
    spec = Mock(return_value=SimpleNamespace(num_vector_cores=cores))
    device = SimpleNamespace(type="npu", index=2)
    with patch.dict(sys.modules, {
        "hyper_multicore._core_spec": SimpleNamespace(get_device_core_spec=spec),
        "hyper_multicore.modules.mega_mhc_common": SimpleNamespace(MHC_GRAD_MIN_TOKENS=40),
    }):
        assert minimum_sequence_length(4, device) == 4 * local
        spec.assert_called_once_with(2)
