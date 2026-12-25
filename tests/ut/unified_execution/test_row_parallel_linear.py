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
"""Regression tests for gradient ownership across the HyperRL projection boundary."""
from unittest.mock import patch

import torch

from hyper_parallel.components.parallelism_invariant import row_parallel_linear as hp_pik
from hyper_rl.unified_execution.modules.row_parallel_linear import PikLinear


def test_replicated_projection_preserves_autograd_edge():
    """Adding a second autograd wrapper here would double the TP gradient reduction."""
    context = hp_pik.PikContext(hp_pik.PikPlan(2), 8, 3, None, 2, 0, 0)
    original = torch.nn.Linear(4, 3)
    inputs = torch.randn(2, 4, requires_grad=True)
    projected = original(inputs)
    with patch.object(hp_pik, "pik_linear", return_value=projected) as projection:
        layer = PikLinear(original, context)
        assert layer(inputs) is projected
    projection.assert_called_once_with(inputs, original.weight, original.bias, context=context)
