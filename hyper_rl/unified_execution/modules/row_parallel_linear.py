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
"""Row-parallel projection with shared PIK arithmetic and HP parameter ownership."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from hyper_parallel.components.parallelism_invariant import row_parallel_linear as hp_pik
from hyper_parallel.models.replacement import module_replacement


class PikLinear(nn.Linear):
    """Row-parallel linear with its numeric plan and TP group fixed at construction."""

    def __init__(self, module: nn.Linear, context: hp_pik.PikContext) -> None:
        """Reuse the original parameters; HP shards their storage after replacement."""
        # Linear.__init__ would allocate and initialize replacement Parameters.
        nn.Module.__init__(self)  # pylint: disable=non-parent-init-called
        self.in_features, self.out_features = module.in_features, module.out_features
        self.register_parameter("weight", module.weight)
        self.register_parameter("bias", module.bias)
        self.pik_context = context
        self.compute_projection = hp_pik.pik_linear
        self.train(module.training)

    # HP recipes bind nn.Linear's public input keyword.
    def forward(self, input: torch.Tensor) -> torch.Tensor:  # pylint: disable=redefined-builtin
        """Return the HP result unchanged so PIK alone reduces replicated output gradients."""
        return self.compute_projection(input, self.weight, self.bias, context=self.pik_context)


@module_replacement
def build_pik_linear(*, module: nn.Module, module_fqn: str, context: Mapping[str, Any],
                     num_leaves: int = 8, leaf_layout: str = "strided",
                     fill_uninitialized_memory: bool = False) -> PikLinear:
    """Build the PIK projection from the original parameters and the current TP group."""
    if module.__class__ is not nn.Linear:  # Exact Linear avoids discarding custom computation.
        raise ValueError(f"PIK replacement requires an ordinary Linear at {module_fqn}")
    if context.get("pp"):
        raise ValueError("Qwen3 PIK PP integration is not yet validated")
    tp_group = context["mesh"].device_mesh["tp"].get_group() if context.get("tp") else None
    pik_context = hp_pik.prepare_pik(
        module.in_features, module.out_features, plan=hp_pik.PikPlan(num_leaves, leaf_layout),
        group=tp_group, sequence_parallel=tp_group is not None and bool(context.get("sequence_parallel")),
        sequence_dim=1, policy={"fill_uninitialized_memory": fill_uninitialized_memory},
    )
    return PikLinear(module, pik_context)
