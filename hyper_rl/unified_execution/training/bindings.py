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
"""Bind a built HP role to the same execution contract as its rollout worker."""

from torch import nn

from hyper_rl.unified_execution.batch_invariant import guard_training_numerics
from hyper_rl.unified_execution.models import get_model_family, resolve_runtime_symbol


def bind_training_role(model: nn.Module, plan: dict, *, actor: bool = False) -> None:
    """Apply the family's post-build adapter, then guard the shared numerical policy."""
    family = get_model_family(plan["model_family"])
    if family.training_binding is not None:
        bind = resolve_runtime_symbol(family.training_binding)
        bind(model, plan, family=family, actor=actor)
    if "batch_invariant" in plan:
        guard_training_numerics(model, plan["batch_invariant"])
