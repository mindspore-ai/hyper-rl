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
"""Post-build binding for Actor and Reference roles."""

import unittest
from unittest.mock import Mock, call, patch

from torch import nn

from hyper_rl.unified_execution.models.qwen3 import training as qwen3
from hyper_rl.unified_execution.training import bindings


class TestTrainingBindings(unittest.TestCase):
    """Check which adaptations run and when the Actor's structure is recorded."""

    def test_moe_actor_and_reference(self) -> None:
        """Capture only the Actor before binding the same expert and attention paths on both roles."""
        actor, reference = nn.Identity(), nn.Identity()
        plan = {"model_family": "qwen3_moe", "attention_backend": "flash_attention_npu_v4", "batch_invariant": {}}
        hooks = Mock()
        with patch.object(qwen3, "capture_training_structure", hooks.capture), \
                patch.object(qwen3, "bind_native_unpermute", hooks.experts), \
                patch.object(qwen3, "bind_gqa_v4_backend", hooks.attention), \
                patch.object(bindings, "guard_training_numerics", hooks.guard):
            bindings.bind_training_role(actor, plan, actor=True)
            bindings.bind_training_role(reference, plan)

        self.assertIs(plan["training_structure"], hooks.capture.return_value)
        self.assertEqual(hooks.mock_calls, [
            call.capture(actor, plan), call.experts(actor), call.attention(actor), call.guard(actor, {}),
            call.experts(reference), call.attention(reference), call.guard(reference, {}),
        ])

    def test_dense_native_keeps_original_compute(self) -> None:
        """A native Dense reference needs neither the MoE fix nor V4."""
        plan = {"model_family": "qwen3", "attention_backend": "native"}
        with patch.object(qwen3, "bind_native_unpermute") as experts, \
                patch.object(qwen3, "bind_gqa_v4_backend") as attention:
            bindings.bind_training_role(nn.Identity(), plan)
        experts.assert_not_called()
        attention.assert_not_called()
        self.assertNotIn("training_structure", plan)

    def test_deepseek_factory_owns_compute(self) -> None:
        """DS4.1 needs only the common numerical guard after the HP factory returns."""
        plan = {"model_family": "deepseek_v41", "attention_backend": "sparse_flash_mla", "batch_invariant": {}}
        actor, reference = nn.Identity(), nn.Identity()
        with patch.object(bindings, "resolve_runtime_symbol") as resolve, \
                patch.object(bindings, "guard_training_numerics") as guard:
            bindings.bind_training_role(actor, plan, actor=True)
            bindings.bind_training_role(reference, plan)
        resolve.assert_not_called()
        self.assertEqual(guard.call_args_list, [call(actor, {}), call(reference, {})])
        self.assertNotIn("training_structure", plan)
