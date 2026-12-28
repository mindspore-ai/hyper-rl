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
"""Lifetime of the Ascend 950 MegaMHC plans used by captured graphs."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import weakref

import torch

from hyper_rl.unified_execution.modules import shifted_mhc
from hyper_rl.unified_execution.modules.shifted_mhc import prepare_mhc_decode


class TestDecodeMHC(unittest.TestCase):
    """Retain only plans used by captured graphs."""

    def test_950_owns_the_exact_captured_plans(self) -> None:
        """Recapturing a bucket after eviction must retain both graphs' original tensors."""
        plans = []
        device = SimpleNamespace(type="npu", index=1)
        npu = SimpleNamespace(is_current_stream_capturing=Mock(side_effect=[False, True, True]))

        def lookup(*key):
            self.assertEqual(key, (4, 1280, 1, 32, 32))
            tensor = torch.zeros(4)
            plans.append(weakref.ref(tensor))
            return SimpleNamespace(runtime_config=tensor)

        module = SimpleNamespace(get_device_core_spec=lambda _: SimpleNamespace(num_cube_cores=32),
                                 DEFAULT_TOKEN_TILE=32, _get_cached_plan=lookup)
        with (patch.object(shifted_mhc, "import_module", return_value=module),
              patch.object(torch, "npu", npu, create=True)):
            activate = prepare_mhc_decode(1280, device)
            for _ in range(3):
                activate(4)
            self.assertEqual(len(plans), 2)
            self.assertTrue(all(ref() is not None for ref in plans))
            del activate
            self.assertTrue(all(ref() is None for ref in plans))
