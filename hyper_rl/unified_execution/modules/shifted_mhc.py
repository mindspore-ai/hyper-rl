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
"""HP shifted mHC for the CPU reference and Ascend 950 capture."""

from collections.abc import Callable
from functools import wraps
from importlib import import_module

import torch
from torch.nn import functional as F

from hyper_parallel.components.modules.mhc.pipelined_mhc import ShiftedPipelinedMhcModule


def minimum_sequence_length(cp_size: int, device: torch.device) -> int:
    """Keep each local shard large enough for the fused mHC backward kernel."""
    # Only fused training roles require the optional native runtime.
    from hyper_multicore._core_spec import get_device_core_spec  # pylint: disable=C0415
    from hyper_multicore.modules.mega_mhc_common import MHC_GRAD_MIN_TOKENS  # pylint: disable=C0415

    index = device.index if device.index is not None else torch.npu.current_device()
    return cp_size * max(MHC_GRAD_MIN_TOKENS, get_device_core_spec(index).num_vector_cores)


def prepare_mhc_decode(hidden_size: int, device: torch.device) -> Callable[[int], None]:
    """Keep the exact HP task descriptors referenced by each captured Decode graph alive."""
    mhc = import_module("hyper_multicore.modules.mega_mhc.function")
    index = device.index if device.index is not None else torch.npu.current_device()
    cores = mhc.get_device_core_spec(index).num_cube_cores
    retained = {}

    def retain(rows: int) -> None:
        # Prefill can evict this shape from the operator's LRU, even between
        # captures of the same bucket. Every captured address must stay valid.
        if torch.npu.is_current_stream_capturing():
            plan = mhc._get_cached_plan(rows, hidden_size, index, cores, mhc.DEFAULT_TOKEN_TILE)
            retained[id(plan)] = plan

    return retain


def bind_mhc_tiles(module: ShiftedPipelinedMhcModule) -> None:
    """Pad token-local inputs to complete HP tiles and discard unused output rows."""
    if type(module) is not ShiftedPipelinedMhcModule:
        raise ValueError("Shared mHC requires HP's unfused shifted implementation")
    if hasattr(module, "unified_token_tile"):
        return
    advance = module.advance
    tile = module.token_tile

    @wraps(advance)
    def aligned(previous_output, residual, previous_pre_mix, previous_post_mix, previous_residual_mix, norm_weight):
        rows = previous_output.size(1)
        tail = -rows % tile
        values = (previous_output, residual, previous_pre_mix, previous_post_mix, previous_residual_mix)
        if not tail:
            return advance(*values, norm_weight)
        padded = (F.pad(value, (0, 0) * (value.ndim - 2) + (0, tail)) for value in values)
        return tuple(value[:, :rows] for value in advance(*padded, norm_weight))

    module.advance = aligned
    module.unified_token_tile = tile
