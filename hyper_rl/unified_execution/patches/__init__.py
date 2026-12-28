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
"""Ordered patch sets. Each set applies to a single upstream source tree."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PatchSeries:
    """Keep alternative build configurations separate, even when the upstream is the same."""

    upstream: str
    revision: str
    files: tuple[str, ...]

    def paths(self) -> tuple[Path, ...]:
        """Resolve from the installed package and fail on missing patch data."""
        paths = tuple(Path(__file__).parent / self.upstream / name for name in self.files)
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)
        return paths


SERIES = {
    "vllm-shutdown": PatchSeries("vllm/runtime", "ced6857a", ("idle-shutdown.patch",)),
    "indexer-950": PatchSeries("ops-transformer/arch35/lightning_indexer_v2", "0b080751", ("ordered-heads.patch",)),
    "mega-gate-950": PatchSeries("hyper-multicore/arch35/mega_gate", "716051ac",
                                  ("scatter-indices.patch", "route-precision.patch")),
}
