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
"""Resolve repository root assets for both editable and wheel-installed test runs."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path


def _has_repo_assets(path: Path) -> bool:
    """Return True when *path* contains top-level repository assets."""
    return (path / "examples").is_dir() and (path / "docker").is_dir()


def repo_root(anchor: str | Path | None = None) -> Path:
    """Return the Hyper-RL checkout root containing ``examples/`` and ``docker/``."""
    candidates: list[Path] = []
    spec = find_spec("hyper_rl")
    if spec is not None and spec.origin is not None:
        candidates.append(Path(spec.origin).resolve().parents[1])
    roots = [Path(__file__).resolve(), Path.cwd().resolve()]
    if anchor is not None:
        roots.insert(0, Path(anchor).resolve())
    for start in roots:
        for parent in (start, *start.parents):
            candidates.append(parent)
            candidates.append(parent / "hyper-rl")
    for candidate in candidates:
        if _has_repo_assets(candidate):
            return candidate
    raise FileNotFoundError(
        "Could not locate Hyper-RL repository root containing examples/ and docker/"
    )
