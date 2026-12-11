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
"""Framework-free defaults for host-native Hyper-RL system tests."""

from __future__ import annotations

import os


def _ensure_loopback_no_proxy() -> None:
    """Keep local agent gateways and colocated vLLM traffic off external proxies."""
    existing = [
        item.strip()
        for key in ("no_proxy", "NO_PROXY")
        for item in os.environ.get(key, "").split(",")
        if item.strip()
    ]
    for host in ("localhost", "127.0.0.1", "::1"):
        if host not in existing:
            existing.append(host)
    merged = ",".join(existing)
    os.environ["no_proxy"] = merged
    os.environ["NO_PROXY"] = merged


os.environ.setdefault("HYPER_PARALLEL_PLATFORM", "torch")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("RL_ST_BACKEND", "host")
os.environ.setdefault("RL_ST_TIMEOUT", "3600")
os.environ.setdefault("RL_ST_HCCL_BASE_PORT", "62000")
_ensure_loopback_no_proxy()
