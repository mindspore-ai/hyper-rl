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
"""Two-step GRPO model consistency acceptance."""

import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import pytest
import yaml

from tests.common.mark_utils import arg_mark
from .st_cases import GRPO_MOE, REPO_ROOT, prepare_moe_config
from .st_runtime import available_port, resources


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_grpo_model_consistency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Replay independently sampled token probabilities before both GRPO updates."""
    monkeypatch.setenv("RL_ST_REQUIRED", "1")
    model, data, _, devices = resources(GRPO_MOE)
    output = tmp_path
    if os.environ.get("RL_ST_RESULT_ROOT"):
        output = Path(os.environ["RL_ST_RESULT_ROOT"]).resolve() / f"consistency-{uuid4().hex[:10]}"
        output.mkdir(parents=True)
    recipe = output / "unified.yaml"
    config = prepare_moe_config("unified", available_port(), model, data, output)
    recipe.write_text(yaml.safe_dump(config, sort_keys=False))
    report = output / "consistency.json"
    runner = REPO_ROOT / "examples/consistency/scripts/run_consistency.py"
    hccl_port = int(os.environ.get("RL_ST_HCCL_BASE_PORT", "62000"))
    env = dict(
        os.environ,
        ASCEND_RT_VISIBLE_DEVICES=",".join(map(str, devices)),
        HCCL_IF_BASE_PORT=str(hccl_port),
        HCCL_NPU_SOCKET_PORT_RANGE=f"{hccl_port}-{hccl_port + 99}",
    )
    env.pop("VLLM_PLUGINS", None)
    subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--local-addr=127.0.0.1",
                    f"--nproc-per-node={len(devices)}", str(runner), str(recipe), "--report", str(report)],
                   env=env, timeout=int(os.environ.get("RL_ST_TIMEOUT", "3600")), check=True)
    evidence = json.loads(report.read_text())
    assert evidence["passed"] and [row["step"] for row in evidence["checks"]] == [1, 2]
