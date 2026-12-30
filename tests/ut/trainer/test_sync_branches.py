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
"""Training-only branch admission and evaluator isolation through the production builder."""
# pylint: disable=protected-access

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyper_rl.agentic.envs.environment import ENVIRONMENTS
from hyper_rl.algorithm import build_algorithm
from hyper_rl.config.limits import resolve_vllm_automatic_limits
from hyper_rl.config.loader import load_config
from hyper_rl.config.validate import validate_async_config, validate_colocate_async_config, validate_config
from hyper_rl.data.contracts import Message, PromptRecord
from hyper_rl.trainer import build as builder
from tests.ut.agentic.test_branches import ScriptedEngine
from tests.ut.agentic.test_session_snapshot import Counter
from tests.ut.trainer.test_config_runtime import _complete_config


@pytest.fixture(name="recipe")
def _recipe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Make a validated two-turn configuration with one trainer process."""
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: SimpleNamespace(type="npu"))
    monkeypatch.setitem(ENVIRONMENTS._items, "ut-config-environment", Counter)
    config = _complete_config(tmp_path)
    config["agentic"].update(max_turns=2, interaction_mode="multi_turn", max_observation_tokens=8,
                             branch_after_turn=1)
    config = resolve_vllm_automatic_limits(config)
    validate_config(config, build_algorithm(config["algorithm"]))
    return config


def test_optional_branch_override(tmp_path: Path) -> None:
    """An existing multi-turn recipe can opt in from the strict CLI without allowing misspelled keys."""
    path = tmp_path / "recipe.yaml"
    path.write_text("agentic: {max_turns: 3}", encoding="utf-8")
    assert "branch_after_turn" not in load_config(str(path), [])["agentic"]
    assert load_config(str(path), ["--agentic.branch_after_turn=2"])["agentic"]["branch_after_turn"] == 2
    with pytest.raises(ValueError, match="Unknown configuration"):
        load_config(str(path), ["--agentic.branch_after_turns=2"])


@pytest.mark.parametrize("turn", [0, -1, True, 1.5, "1", 2, 3])
def test_reject_invalid_turn(recipe: dict, turn: object) -> None:
    """There must be an integer number of parent actions and room for a suffix."""
    recipe["agentic"]["branch_after_turn"] = turn
    with pytest.raises(ValueError, match="branch_after_turn"):
        validate_config(recipe, build_algorithm(recipe["algorithm"]))


@pytest.mark.parametrize("validate", [validate_async_config, validate_colocate_async_config])
def test_reject_async(recipe: dict, validate) -> None:
    """Neither asynchronous entry may silently ignore a requested branch."""
    with pytest.raises(ValueError, match="requires synchronous"):
        validate(recipe)


@pytest.mark.parametrize("case,reason", [
    ("reward_model", "incremental"), ("codex", "internal GRPO"),
    ("one_candidate", "at least two"), ("ppo", "internal GRPO"),
])
def test_reject_unsupported_training(recipe: dict, case: str, reason: str) -> None:
    """Fail before model construction for unsupported runners, sizes and objectives."""
    if case == "reward_model":
        recipe["reward_model"] = {}
    elif case == "codex":
        recipe["agentic"]["runner"] = case
    elif case == "one_candidate":
        recipe["rollout"]["num_return_sequences"] = 1
    else:
        recipe["algorithm"]["name"] = case
    with pytest.raises(ValueError, match=reason):
        validate_config(recipe, build_algorithm(recipe["algorithm"]))


@pytest.mark.parametrize("tp", [1, 2])
def test_eight_card_branch_admission(recipe: dict, monkeypatch: pytest.MonkeyPatch, tp: int) -> None:
    """A logical request may have multiple trainer peers independent of inference TP."""
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", ",".join(map(str, range(8))))
    recipe["train"]["accelerator"].update(dp_shard=8 // tp, tp=tp)
    vllm = recipe["rollout"]["vllm"]
    vllm.pop("visible_devices")
    vllm.update(deployment="colocated", tensor_parallel_size=2, data_parallel_size=4)
    validate_config(recipe, build_algorithm(recipe["algorithm"]))
    recipe["train"]["accelerator"].update(cp=2, dp_shard=4 // tp)
    with pytest.raises(ValueError, match="invalid topology"):
        validate_config(recipe, build_algorithm(recipe["algorithm"]))


def test_builder_keeps_evaluation_on_full_episodes(recipe: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    """Training forks once while evaluation samples and scores one full trajectory."""
    trainer = object.__new__(builder._TrainerBuilder)
    trainer.resolved_config = recipe
    trainer.algorithm = build_algorithm(recipe["algorithm"])
    trainer.model_registration = trainer.model = object()
    engine = ScriptedEngine([(2,), (4, 5), (2,), (4,)])
    engine.pad_token_id, engine.eos_token_id = 0, 99
    trainer.tokenizer = engine
    trainer.parallel_dims = SimpleNamespace(tp_size=1, cp_size=1, dp_size=1, tp_rank=0, cp_rank=0, dp_rank=0)
    trainer._evaluation_enabled = True
    trainer.test_dataset = [object()]
    trainer.collate_fn = object()
    trainer.device = torch.device("cpu")
    monkeypatch.setattr(builder, "build_rollout_engine", lambda *_args: engine)
    trainer._build_rollout_runtime()
    prompts = [PromptRecord("p", (Message("user", "count"),), "6")]
    train = trainer.rollout_manager.generate(prompts, policy_version=7)
    evaluation = trainer.evaluator.rollout_manager.generate(prompts, policy_version=7)
    assert recipe["agentic"]["branch_after_turn"] == 1
    assert [len(request.input_ids) for request in engine.requests] == [1, 2, 1, 1]
    assert [row.metadata["prefix_tokens"] for row in train.trajectories] == [4, 4]
    assert "prefix_tokens" not in evaluation.trajectories[0].metadata
    assert train.action_mask.sum(1).tolist() == [1, 1]
    assert evaluation.action_mask.sum(1).tolist() == [2]
    torch.testing.assert_close(train.rewards, torch.tensor([0.6, 0.7]))
    torch.testing.assert_close(evaluation.rewards, torch.tensor([0.8]))
