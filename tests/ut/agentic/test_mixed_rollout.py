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
"""Exercise synchronous mixed groups without a GPU or external CLI."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from hyper_rl.agentic.codex.harness import CodexRuntime, build_codex_call_trajectories
from hyper_rl.agentic.core import program_adapter
from hyper_rl.algorithm.loss import GRPOAlgorithm, GRPOConfig
from hyper_rl.data.contracts import Message, PromptRecord
from hyper_rl.data.episodes import episode_rows
from hyper_rl.data.experience import ExperiencePreparer
from hyper_rl.rollout.manager import CodexRolloutManager, ProgramRolloutManager
from hyper_rl.rollout.mixed import build_mixed_manager
from hyper_rl.utils.monitoring.metrics import summarize_rollout


def _response(text, token, context):
    """Capture a single sampled action under a source-specific context."""
    return {"prompt_token_ids": context, "choices": [{
        "message": {"content": text}, "token_ids": [token], "finish_reason": "stop",
        "logprobs": {"content": [{"token_id": token, "logprob": -0.25}]},
    }]}


@pytest.fixture
def setup_mixed(monkeypatch):
    """Run real managers, factories, row builders and TP wire conversion with stubbed I/O."""
    engine = SimpleNamespace(inference_base_url="http://localhost", inference_model_name="test",
                             generation_policy_version=Mock(return_value=3),
                             synchronize_agent_payload=Mock(side_effect=lambda payload: payload))
    runtime = CodexRuntime(engine, {"max_concurrent_episodes_per_rank": 1})
    monkeypatch.setattr(runtime, "ensure_started", Mock())
    config = {"module_path": "examples.gsm8k.program", "max_turns": 2, "program_samples": 2,
              "max_concurrent_episodes_per_rank": 1}
    generation = dict(num_return_sequences=4, max_new_tokens=16, temperature=0.7, top_p=1.0, top_k=0,
                      pad_token_id=0, eos_token_id=2, seed=7)
    manager = build_mixed_manager(runtime, config, generation)
    prompt = PromptRecord("p", (Message("user", "2+2?"),), "4", {"input_ids": torch.tensor([99])})
    post = Mock(side_effect=[_response("#### 3", 11, [1]), _response("Check", 22, [2]),
                             _response("#### 4", 33, [3, 4])])
    monkeypatch.setattr(program_adapter, "request_gateway_json", post)

    def codex_episode(prompt, policy_version, sample_index, **_kwargs):
        async def run():
            assert post.call_count == 3
            record = {"ordinal": 0, "request": {"messages": []},
                      "response": _response("done", 44, [1, 2, 3])}
            return build_codex_call_trajectories(
                prompt=prompt, policy_version=policy_version, sample_index=sample_index,
                completion_records=[record], reward=100.0 + sample_index, reward_components={},
            )
        return SimpleNamespace(run=run)

    manager.codex.agent_runner.program_factory.program_type = codex_episode
    yield manager, prompt, config, generation
    manager.close()


def test_mixed_grpo(setup_mixed):
    """One prompt yields four episodes and five rows with independent reward scales."""
    manager, prompt, _, _ = setup_mixed
    batch = manager.generate([prompt], 3)
    rows = batch.trajectories
    assert batch.sequences.shape == (5, 4)
    assert batch.rewards.tolist() == [0, 1, 1, 102, 103]
    assert episode_rows(rows) == [[0], [1, 2], [3], [4]]
    assert [row.group_id for row in rows] == ["program:3:p"] * 3 + ["codex:3:p"] * 2
    assert {row.prompt_id for row in rows} == {"p"}
    assert len({row.trajectory_id for row in rows}) == 5
    assert batch.worker_policy_version == 3
    assert manager.codex.runtime.engine.synchronize_agent_payload.call_count == 2
    prepared = ExperiencePreparer(GRPOAlgorithm(GRPOConfig(kl_coef=0))).prepare(batch)
    actions = prepared.advantages[prepared.loss_action_mask]
    assert actions[0] < 0 < actions[1]
    torch.testing.assert_close(actions[[0, 1]], actions[[3, 4]])
    torch.testing.assert_close(actions[1], actions[2])
    assert not prepared.advantages[~prepared.loss_action_mask].any()


def test_failure_discards_first_source(setup_mixed):
    """Release both version bindings when the second source fails."""
    manager, prompt, _, _ = setup_mixed
    manager.codex.agent_runner.program_factory.program_type = Mock(side_effect=TimeoutError("CLI timeout"))
    with pytest.raises(RuntimeError, match="CLI timeout"):
        manager.generate([prompt], 3)
    for runtime in (manager.program.runtime, manager.codex.runtime):
        with pytest.raises(RuntimeError, match="not been established"):
            _ = runtime.episode_version


def test_version_drift_between_sources(setup_mixed):
    """A publication between phases prevents admission of the second source."""
    manager, prompt, _, _ = setup_mixed
    engine = manager.codex.runtime.engine
    engine.generation_policy_version.side_effect = [3, 3, 4]
    with pytest.raises(RuntimeError, match="requested policy version"):
        manager.generate([prompt], 3)
    assert engine.synchronize_agent_payload.call_count == 1


def test_single_candidate_evaluation(setup_mixed):
    """Keep evaluation independent from training group quotas."""
    manager, _, config, generation = setup_mixed
    generation["num_return_sequences"] = 1
    runtime = manager.codex.runtime
    assert isinstance(build_mixed_manager(runtime, config, generation), ProgramRolloutManager)
    config["evaluation_source"] = "codex"
    assert isinstance(build_mixed_manager(runtime, config, generation), CodexRolloutManager)


def test_incomplete_source_quota(setup_mixed):
    """Reject a one-candidate source before generation."""
    manager, _, config, generation = setup_mixed
    generation["num_return_sequences"] = 3
    with pytest.raises(ValueError, match="two candidates"):
        build_mixed_manager(manager.codex.runtime, config, generation)


def test_source_metrics(setup_mixed, monkeypatch):
    """Count multi-call episodes once and exclude replicated TP ranks."""
    manager, prompt, _, _ = setup_mixed
    batch = manager.generate([prompt], 3)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)

    def gather(output, value):
        output[:] = [value, None]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    metrics, _ = summarize_rollout(batch, {"sample_indices": ["p"]}, step=1, sample_limit=0)
    assert metrics["rollout/program/episodes"] == metrics["rollout/codex/episodes"] == 2
    assert metrics["rollout/program/calls"] == metrics["rollout/program/tokens"] == 3
    assert metrics["rollout/codex/calls"] == metrics["rollout/codex/tokens"] == 2
    assert metrics["reward/program/mean"] == 0.5
    assert metrics["reward/codex/mean"] == 102.5


def test_mixed_actor_gradient(setup_mixed):
    """At ratio one, only sampled actions from each source receive the GRPO gradient."""
    manager, prompt, _, _ = setup_mixed
    algorithm = GRPOAlgorithm(GRPOConfig(kl_coef=0))
    batch = ExperiencePreparer(algorithm).prepare(manager.generate([prompt], 3))
    current = batch.old_log_probs.detach().clone().requires_grad_()
    loss = algorithm.compute_actor_loss(current, batch.old_log_probs, None, batch.advantages, batch.loss_action_mask)
    loss.total_loss_sum.backward()
    assert loss.valid_token_count.item() == 5
    assert not current.grad[~batch.loss_action_mask].any()
    torch.testing.assert_close(current.grad, -batch.advantages)
    assert current.grad[batch.loss_action_mask].sign().tolist() == [1, -1, -1, 1, -1]
