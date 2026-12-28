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
"""CPU integration of Python workflows, captured model calls and GRPO."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from hyper_rl.agentic.core import program_adapter
from hyper_rl.algorithm.loss import GRPOAlgorithm, GRPOConfig
from hyper_rl.data.contracts import Message, PromptRecord
from hyper_rl.data.episodes import episode_rows
from hyper_rl.data.experience import ExperiencePreparer
from hyper_rl.rollout.manager import ProgramRolloutManager


def _response(text, token):
    """Return sampled evidence independent of the prompt's dataset encoding."""
    return {"prompt_token_ids": [1, token - 1], "choices": [{
        "message": {"content": text}, "token_ids": [token], "finish_reason": "stop",
        "logprobs": {"content": [{"token_id": token, "logprob": -0.25}]},
    }]}


@pytest.fixture
def episode(monkeypatch):
    """Use serial admission for a deterministic variable-length group."""
    engine = SimpleNamespace(inference_base_url="http://localhost", inference_model_name="test",
                             generation_policy_version=Mock(return_value=3))
    runtime = program_adapter.ProgramRuntime(engine, {
        "module_path": "examples.gsm8k.program", "max_turns": 2, "max_concurrent_episodes_per_rank": 1,
    })
    manager = ProgramRolloutManager(runtime, num_return_sequences=2, max_new_tokens=16,
                                    temperature=0.7, top_p=1.0, top_k=0, pad_token_id=0, eos_token_id=2, seed=7)
    prompt = PromptRecord("p", (Message("user", "2+2?"),), "4", {"input_ids": torch.tensor([99])})
    post = Mock(side_effect=[_response("#### 3", 11), _response("Check", 22), _response("#### 4", 33)])
    monkeypatch.setattr(program_adapter, "request_gateway_json", post)
    yield manager, prompt, post
    manager.close()


def test_per_call_context_and_episode_advantages(episode):
    """Normalize two rewards, then broadcast to three sampled actions."""
    manager, prompt, post = episode
    batch = manager.generate([prompt], 3)
    assert episode_rows(batch.trajectories) == [[0], [1, 2]]
    assert batch.sequences.tolist() == [[1, 10, 11], [1, 21, 22], [1, 32, 33]]
    assert batch.action_mask.tolist() == [[False, False, True]] * 3
    assert batch.old_log_probs.tolist() == [[0, -0.25]] * 3
    assert batch.rewards.tolist() == [0, 1, 1]
    requests = [call.args[3] for call in post.call_args_list]
    assert [len(item["messages"]) for item in requests] == [1, 1, 3]
    assert all(item["return_token_ids"] and item["logprobs"] for item in requests)
    assert len({item["seed"] for item in requests}) == 3
    assert all(row.worker_policy_version == 3 for row in batch.trajectories)
    prepared = ExperiencePreparer(GRPOAlgorithm(GRPOConfig(kl_coef=0))).prepare(batch)
    advantages = prepared.advantages[prepared.loss_action_mask]
    assert advantages[0] < 0
    torch.testing.assert_close(advantages[1:], -advantages[0].expand(2))
    assert not prepared.advantages[~prepared.loss_action_mask].any()


def test_budget_and_recovery(episode):
    """Stop before issuing a third request and release the bound version."""
    manager, prompt, post = episode
    manager.runtime.config["max_turns"] = 1
    with pytest.raises(RuntimeError, match="max_turns"):
        manager.generate([prompt], 3)
    assert post.call_count == 2
    with pytest.raises(RuntimeError, match="not been established"):
        _ = manager.runtime.episode_version


def test_version_drift(episode):
    """Never return a batch crossing a publication boundary."""
    manager, prompt, _ = episode
    manager.runtime.engine.generation_policy_version.side_effect = [3, 4]
    with pytest.raises(RuntimeError, match="policy version changed"):
        manager.generate([prompt], 3)


def test_reject_invalid_evidence(episode):
    """Reject misaligned sampled token probabilities."""
    manager, prompt, post = episode
    response = _response("#### 4", 10)
    response["choices"][0]["logprobs"]["content"][0]["token_id"] = 42
    post.side_effect = [response, response]
    with pytest.raises(RuntimeError, match="token ID"):
        manager.generate([prompt], 3)


def test_program_module_contract():
    """Fail before allocation if the module lacks the expected callbacks."""
    with pytest.raises(ValueError, match="async run"):
        program_adapter.load_program("examples.gsm8k.agent")


def test_failed_request_cannot_be_graded(episode, monkeypatch):
    """A caught transport error must invalidate already captured partial evidence."""
    manager, prompt, post = episode

    async def recover(ctx):
        answer = await ctx.generate(ctx.messages)
        try:
            await ctx.generate(ctx.messages)
        except TimeoutError:
            return answer
        raise AssertionError("Second call must fail")

    grade = Mock(return_value=1)
    monkeypatch.setattr(manager.runtime.module, "run", recover)
    monkeypatch.setattr(manager.runtime.module, "grade", grade)
    post.side_effect = [_response("#### 4", 11), TimeoutError()]
    with pytest.raises(RuntimeError, match="failed generation"):
        manager.generate([prompt], 3)
    grade.assert_not_called()


def test_nonfinite_grade(episode, monkeypatch):
    """Fail the group when a user-supplied grader returns NaN."""
    manager, prompt, _ = episode
    monkeypatch.setattr(manager.runtime.module, "grade", Mock(return_value=float("nan")))
    with pytest.raises(RuntimeError, match="reward must be finite"):
        manager.generate([prompt], 3)
