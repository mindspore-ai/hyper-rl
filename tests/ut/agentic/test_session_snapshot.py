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
"""Replay and isolation checks for in-process white-box snapshots."""

import asyncio
from dataclasses import replace
import json
import random
from unittest.mock import AsyncMock, Mock

import pytest
import torch

from examples.gsm8k.agent import build_gsm8k_environment
from hyper_rl.agentic import Action, AgentSession, EpisodeContext, Observation, Transition
from hyper_rl.agentic.core.chat_template import TokenizerChatTemplateEncoder
from hyper_rl.data.contracts import Message, PromptRecord


class Counter:
    """A reversible tool with private state that must never be reconstructed by replay."""

    snapshot_version = "counter-v1"

    def __init__(self, context):
        self.context = context
        self.count = 0
        self.closed = False
        self.calls = 0

    async def reset(self, context):
        """Initialize an empty counter."""
        assert context is self.context
        self.count = 0
        return Observation("start", torch.tensor([10, 11]))

    async def step(self, action, context):
        """Return deterministic feedback that depends on the previous state."""
        assert context.episode is self.context
        self.calls += 1
        self.count += int(action.content)
        return Transition(Observation(str(self.count), torch.tensor([self.count])), self.count / 10,
                          self.count >= 6, info={"tool_call_count": 1, "trace": [self.count]})

    async def snapshot(self):
        """Encode the counter state without process handles."""
        return bytes([self.count])

    async def restore(self, state):
        """Reject malformed local state."""
        self.count, = state

    async def close(self):
        """Record cleanup for failed restoration tests."""
        self.closed = True


def _session(builder=Counter, encoder=None):
    prompt = PromptRecord("p", (Message("user", "1 + 1"),), "2", {"input_ids": torch.tensor([1, 2])})
    context = EpisodeContext(prompt, 7, 2, 4, settings={"nested": []}, observation_encoder=encoder)
    return AgentSession(prompt, builder(context), 7, 2, 4, max_episode_tokens=128,
                        max_observation_tokens=32, episode_context=context)


def _action(text):
    return Action(text, torch.tensor([12, 13]), torch.tensor([-0.1, -0.2]))


def test_replay_and_isolation():
    """The parent can advance and close before two independent restores."""

    async def run():
        owner = _session()
        await owner.start()
        owner.record_worker_policy_version(7)
        await owner.apply(_action("2"))
        saved = await owner.snapshot()
        await owner.apply(_action("4"))
        await owner.close()
        expected = owner.build()
        first = await AgentSession.from_snapshot(saved, Counter, policy_version=7)
        second = await AgentSession.from_snapshot(saved, Counter, policy_version=7)
        assert first.environment.calls == second.environment.calls == 0
        assert first.turn_context.turn_index == 1 and first.turn_context.cumulative_reward == 0.2
        assert first.remaining_token_budget == 123
        first.episode_context.settings["nested"].append(3)
        first.turn_infos[0]["trace"].append(99)
        first.prompt.metadata["input_ids"][0] = 99
        assert second.episode_context.settings["nested"] == []
        assert second.turn_infos[0]["trace"] == [2]
        assert second.prompt.metadata["input_ids"].tolist() == [1, 2]
        await first.apply(_action("1"))
        assert first.environment.count == 3 and second.environment.count == 2
        await second.apply(_action("4"))
        actual = second.build()
        for field in ("token_ids", "attention_mask", "action_mask", "rollout_log_probs"):
            assert torch.equal(getattr(expected, field), getattr(actual, field))
        assert actual.metadata == expected.metadata
        assert actual.turns == expected.turns
        assert actual.reward_components == expected.reward_components
        assert actual.worker_policy_version == 7 and actual.done
        assert actual.terminal_reason == expected.terminal_reason
        assert second.environment.calls == 1
        await first.close()
        await second.close()

    asyncio.run(run())


def test_schema_policy_and_cleanup():
    """Policy mismatch stops before allocation, malformed state closes the fresh environment."""

    async def run():
        owner = _session()
        await owner.start()
        saved = await owner.snapshot()
        factory = Mock(side_effect=Counter)
        with pytest.raises(ValueError, match="policy version"):
            await AgentSession.from_snapshot(saved, factory, policy_version=8)
        factory.assert_not_called()
        for invalid in (replace(saved, environment_version="v2"), replace(saved, environment_state=b"")):
            fresh = Counter(saved.context)
            with pytest.raises(ValueError):
                await AgentSession.from_snapshot(invalid, lambda _: fresh, policy_version=7)
            assert fresh.closed and not owner.environment.closed
        restored = await AgentSession.from_snapshot(saved, Counter, policy_version=7)
        await restored.apply(_action("1"))
        assert restored.build().rollout_log_probs.tolist() == pytest.approx([0., -0.1, -0.2, 0.])
        await restored.close()
        await owner.close()

    asyncio.run(run())


def test_unsafe_boundaries():
    """Only an active, settled, explicitly supported owner can provide a checkpoint."""

    async def run():
        owner = _session()
        with pytest.raises(RuntimeError, match="decision boundary"):
            await owner.snapshot()
        await owner.start()
        owner.environment.snapshot_version = ""
        with pytest.raises(TypeError, match="snapshot_version"):
            await owner.snapshot()
        owner.environment.snapshot_version = "counter-v1"
        owner.environment.snapshot = AsyncMock(return_value={"state": 1})
        with pytest.raises(TypeError, match="bytes"):
            await owner.snapshot()
        await owner.apply(_action("6"))
        with pytest.raises(RuntimeError, match="decision boundary"):
            await owner.snapshot()
        await owner.close()
        replica = _session()
        await replica.start(Observation("replayed", torch.tensor([1])))
        with pytest.raises(RuntimeError, match="decision boundary"):
            await replica.snapshot()
        await replica.close()

    asyncio.run(run())


def test_inflight_capture_and_cancellation():
    """Cancellation clears the capture guard without advancing the environment."""

    async def run():
        owner = _session()
        await owner.start()
        entered = asyncio.Event()

        async def capture():
            entered.set()
            await asyncio.Event().wait()

        owner.environment.snapshot = capture
        task = asyncio.create_task(owner.snapshot())
        await entered.wait()
        with pytest.raises(RuntimeError, match="decision boundary"):
            await owner.apply(_action("2"))
        with pytest.raises(RuntimeError, match="decision boundary"):
            await owner.snapshot()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await owner.apply(_action("2"))
        assert owner.environment.calls == 1
        await owner.close()

    asyncio.run(run())


def test_inflight_tool():
    """A model action is not a checkpoint until its tool result has arrived."""

    async def run():
        owner = _session()
        await owner.start()
        entered = asyncio.Event()
        release = asyncio.Event()
        step = owner.environment.step

        async def delayed(action, context):
            entered.set()
            await release.wait()
            return await step(action, context)

        owner.environment.step = delayed
        task = asyncio.create_task(owner.apply(_action("2")))
        await entered.wait()
        with pytest.raises(RuntimeError, match="decision boundary"):
            await owner.snapshot()
        release.set()
        await task
        assert (await owner.snapshot()).environment_state == bytes([2])
        await owner.close()

    asyncio.run(run())


def test_gsm8k_native_chat_history():
    """Restore calculator and template state without re-tokenizing previous sampled actions."""

    class Tokenizer:
        """A template whose incremental suffix depends on the newly appended observation."""

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["enable_thinking"] is False
            return {"input_ids": [1] + [sum(map(ord, item["content"])) for item in messages] + [40]}

    async def run():
        encoder = TokenizerChatTemplateEncoder(Tokenizer(), chat_template_kwargs={"enable_thinking": False})
        owner = _session(build_gsm8k_environment, encoder)
        await owner.start()
        tool = _action('{"tool_calls":[{"name":"calculator","arguments":{"expression":"1+1"}}]}')
        await owner.apply(tool)
        await owner.apply(_action("not json"))
        assert owner.reward == -0.05 and owner.reward_components["success"] == 0
        saved = await owner.snapshot()
        restored = await AgentSession.from_snapshot(saved, build_gsm8k_environment, policy_version=7)
        assert restored.episode_context.observation_encoder is not encoder
        assert restored.episode_context.observation_encoder.tokenizer is encoder.tokenizer
        for session in (owner, restored):
            await session.apply(tool)
            await session.apply(_action('{"final_answer":"#### 2"}'))
            assert session.reward == 0.95 and session.metadata["tool_success_count"] == 2
            assert session.reward_components["success"] == 1
            await session.close()
        assert torch.equal(owner.token_ids, restored.token_ids)
        assert owner.build().metadata == restored.build().metadata

    asyncio.run(run())


def test_reject_shared_live_environment():
    """An erroneous factory must never reset or close the original owner's tool state."""

    async def run():
        owner = _session()
        await owner.start()
        saved = await owner.snapshot()
        await owner.apply(_action("3"))
        with pytest.raises(ValueError, match="fresh environment"):
            await AgentSession.from_snapshot(saved, lambda _: owner.environment, policy_version=7)
        assert owner.environment.count == 3 and not owner.environment.closed
        await owner.close()
        with pytest.raises(RuntimeError, match="decision boundary"):
            await owner.snapshot()

    asyncio.run(run())


def test_failed_tool_cannot_supply_snapshot():
    """An action with no trustworthy result cannot become a resumable boundary."""

    async def run():
        owner = _session()
        await owner.start()
        owner.environment.step = AsyncMock(side_effect=TimeoutError("unknown outcome"))
        with pytest.raises(TimeoutError):
            await owner.apply(_action("2"))
        with pytest.raises(RuntimeError, match="decision boundary"):
            await owner.snapshot()
        await owner.close()

    asyncio.run(run())


def test_environment_random_stream_is_restored_locally():
    """One branch consuming extra randomness must not move another branch's stream."""

    class Dice(Counter):
        """Keep randomness on the environment rather than the global model RNG."""

        snapshot_version = "dice-v1"

        def __init__(self, context):
            super().__init__(context)
            self.rng = random.Random(17)

        async def step(self, action, context):
            """Draw independently on each step."""
            transition = await super().step(action, context)
            value = self.rng.randrange(1, 10000)
            return replace(transition, observation=Observation(str(value), torch.tensor([value])))

        async def snapshot(self):
            """Capture both task and random state."""
            return json.dumps([self.count, self.rng.getstate()]).encode()

        async def restore(self, state):
            """Restore the exact next draw without replaying previous steps."""
            self.count, (version, stream, gaussian) = json.loads(state)
            self.rng.setstate((version, tuple(stream), gaussian))

    async def run():
        owner = _session(Dice)
        await owner.start()
        await owner.apply(_action("1"))
        saved = await owner.snapshot()
        expected = await owner.apply(_action("2"))
        await owner.apply(_action("1"))
        replay = await AgentSession.from_snapshot(saved, Dice, policy_version=7)
        actual = await replay.apply(_action("2"))
        assert actual.observation.content == expected.observation.content
        assert actual.reward == expected.reward and actual.done == expected.done
        assert replay.environment.calls == 1
        await owner.close()
        await replay.close()

    asyncio.run(run())
