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
"""End-to-end local branch rollouts through the real GRPO target and loss paths."""

import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock, Mock, patch

import pytest
import torch

from examples.gsm8k.agent import build_gsm8k_environment, compute_gsm8k_reward
from hyper_rl.agentic import AgentRunner, AgentSession, Observation
from hyper_rl.agentic.core.branches import check_branch_rows
from hyper_rl.agentic.envs.environment import ENVIRONMENTS
from hyper_rl.algorithm.loss import GRPOAlgorithm, GRPOConfig
from hyper_rl.data.contracts import Message, PromptRecord
from hyper_rl.data.experience import ExperiencePreparer
from hyper_rl.rollout.base import GenerationResult, GenerationSettings
from hyper_rl.rollout.manager import RolloutManager
from hyper_rl.utils.monitoring.metrics import _branch_counts
from tests.ut.agentic.test_session_snapshot import Counter, _action, _session


class ScriptedEngine:
    """Use one token per action. First sibling finishes immediately, second takes two turns."""

    policy_version = 7
    worker_version = 7

    def __init__(self, actions):
        self.requests = []
        self.actions = iter(actions)

    def generate(self, request):
        self.requests.append(request)
        tokens = torch.tensor(next(self.actions)).reshape(-1, 1)
        sequences = torch.cat([request.input_ids[:len(tokens)], tokens], dim=1)
        return GenerationResult(sequences, -tokens.float() / 10, 0.5, worker_policy_version=self.worker_version)

    @staticmethod
    def decode(tokens, **_kwargs):
        return str(tokens[0])


def _runner(actions=((4, 2), (9, 3)), count=2):
    engine = ScriptedEngine(actions)
    settings = GenerationSettings(1, 1.0, 1.0, 0, True, 0, 99, collect_log_probs=True, seed=42)
    return AgentRunner(engine, engine, "counter", count, 4, 32, settings, max_episode_tokens=128)


async def _snapshot():
    parent = _session()
    await parent.start()
    parent.record_worker_policy_version(7)
    await parent.apply(_action("2"))
    saved = await parent.snapshot()
    await parent.close()
    return saved


def _rollout(saved, runner, builder=Counter, snapshot_id="after:tool"):
    with patch.object(ENVIRONMENTS, "get", return_value=builder):
        return asyncio.run(runner.rollout_branches_async(saved, snapshot_id=snapshot_id, policy_version=7))


def test_complete_group_suffix_rewards_and_gradients():
    """Shared assistant turns condition both samples but contribute neither rewards nor direct gradients."""
    saved = asyncio.run(_snapshot())
    runner = _runner()
    owners = []

    def build(context):
        owners.append(Counter(context))
        return owners[-1]

    batch = _rollout(saved, runner, build)
    first, second = batch.trajectories
    assert first.group_id == second.group_id != saved.trajectory.group_id
    assert len({first.trajectory_id, second.trajectory_id, saved.trajectory.trajectory_id}) == 3
    assert [owner.context.sample_index for owner in owners] == [0, 1]
    assert all(owner.context.branch_group_id == first.group_id and owner.closed for owner in owners)
    assert [owner.calls for owner in owners] == [1, 2]
    assert [owner.count for owner in owners] == [6, 7]
    assert first.metadata["parent_trajectory_id"] == saved.trajectory.trajectory_id
    assert second.metadata["turn_rewards"] == (0.4, 0.7)
    assert second.metadata["tool_call_count"] == second.metadata["num_actions"] == 2
    assert second.reward_components == {"environment": 1.1}
    torch.testing.assert_close(batch.rewards, torch.tensor([0.6, 1.1]))
    assert batch.generation_seconds == 1.0
    assert batch.metadata["generated_action_tokens"] == 3
    assert saved.trajectory.action_mask.tolist() == [False, False, True, True, False]
    assert saved.trajectory.turns[1].trainable
    assert not first.turns[1].trainable
    assert first.turns[3].trainable
    assert first.metadata["prefix_tokens"] == 5
    torch.testing.assert_close(runner.engine.requests[0].input_ids, saved.trajectory.token_ids.expand(2, -1))
    assert batch.attention_mask[:, :5].all()
    assert batch.action_mask.nonzero().tolist() == [[0, 5], [1, 5], [1, 7]]
    torch.testing.assert_close(batch.rollout_log_probs[1, :7], torch.tensor([0., -0.1, -0.2, 0., -0.2, 0., -0.3]))

    algorithm = GRPOAlgorithm(GRPOConfig(kl_coef=0))
    prepared = ExperiencePreparer(algorithm).prepare(batch)
    mask = prepared.loss_action_mask
    current = prepared.old_log_probs.detach().clone().requires_grad_()
    loss = algorithm.compute_actor_loss(current, prepared.old_log_probs, None, prepared.advantages, mask)
    loss.total_loss_sum.backward()
    assert prepared.advantages[0, 4] < 0 < prepared.advantages[1, 4]
    assert torch.equal(current.grad.ne(0), mask)
    assert not current.grad[:, :4].any()


def test_reproducible_seeds_and_distinct_fork_points():
    """Changing the snapshot identifier separates groups and seeds even for the same parent."""
    saved = asyncio.run(_snapshot())
    samples = []
    for name in ("first", "first", "second"):
        runner = _runner()
        batch = _rollout(saved, runner, snapshot_id=name)
        seeds = [seed for request in runner.engine.requests for seed in request.row_seeds]
        assert len(set(seeds)) == 4
        samples.append((batch.trajectories[0].group_id, seeds))
    assert samples[0] == samples[1]
    assert samples[0][0] != samples[2][0]
    assert samples[0][1] != samples[2][1]


def test_one_branch_matches_replay_and_keeps_full_context():
    """A one-child diagnostic sees exactly the same history and remaining budget as ordinary replay."""
    async def run():
        saved = await _snapshot()
        replay = await AgentSession.from_snapshot(saved, Counter, policy_version=7)
        child = await AgentSession.restore_branch(saved, Counter, policy_version=7, group_id="local", index=0)
        assert child.turn_context.turn_index == replay.turn_context.turn_index == 1
        assert child.turn_context.cumulative_reward == replay.turn_context.cumulative_reward == 0.2
        assert child.remaining_token_budget == replay.remaining_token_budget == 123
        with pytest.raises(RuntimeError, match="Nested"):
            await child.snapshot()
        for session in (child, replay):
            await session.apply(_action("4"))
            await session.close()
        actual, expected = child.build(), replay.build()
        torch.testing.assert_close(actual.token_ids, expected.token_ids)
        torch.testing.assert_close(actual.rollout_log_probs, expected.rollout_log_probs)
        assert actual.reward == pytest.approx(expected.reward - saved.trajectory.reward)
        assert actual.reward == child.result().reward.value
        assert child.result().episode_id == actual.trajectory_id

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["restore", "step", "shared", "worker", "missing"])
def test_failure_rejects_whole_group_and_closes_owners(failure):
    """An incomplete or stale group must never reach the training batch."""
    saved = asyncio.run(_snapshot())
    runner = _runner()
    owners = []
    if failure == "worker":
        runner.engine.worker_version = 8
    if failure == "missing":
        runner.engine.actions = iter([(3,)])

    def build(context):
        if owners and failure == "shared":
            return owners[0]
        owner = Counter(context)
        if owners and failure in ("restore", "step"):
            setattr(owner, failure, AsyncMock(side_effect=RuntimeError("tool offline")))
        owners.append(owner)
        return owner

    with pytest.raises((ValueError, RuntimeError), match="independent|tool offline|worker policy|Generation sequences"):
        _rollout(saved, runner, build)
    assert owners and all(owner.closed for owner in owners)


def test_invalid_requests_fail_before_sampling():
    """Reject unsupported execution, stale state, changed limits and deferred scoring before generation."""
    saved = asyncio.run(_snapshot())
    runner = _runner()
    with pytest.raises(ValueError, match="snapshot_id"):
        _rollout(saved, runner, snapshot_id=" ")
    with pytest.raises(ValueError, match="budgets"):
        _rollout(replace(saved, max_episode_tokens=256), runner)
    with pytest.raises(ValueError, match="policy version"):
        _rollout(replace(saved, context=replace(saved.context, policy_version=8)), runner)
    runner.engine.policy_version = 8
    with pytest.raises(RuntimeError, match="published"):
        _rollout(saved, runner)
    runner.engine.policy_version = 7
    runner.engine.is_request_owner = False
    with pytest.raises(RuntimeError, match="owner"):
        _rollout(saved, runner)
    runner.engine.is_request_owner = True
    runner.environment_settings["defer_reward_model"] = True
    with pytest.raises(ValueError, match="incremental"):
        _rollout(saved, runner)
    assert not runner.engine.requests


def test_gsm8k_calculator_keeps_incorrect_candidate():
    """A real calculator call occurs once, and both answers enter the sibling group."""
    def encode(text, role, metadata):
        return Observation(text, torch.tensor([41]), {**metadata, "role": role})

    async def run():
        parent = _session(build_gsm8k_environment, encode)
        await parent.start()
        await parent.apply(_action('{"tool_calls":[{"name":"calculator","arguments":{"expression":"1+1"}}]}'))
        saved = await parent.snapshot()
        await parent.close()
        assert saved.trajectory.metadata["tool_success_count"] == 1
        engine = ScriptedEngine([(2, 3)])
        engine.decode = lambda ids, **_: '{"final_answer":"#### %s"}' % ids[0]
        runner = AgentRunner(engine, engine, "gsm8k_tools", 2, 4, 32, _runner().settings, max_episode_tokens=128)
        batch = await runner.rollout_branches_async(saved, snapshot_id="calculator", policy_version=7)
        assert batch.rewards.tolist() == [1.0, 0.0]
        assert all(row.done and row.metadata["tool_success_count"] == 0 for row in batch.trajectories)
        assert batch.action_mask.sum().item() == 2

    asyncio.run(run())


class _MathEngine(ScriptedEngine):
    """Exercise the real JSON parser, calculator and exact-match scorer with scripted token IDs."""

    def __call__(self, **_kwargs) -> dict[str, torch.Tensor]:
        """Use one token for each observation."""
        return {"input_ids": torch.tensor([[42]])}

    @staticmethod
    def decode(tokens: list[int], **_kwargs) -> str:
        """Token 4 calls the calculator, and 5 is an invalid action."""
        if tokens[0] == 4:
            return '{"tool_calls":[{"name":"calculator","arguments":{"expression":"1+1"}}]}'
        if tokens[0] == 5:
            return "malformed"
        return '{"calculation":"1+1","final_answer":"#### %s"}' % tokens[0]


def _math_manager(engine, *, branch=True, environment="gsm8k_draft"):
    return RolloutManager(
        engine=engine, tokenizer=engine, environment_name=environment, num_return_sequences=8 if branch else 1,
        max_turns=2, max_observation_tokens=32, max_new_tokens=1, temperature=1., top_k=0, top_p=1.,
        pad_token_id=0, eos_token_id=99, seed=42, collect_old_log_probs=True,
        max_episode_tokens=128, branch_after_turn=1 if branch else None,
    )


@pytest.mark.parametrize("parent", [2, 3, 4, 5])
def test_gsm8k_forks_drafts_tools_and_invalid_actions(parent: int) -> None:
    """Only final suffix answers are graded, including after an invalid parent action."""
    engine = _MathEngine([(parent,), (2, 3, 2, 3, 2, 3, 4, 5)])
    prompt = PromptRecord("q", (Message("user", "1+1?"),), "2")
    with patch("examples.gsm8k.agent.compute_gsm8k_reward", wraps=compute_gsm8k_reward) as score:
        batch = _math_manager(engine).generate([prompt], policy_version=7)
    assert score.call_count == 6
    assert batch.rewards.tolist() == pytest.approx([1, 0, 1, 0, 1, 0, 0, -0.05])
    assert batch.action_mask.sum(1).tolist() == [1] * 8 and not batch.action_mask[:, :3].any()
    rows = batch.trajectories
    assert len({row.group_id for row in rows}) == 1
    assert [row.reward_components["success"] for row in rows] == [1, 0, 1, 0, 1, 0, 0, 0]
    assert _branch_counts(list(rows)) == {
        "parent_count": 1, "prefix_action_tokens": 1, "prefix_tool_turns": int(parent == 4),
        "prefix_tool_calls": int(parent == 4), "prefix_interaction_errors": int(parent == 5),
        "suffix_tool_calls": 1, "mixed_success_groups": 1,
    }
    if parent in (2, 3):
        assert all(row.turns[2].metadata["draft"] for row in rows)
        assert all("calculation" in row.turns[2].content and "2" not in row.turns[2].content for row in rows)


def test_draft_feedback_is_blind_and_parser_variation_is_not_success() -> None:
    """Changing only the label must leave sibling inputs and the review text identical."""
    prompts = [PromptRecord("q", (Message("user", "1+1?"),), answer) for answer in ("2", "99")]
    engines = [_MathEngine([(2,), (2, 3, 2, 3, 2, 3, 2, 5)]) for _ in prompts]
    batches = [_math_manager(engine).generate([prompt], policy_version=7) for engine, prompt in zip(engines, prompts)]
    torch.testing.assert_close(engines[0].requests[1].input_ids, engines[1].requests[1].input_ids)
    assert len({row.turns[2].content for batch in batches for row in batch.trajectories}) == 1
    assert [_branch_counts(list(b.trajectories))["mixed_success_groups"] for b in batches] == [1, 0]
    assert batches[1].rewards.tolist() == pytest.approx([0] * 7 + [-0.05])


def test_gsm8k_draft_evaluation_keeps_the_original_terminal_rule() -> None:
    """Evaluation can finish immediately and the original training environment still rejects early answers."""
    prompt = PromptRecord("q", (Message("user", "1+1?"),), "2")
    engine = _MathEngine([(2,), (3,)])
    batch = _math_manager(engine, branch=False).generate([prompt], policy_version=7)
    row, = batch.trajectories
    assert row.done and row.reward == 1 and row.metadata["num_actions"] == 1
    assert not _branch_counts([row])
    with pytest.raises(RuntimeError, match="cannot branch"):
        _math_manager(_MathEngine([(2,)]), environment="gsm8k_tools").generate([prompt], policy_version=7)


def test_equal_rewards_and_remaining_turn_limit():
    """Only the three remaining calls are sampled, and tied branches yield zero advantage."""
    saved = asyncio.run(_snapshot())
    runner = _runner(actions=[(1, 1)] * 3)
    batch = _rollout(saved, runner)
    assert all(row.truncated and row.terminal_reason == "max_turns" for row in batch.trajectories)
    assert batch.action_mask.sum().item() == 6
    targets = ExperiencePreparer(GRPOAlgorithm(GRPOConfig(kl_coef=0))).prepare_targets(batch)
    assert not targets.advantages.any()


def test_publish_during_generation_rejects_group():
    """Changing the serving version while the last response is in flight invalidates even a complete group."""
    runner = _runner(actions=[(4, 5)])
    generate = runner.engine.generate

    def publish(request):
        result = generate(request)
        runner.engine.policy_version += 1
        return result

    runner.engine.generate = publish
    with pytest.raises(RuntimeError, match="published"):
        _rollout(asyncio.run(_snapshot()), runner)


def test_distributed_rejected_before_environment_setup():
    """A local snapshot must never start an unmatched collective on an owner rank."""
    build = Mock()
    with patch("hyper_rl.agentic.core.trajectory_runner.dist.is_initialized", return_value=True), \
            patch("hyper_rl.agentic.core.trajectory_runner.dist.get_world_size", return_value=2), \
            pytest.raises(RuntimeError, match="single-process"):
        _rollout(asyncio.run(_snapshot()), _runner(), build)
    build.assert_not_called()


def _training_manager(actions, *, after_turn=1, max_turns=3, budget=128):
    engine = ScriptedEngine(actions)
    return RolloutManager(
        engine=engine, tokenizer=engine, environment_name="counter", num_return_sequences=2,
        max_turns=max_turns, max_observation_tokens=32, max_new_tokens=1, temperature=1., top_k=0,
        top_p=1., pad_token_id=0, eos_token_id=99, seed=42, collect_old_log_probs=True,
        max_episode_tokens=budget, branch_after_turn=after_turn,
    )


def _prompts():
    return [PromptRecord(name, (Message("user", "count"),), "6") for name in ("a", "b")]


def test_automatic_fork_preserves_groups_and_prefix_cost():
    """Two parents generate once per turn before four independent suffixes in prompt order."""
    manager = _training_manager([(1, 2), (2, 2), (3, 5, 4, 2)], after_turn=2)
    owners = []

    def create(context):
        owners.append(Counter(context))
        return owners[-1]

    with patch.object(ENVIRONMENTS, "get", return_value=create):
        batch = manager.generate(_prompts(), policy_version=7)
    requests = manager.agent_runner.engine.requests
    assert [len(request.input_ids) for request in requests] == [2, 2, 4]
    assert len(set(requests[-1].row_seeds)) == 4
    assert [owner.calls for owner in owners] == [2, 2, 1, 1, 1, 1]
    assert all(owner.closed for owner in owners)
    assert batch.generation_seconds == 1.5
    assert batch.metadata["generated_action_tokens"] == 4
    assert [row.prompt_id for row in batch.trajectories] == ["a", "a", "b", "b"]
    first, second, third, fourth = batch.trajectories
    assert first.group_id == second.group_id != third.group_id == fourth.group_id
    assert batch.attention_mask[:, :6].all() and not batch.action_mask[:, :6].any()
    assert batch.action_mask[:, 6].all()
    torch.testing.assert_close(batch.rewards, torch.tensor([0.6, 0.8, 0.8, 0.6]))
    prepared = ExperiencePreparer(GRPOAlgorithm(GRPOConfig(kl_coef=0))).prepare(batch)
    assert not prepared.loss_action_mask[:, :5].any()
    assert prepared.advantages[:, 5].sign().tolist() == [-1, 1, 1, -1]


@pytest.mark.parametrize("after_turn,budget,action", [(1, 128, 6), (2, 128, 6), (1, 4, 2)])
def test_automatic_fork_rejects_whole_batch_on_inactive_parent(after_turn, budget, action):
    """No standard trajectories or partial groups may escape when one parent finishes early."""
    manager = _training_manager([(1, action)], after_turn=after_turn, budget=budget)
    owners = []

    def create(context):
        owners.append(Counter(context))
        return owners[-1]

    with patch.object(ENVIRONMENTS, "get", return_value=create), pytest.raises(RuntimeError, match="Parent"):
        manager.generate(_prompts(), policy_version=7)
    assert len(manager.agent_runner.engine.requests) == 1
    assert len(owners) == 2 and all(owner.closed for owner in owners)


def test_automatic_fork_rejects_environment_reuse_across_groups():
    """A failed restore in the second group must release both parents and all registered siblings."""
    manager = _training_manager([(1, 2)])
    owners = []

    def create(context):
        if len(owners) == 4:
            return owners[2]
        owners.append(Counter(context))
        return owners[-1]

    with patch.object(ENVIRONMENTS, "get", return_value=create), pytest.raises(ValueError, match="independent"):
        manager.generate(_prompts(), policy_version=7)
    assert len(owners) == 4 and all(owner.closed for owner in owners)


def test_automatic_fork_rejects_missing_prefix_version_and_duplicate_ids():
    """A parent must be unambiguously identified and generated by the published worker."""
    manager = _training_manager([(1, 2)])
    manager.agent_runner.engine.worker_version = None
    with patch.object(ENVIRONMENTS, "get", return_value=Counter):
        with pytest.raises(ValueError, match="unique prompt"):
            manager.generate(_prompts() * 2, policy_version=7)
        with pytest.raises(RuntimeError, match="worker policy version"):
            manager.generate(_prompts(), policy_version=7)
    assert len(manager.agent_runner.engine.requests) == 1


def test_parent_close_failure_cleans_restored_siblings():
    """Even a cleanup error after restoration must reject the batch before suffix generation."""
    manager = _training_manager([(1, 2)])
    owners = []

    class BrokenClose(Counter):
        """Report a failed parent shutdown after releasing its local state."""

        async def close(self):
            await super().close()
            if self.context.branch_group_id is None:
                raise RuntimeError("parent shutdown failed")

    def create(context):
        owners.append(BrokenClose(context))
        return owners[-1]

    with patch.object(ENVIRONMENTS, "get", return_value=create), pytest.raises(RuntimeError, match="parent shutdown"):
        manager.generate(_prompts(), policy_version=7)
    assert len(owners) == 6 and all(owner.closed for owner in owners)
    assert len(manager.agent_runner.engine.requests) == 1


def test_cancelled_restore_closes_parents_and_partial_group() -> None:
    """A cancelled second restore must release the first sibling before propagating cancellation."""
    manager = _training_manager([(1, 2)])
    owners = []

    class CancelRestore(Counter):
        """Cancel after one sibling has been registered."""

        async def restore(self, state: bytes) -> None:
            if self.context.sample_index == 1:
                raise asyncio.CancelledError()
            await super().restore(state)

    def create(context):
        owners.append(CancelRestore(context))
        return owners[-1]

    with patch.object(ENVIRONMENTS, "get", return_value=create), pytest.raises(asyncio.CancelledError):
        asyncio.run(manager.agent_runner.rollout_from_turn_async(_prompts(), policy_version=7, after_turn=1))
    assert len(owners) == 4 and all(owner.closed for owner in owners)


def test_replica_uses_replayed_prefix_without_environment() -> None:
    """A peer can condition on the owner's tokens without gaining a snapshot or tool access."""
    async def run():
        parent = _session()
        replica = _session(builder=lambda _: None)
        await replica.start(await parent.start())
        replica.record_worker_policy_version(7)
        await replica.apply(_action("2"), await parent.apply(_action("2")))
        with pytest.raises(RuntimeError, match="replayed parent"):
            parent.fork_replica("group", 0)
        child = replica.fork_replica("group", 1)
        assert child.environment is None and child.turn_context.cumulative_reward == 0.2
        assert child.remaining_token_budget == parent.remaining_token_budget
        with pytest.raises(RuntimeError, match="replayed parent"):
            child.fork_replica("nested", 0)
        await child.apply(_action("4"), await parent.apply(_action("4")))
        row = child.build()
        assert row.group_id == "group" and row.reward == pytest.approx(0.6)
        assert row.action_mask.sum() == 2 and not row.action_mask[:5].any()
        assert replica.turn_count == 1
        for session in (child, replica, parent):
            await session.close()

    asyncio.run(run())


def test_branch_groups_reject_partial_reordered_stale_or_merged_rows() -> None:
    """Validate local grouping after distributed generation and before experience preparation."""
    manager = _training_manager([(1, 2), (5, 6, 4, 5)])
    prompts = _prompts()
    with patch.object(ENVIRONMENTS, "get", return_value=Counter):
        rows = manager.generate(prompts, policy_version=7).trajectories
    first, second, third, fourth = rows
    merged = [replace(row, group_id=first.group_id) for row in rows]
    stale = replace(first, policy_version=6, worker_policy_version=6)
    for invalid in (rows[:-1], [second, first, third, fourth], [stale, second, third, fourth], merged):
        with pytest.raises(RuntimeError, match="branch"):
            check_branch_rows(invalid, prompts, 2, 7)
