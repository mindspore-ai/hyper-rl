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
"""Eight Gloo ranks exercise complete local groups and flattened TP/CP request ownership."""
from __future__ import annotations

from datetime import timedelta
from typing import Any
from unittest.mock import patch

import torch
import torch.distributed as dist

from hyper_rl.agentic import ENVIRONMENTS, Action, Transition, TurnContext
from hyper_rl.algorithm.loss import GRPOAlgorithm, GRPOConfig
from hyper_rl.data.contracts import Message, PromptRecord
from hyper_rl.data.experience import ExperiencePreparer
from hyper_rl.rollout.base import GenerationRequest, GenerationResult
from hyper_rl.rollout.manager import RolloutManager
from tests.st._branch_environment import TokenProbe


class ReplayEngine:
    """Send one deterministic generation per logical prompt through a real TP/CP group."""

    policy_version = 7

    def __init__(self, width: int, failure: str | None) -> None:
        """Select the first peer of each flattened request group."""
        self.rank = dist.get_rank()
        self.owner = self.rank // width * width
        self.is_request_owner = self.rank == self.owner
        self.dp_rank = self.rank // width
        self.failure = failure
        self.calls = 0
        self.group = None
        if width > 1:
            for first in range(0, dist.get_world_size(), width):
                group = dist.new_group(list(range(first, first + width)))
                if first == self.owner:
                    self.group = group

    def synchronize_agent_payload(self, payload: Any) -> Any:
        """Only the request owner may supply a result."""
        if self.group is None:
            return payload
        values = [payload]
        dist.broadcast_object_list(values, src=self.owner, group=self.group)
        return values[0]

    def generate(self, request: GenerationRequest) -> GenerationResult:
        """Let even data ranks finish one turn before odd ranks."""
        self.calls += 1
        rows = len(request.input_ids)
        tokens = None
        if self.is_request_owner:
            tokens = (torch.arange(rows)[:, None] + self.calls + self.dp_rank) % 11 + 2
        tokens = self.synchronize_agent_payload(tokens)
        version = 6 if self.failure == "version" and self.rank == 7 and self.calls == 2 else 7
        return GenerationResult(torch.cat([request.input_ids, tokens], 1), -tokens.float() / 10,
                                0.5, worker_policy_version=version)

    def __call__(self, **_kwargs: Any) -> dict[str, torch.Tensor]:
        """Return one observation token."""
        return {"input_ids": torch.tensor([[19]])}

    @staticmethod
    def decode(token_ids: list[int], **_kwargs: Any) -> str:
        """Expose sampled action identity."""
        return str(token_ids[0])


def _sample(width, failure=None):
    engine = ReplayEngine(width, failure)
    owners = []

    class Environment(TokenProbe):
        """Inject a failure only on the first data rank or vary suffix length."""

        async def restore(self, state: bytes) -> None:
            """Fail only after registering the first sibling."""
            if failure == "restore" and engine.rank == 0 and self.context.sample_index == 1:
                raise RuntimeError("restore failed")
            await super().restore(state)

        async def step(self, action: Action, context: TurnContext) -> Transition:
            """Vary the suffix length or end one parent before the fork."""
            if context.turn_index == 1 and engine.dp_rank % 2 and self.context.sample_index == 1:
                return Transition(context.episode.encode_observation("continue"), 0., False)
            result = await super().step(action, context)
            if failure == "early" and engine.rank == 0:
                return Transition(result.observation, 0., True)
            return result

        async def close(self) -> None:
            """Account for every environment exactly once."""
            assert self in owners
            owners.remove(self)
            await super().close()

    def create(context):
        assert engine.is_request_owner
        owners.append(Environment(context))
        return owners[-1]

    manager = RolloutManager(
        engine, engine, "branch_token_probe", 2, 3, 8, 1, 1., 1., 0, 0, 99,
        seed=42, collect_old_log_probs=True, branch_after_turn=2 if failure == "schedule" and engine.rank == 7 else 1,
    )
    dp_rank = 0 if failure == "duplicate" else engine.dp_rank
    prompts = [PromptRecord(f"{dp_rank}-{i}", (Message("user", "probe"),), "",
                            {"input_ids": torch.tensor([1, i + 2])}) for i in range(2)]
    with patch.object(ENVIRONMENTS, "get", return_value=create):
        try:
            batch = manager.generate(prompts, 7)
        finally:
            assert not owners, "Every opened environment must close even on failure"
    assert engine.calls == 3 and batch.worker_policy_version == 7
    assert not batch.action_mask[:, :4].any() and batch.action_mask[:, 4].all()
    assert batch.rewards.max() <= 1
    return batch


def _compare_gradient(batch, tp, cp):
    """Compare the distributed token-mean gradient to a concatenated, owner-only reference."""
    rank = dist.get_rank()
    algorithm = GRPOAlgorithm(GRPOConfig(kl_coef=0))
    prepared = ExperiencePreparer(algorithm).prepare(batch)
    mask = prepared.loss_action_mask
    weights = prepared.sequences[:, 1:].float() / 10
    evidence = (prepared.sequences.tolist(), mask.tolist(), prepared.rewards.tolist(),
                prepared.old_log_probs.tolist(), tuple(row.group_id for row in batch.trajectories))
    records = [None] * dist.get_world_size()
    dist.all_gather_object(records, evidence)
    width = tp * cp
    owners = records[::width]
    assert all(item == owners[i // width] for i, item in enumerate(records))
    assert len({key for item in owners for key in item[-1]}) == len(owners) * 2
    parameter = torch.tensor(0., requires_grad=True)
    current = prepared.old_log_probs + parameter * weights
    current.retain_grad()
    shard = torch.tensor_split(torch.arange(mask.size(1)), cp)[rank // tp % cp]
    selected = torch.zeros_like(mask)
    if rank % tp == 0:
        selected[:, shard] = mask[:, shard]
    loss = algorithm.compute_actor_loss(current, prepared.old_log_probs, None, prepared.advantages, selected)
    loss.total_loss_sum.backward()
    assert not current.grad[~mask].any()
    total = torch.stack((parameter.grad, selected.sum().float()))
    dist.all_reduce(total)
    expected, count = 0., 0
    for tokens, active, rewards, _, _ in owners:
        grouped = torch.tensor(rewards).view(-1, 2)
        advantages = (grouped - grouped.mean(1, keepdim=True)) / (grouped.std(1, keepdim=True) + 1.e-6)
        expected -= (torch.tensor(tokens)[:, 1:] / 10 * advantages.reshape(-1, 1) * torch.tensor(active)).sum()
        count += int(torch.tensor(active).sum())
    assert total[1] == count and expected.abs() > 0
    torch.testing.assert_close(total[0] / count, expected / count, atol=1.e-6, rtol=1.e-5)


def test_branch_worker() -> None:
    """Check two topologies and require all ranks to reject each asymmetric failure."""
    dist.init_process_group("gloo", timeout=timedelta(seconds=60))
    try:
        assert dist.get_world_size() == 8
        for tp, cp in ((1, 1), (2, 2)):
            _compare_gradient(_sample(tp * cp), tp, cp)
        for fault, message in (("early", "Parent"), ("restore", "restore failed"), ("version", "worker policy"),
                               ("duplicate", "unique prompt"), ("schedule", "schedule")):
            try:
                _sample(4, fault)
            except RuntimeError as exc:
                assert message in str(exc), str(exc)
            else:
                raise AssertionError(f"Rank {dist.get_rank()} accepted {fault}")
        dist.barrier()
    finally:
        dist.destroy_process_group()
