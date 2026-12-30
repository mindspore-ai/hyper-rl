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
"""Complete local GRPO groups with a single environment owner per TP/CP mesh."""

import json
from typing import Any, Optional, Sequence

import torch.distributed as dist

from hyper_rl.agentic.core.session import AgentSession, SessionSnapshot
from hyper_rl.agentic.core.types import EpisodeContext
from hyper_rl.agentic.envs.environment import Environment, EnvironmentBuilder
from hyper_rl.data.contracts import PromptRecord, Trajectory


def validate_branch_turn(turn: int, max_turns: int, count: int) -> None:
    """Reserve a nonempty prefix and suffix for each multi-candidate training group."""
    if isinstance(turn, bool) or not isinstance(turn, int) or not 0 < turn < max_turns:
        raise ValueError("agentic.branch_after_turn must be a positive integer below max_turns")
    if isinstance(count, bool) or not isinstance(count, int) or count < 2:
        raise ValueError("Branch training requires at least two candidates in rollout.num_return_sequences")


async def restore_branches(
    snapshot: SessionSnapshot, builder: EnvironmentBuilder, count: int, sessions: list[AgentSession],
    *, policy_version: int, group_id: str, reserved: Optional[set[int]] = None,
) -> None:
    """Register each fresh owner immediately so the caller can close a partially restored group."""
    environments = set() if reserved is None else reserved

    def build(context: EpisodeContext) -> Environment:
        environment = builder(context)
        if id(environment) in environments:
            raise ValueError("Branches require independent environments")
        environments.add(id(environment))
        return environment

    for index in range(count):
        sessions.append(await AgentSession.restore_branch(
            snapshot, build, policy_version=policy_version, group_id=group_id, index=index,
        ))


def branch_group_id(environment: str, context: EpisodeContext, snapshot_id: str) -> str:
    """Keep parent, policy and caller-assigned snapshot identity unambiguous even with embedded delimiters."""
    if not isinstance(snapshot_id, str) or not snapshot_id.strip():
        raise ValueError("Branches require a nonempty snapshot_id")
    return json.dumps(["internal", environment, context.prompt_id, context.policy_version,
                       context.sample_index, snapshot_id], separators=(",", ":"))


def check_branch_layout(parents: Sequence[AgentSession], owner: bool, schedule: tuple) -> None:
    """Agree on the collective schedule and one owner per ordered prompt set before reset."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        if not owner:
            raise RuntimeError("Branch rollout requires an environment owner")
        return
    ids = tuple(parent.prompt.prompt_id for parent in parents)
    layouts: list[Any] = [None] * dist.get_world_size()
    dist.all_gather_object(layouts, (schedule, ids, owner))
    if any(plan != schedule or len(prompts) != len(ids) for plan, prompts, _ in layouts):
        raise RuntimeError("Branch schedule, batch size or policy version differs across ranks")
    owners = [prompts for _, prompts, owns in layouts if owns]
    owned_ids = [prompt_id for prompts in owners for prompt_id in prompts]
    if len(set(owned_ids)) != len(owned_ids) or any(prompts not in owners for _, prompts, _ in layouts):
        raise RuntimeError("Distributed branches require unique prompt IDs across owners and ordered replicas")


def check_branch_rows(
    rows: Sequence[Trajectory], prompts: Sequence[PromptRecord], count: int, policy_version: int,
) -> None:
    """Reject partial, reordered or stale groups before any rank computes GRPO advantages."""
    if len(rows) != len(prompts) * count:
        raise RuntimeError("Incomplete branch batch")
    for offset, row in enumerate(rows):
        group, index = divmod(offset, count)
        if (row.prompt_id != prompts[group].prompt_id or row.metadata["sample_index"] != index
                or row.group_id != rows[group * count].group_id or not row.group_id
                or row.policy_version != policy_version or row.worker_policy_version != policy_version):
            raise RuntimeError("Invalid branch group or worker policy version")
    if len({row.group_id for row in rows}) != len(prompts):
        raise RuntimeError("Distinct prompts must have distinct branch groups")


async def fork_parents(
    parents: Sequence[AgentSession], builder: Optional[EnvironmentBuilder], environment: str, count: int,
    sessions: list[AgentSession], *, turn: int, policy_version: int,
) -> None:
    """Restore complete groups in prompt order with no shared parent or sibling environments."""
    reserved = {id(parent.environment) for parent in parents}
    for parent in parents:
        if not parent.active or parent.turn_count != turn or parent.remaining_token_budget == 0:
            raise RuntimeError(f"Parent {parent.prompt.prompt_id!r} cannot branch after turn {turn}")
    for parent in parents:
        group_id = branch_group_id(environment, parent.episode_context, f"turn-{turn}")
        if builder is None:
            sessions.extend(parent.fork_replica(group_id, index) for index in range(count))
            continue
        snapshot = await parent.snapshot()
        await restore_branches(
            snapshot, builder, count, sessions, policy_version=policy_version,
            group_id=group_id, reserved=reserved,
        )
