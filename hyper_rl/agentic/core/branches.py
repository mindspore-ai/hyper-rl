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
"""One local comparison group sampled from a trusted session snapshot."""

import json

from hyper_rl.agentic.core.session import AgentSession, SessionSnapshot
from hyper_rl.agentic.core.types import EpisodeContext
from hyper_rl.agentic.envs.environment import Environment, EnvironmentBuilder


async def restore_branches(
    snapshot: SessionSnapshot, builder: EnvironmentBuilder, count: int, sessions: list[AgentSession],
    *, policy_version: int, group_id: str,
) -> None:
    """Register each fresh owner immediately so the caller can close a partially restored group."""
    environments = set()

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


def branch_group_id(environment: str, snapshot: SessionSnapshot, snapshot_id: str) -> str:
    """Keep parent, policy and caller-assigned snapshot identity unambiguous even with embedded delimiters."""
    if not isinstance(snapshot_id, str) or not snapshot_id.strip():
        raise ValueError("Branches require a nonempty snapshot_id")
    context = snapshot.context
    return json.dumps(["internal", environment, context.prompt_id, context.policy_version,
                       context.sample_index, snapshot_id], separators=(",", ":"))
