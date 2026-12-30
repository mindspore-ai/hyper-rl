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
"""Reversible synthetic token task for distributed branch system tests."""

from hyper_rl.agentic import Action, EpisodeContext, Observation, Transition, TurnContext
from hyper_rl.agentic.envs.environment import ENVIRONMENTS


@ENVIRONMENTS.register("branch_token_probe")
class TokenProbe:
    """A draft provides state for a suffix score. No dataset label or external tool is used."""

    snapshot_version = "token-probe-v1"

    def __init__(self, context: EpisodeContext) -> None:
        """Initialize an unstarted candidate."""
        self.context = context
        self.draft = None

    async def reset(self, context: EpisodeContext) -> Observation:
        """Consume the dataset's exact tokenized prompt once."""
        return Observation(context.messages[-1].content, context.metadata["input_ids"])

    async def snapshot(self) -> bytes:
        """Store the draft without serializing a model or a tokenizer."""
        return bytes([self.draft])

    async def restore(self, state: bytes) -> None:
        """Restore the owner state without executing the draft again."""
        self.draft, = state

    async def step(self, action: Action, context: TurnContext) -> Transition:
        """Use a sentinel prefix reward and a bounded deterministic suffix reward."""
        value = int(action.token_ids.sum().item()) % 97
        if context.turn_index == 0:
            self.draft = value
            feedback = context.episode.encode_observation("\nReview your answer and try again.\n")
            return Transition(feedback, 10.0, False)
        if self.draft is None or context.cumulative_reward != 10.0:
            raise RuntimeError("Branch lost the draft state")
        score = (self.draft + value) % 97 / 96
        return Transition(Observation("", action.token_ids[:0]), score, True, info={
            "reward_components": {"suffix": score},
        })

    async def close(self) -> None:
        """Release the draft at the end of this owner lifetime."""
        self.draft = None
