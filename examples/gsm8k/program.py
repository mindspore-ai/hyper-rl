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
"""Retry once when the first GSM8K answer has no parseable final number."""

from hyper_rl.agentic.core.program_adapter import ProgramContext
from hyper_rl.algorithm.reward import extract_answer
from hyper_rl.data.contracts import PromptRecord
from examples.gsm8k.agent import compute_gsm8k_reward


async def run(ctx: ProgramContext) -> str:
    """Choose the next action from observable format feedback only."""
    history = ctx.messages
    answer = await ctx.generate(history)
    if extract_answer(answer) is None:
        history.append({"role": "assistant", "content": answer})
        history.append({"role": "user", "content": "Check your calculation and finish with #### NUMBER."})
        answer = await ctx.generate(history)
    return answer


def grade(prompt: PromptRecord, artifact: str) -> float:
    """Score the last answer once for the entire candidate."""
    return compute_gsm8k_reward(artifact, str(prompt.ground_truth))
