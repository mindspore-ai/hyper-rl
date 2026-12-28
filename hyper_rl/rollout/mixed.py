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
"""Synchronous source-isolated GRPO groups sharing one rollout policy."""

from collections import Counter
from dataclasses import replace
import time
from typing import Any, Mapping, Sequence

from hyper_rl.agentic.codex import CodexRuntime
from hyper_rl.agentic.core.program_adapter import ProgramRuntime
from hyper_rl.data.contracts import ExperienceBatch, PromptRecord, Trajectory
from hyper_rl.data.episodes import episode_rows
from hyper_rl.data.experience import build_experience_batch
from hyper_rl.rollout.manager import CodexRolloutManager, ProgramRolloutManager


def _source_rows(
    rows: tuple[Trajectory, ...], prompts: Sequence[PromptRecord], source: str, samples: int, version: int,
) -> tuple[Trajectory, ...]:
    """Isolate groups while retaining the original prompt and gateway evidence."""
    expected = {prompt.prompt_id: samples for prompt in prompts}
    groups = episode_rows(rows)
    counts = Counter(rows[indices[0]].prompt_id for indices in groups)
    if len(expected) != len(prompts) or counts != expected:
        raise ValueError(f"Incomplete {source} groups or duplicate prompt IDs")
    result = []
    for row in rows:
        if row.worker_policy_version != version or row.metadata.get("async_training"):
            raise ValueError(f"Invalid {source} worker policy version")
        if row.metadata.get("runner") != source or not row.metadata.get("episode_id"):
            raise ValueError(f"Expected segmented {source} trajectories")
        result.append(replace(
            row, group_id=f"{source}:{version}:{row.prompt_id}",
            trajectory_id=f"{source}:{row.trajectory_id}",
            metadata={**row.metadata, "source": source, "episode_id": f"{source}:{row.metadata['episode_id']}"},
        ))
    return tuple(result)


class MixedRolloutManager:
    """Collect Program and Codex in rank-consistent order and pad only once."""

    def __init__(self, program: ProgramRolloutManager, codex: CodexRolloutManager):
        self.program = program
        self.codex = codex
        engine = program.runtime.engine
        if engine is not codex.runtime.engine or getattr(engine, "asynchronous", False) is True:
            raise ValueError("Mixed rollout requires one shared synchronous engine")
        if codex.preparation_enabled:
            raise ValueError("Mixed rollout requires overlap_preparation=false")
        if program.agent_runner.settings != codex.agent_runner.settings:
            raise ValueError("Mixed rollout requires matching generation settings")
        if min(program.agent_runner.num_samples, codex.agent_runner.num_samples) < 2:
            raise ValueError("Mixed GRPO requires at least two candidates per source")

    def generate(self, prompt_records: Sequence[PromptRecord], policy_version: int = 0) -> ExperienceBatch:
        """Reject both sources on any collection, version or assembly failure."""
        started = time.perf_counter()
        white = self.program.agent_runner
        black = self.codex.agent_runner
        with self.program.bound_policy(policy_version):
            with white.collect(prompt_records, policy_version) as rows:
                program_rows = _source_rows(rows, prompt_records, "program", white.num_samples, policy_version)
        with self.codex.bound_policy(policy_version):
            with black.collect(prompt_records, policy_version) as rows:
                codex_rows = _source_rows(rows, prompt_records, "codex", black.num_samples, policy_version)
                return build_experience_batch(
                    trajectories=program_rows + codex_rows,
                    generation_seconds=time.perf_counter() - started,
                    settings=white.settings,
                    metadata={"runner": "mixed", "candidates_per_prompt": {
                        "program": white.num_samples, "codex": black.num_samples,
                    }},
                )

    def close(self) -> None:
        """Always release both managers, including after partial failures."""
        try:
            self.program.close()
        finally:
            self.codex.close()


def build_mixed_manager(
    codex: CodexRuntime, config: Mapping[str, Any], generation: Mapping[str, Any],
) -> MixedRolloutManager | CodexRolloutManager | ProgramRolloutManager:
    """Split training candidates and route single-sample evaluation to its selected source."""
    total = generation["num_return_sequences"]
    if total == 1 and config.get("evaluation_source") == "codex":
        return CodexRolloutManager(runtime=codex, **generation)
    runtime = ProgramRuntime(codex.engine, config)
    if total == 1:
        return ProgramRolloutManager(runtime=runtime, **generation)
    white = config["program_samples"]
    return MixedRolloutManager(
        ProgramRolloutManager(runtime=runtime, **dict(generation, num_return_sequences=white)),
        CodexRolloutManager(runtime=codex, sample_index_offset=white,
                            **dict(generation, num_return_sequences=total - white)),
    )
