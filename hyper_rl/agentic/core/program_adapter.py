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
"""Adapt trusted Python workflows to exact-context synchronous rollouts."""

from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import dataclass
import inspect
import math
from types import ModuleType
from typing import Any, Awaitable, Callable, Mapping

from hyper_rl.agentic.core.gateway_transport import request_gateway_json
from hyper_rl.agentic.core.program_runner import (
    VersionedProgramRuntime, build_harness_call_trajectories, harness_generation_settings,
)
from hyper_rl.agentic.envs.environment import load_agentic_module
from hyper_rl.data.contracts import PromptRecord, Trajectory


def load_program(path: str) -> ModuleType:
    """Validate both entry points before starting the model service."""
    module = load_agentic_module(path)
    for name, count in (("run", 1), ("grade", 2)):
        callback = getattr(module, name, None)
        if not callable(callback) or inspect.iscoroutinefunction(callback) != (name == "run"):
            raise ValueError("Program requires async run(ctx) and synchronous grade(prompt, artifact)")
        try:
            inspect.signature(callback).bind(*([None] * count))
        except TypeError as error:
            raise ValueError(f"Program {name} must accept {count} positional arguments") from error
    return module


class ProgramRuntime(VersionedProgramRuntime):
    """Use the Trainer-owned endpoint directly without launching a gateway."""

    _label = "Program"

    def __init__(self, engine: Any, config: Mapping[str, Any]):
        self.engine = engine
        self.config = config
        self.module = load_program(config["module_path"])
        self.url = ""
        self.model = ""

    def ensure_started(self) -> None:
        """Initialize the collective client on every rank before owner-only calls."""
        if getattr(self.engine, "asynchronous", False) is True:
            raise ValueError("Program requires synchronous rollout")
        self.url = self.engine.inference_base_url.rstrip("/") + "/v1/chat/completions"
        self.model = self.engine.inference_model_name

    def close(self) -> None:
        """Release batch state while leaving the shared engine to its owner."""
        self.clear_episode_version()


@dataclass(frozen=True)
class ProgramContext:
    """Candidate-local text history and the sole supported model callback."""

    messages: list[dict[str, str]]
    generate: Callable[[list[dict[str, str]]], Awaitable[str]]


class _CallRecorder:
    """Keep sampled evidence separate from the user-visible text context."""

    def __init__(self, runtime: ProgramRuntime, settings: dict[str, Any]):
        self._runtime = runtime
        self._settings = settings
        self._records: list[dict[str, Any]] = []
        self._busy = False
        self._closed = False

    async def generate(self, messages: list[dict[str, str]]) -> str:
        """Reserve a sequential call and snapshot history before yielding control."""
        if self._closed or self._busy:
            raise RuntimeError("Program context closed or generation already in progress")
        index = len(self._records)
        if index >= int(self._runtime.config["max_turns"]):
            raise ValueError("Program exceeded agentic.max_turns")
        if not isinstance(messages, list) or not messages:
            raise ValueError("Program requires non-empty messages")
        request = dict(self._settings, messages=deepcopy(messages), model=self._runtime.model,
                       stream=False, logprobs=True, top_logprobs=0, return_token_ids=True)
        if "seed" in request:
            request["seed"] = (request["seed"] + index) % (2 ** 31)
        self._busy = True
        try:
            response = await asyncio.to_thread(
                request_gateway_json, "Program", "POST", self._runtime.url, request,
                self._runtime.config.get("request_timeout", 600),
            )
            choices = response.get("choices")
            if not isinstance(choices, list) or len(choices) != 1:
                raise ValueError("Program requires exactly one vLLM choice")
            content = choices[0].get("message", {}).get("content")
            if not isinstance(content, str):
                raise ValueError("Program requires a text response")
            self._records.append({"ordinal": index, "request": request, "response": response})
            return content
        finally:
            # A failed or cancelled request invalidates the episode even if run catches it.
            if len(self._records) == index:
                self._closed = True
            self._busy = False

    def close(self) -> None:
        """Reject late requests, including after cancellation or program errors."""
        self._closed = True

    def finish(self) -> tuple[dict[str, Any], ...]:
        """Require a complete set of successful model calls."""
        if self._closed or self._busy or not self._records:
            raise RuntimeError("Program requires completed calls and no pending or failed generation")
        return tuple(self._records)


@dataclass
class PythonEpisode:
    """Grade a workflow once and train each action under its own context."""

    runtime: ProgramRuntime
    prompt: PromptRecord
    policy_version: int
    sample_index: int
    settings: dict[str, Any]

    async def run(self) -> tuple[Trajectory, ...]:
        """Keep the grading target and training data outside the workflow result."""
        recorder = _CallRecorder(self.runtime, self.settings)
        messages = [{"role": item.role, "content": item.content} for item in self.prompt.messages]
        try:
            artifact = await self.runtime.module.run(ProgramContext(messages, recorder.generate))
            records = recorder.finish()
        finally:
            recorder.close()
        reward = float(self.runtime.module.grade(self.prompt, artifact))
        if not math.isfinite(reward):
            raise ValueError("Program reward must be finite")
        return build_harness_call_trajectories(
            label="Program", runner_name="program", prompt=self.prompt, policy_version=self.policy_version,
            sample_index=self.sample_index, completion_records=records, reward=reward,
            reward_components={"grade": reward}, max_episode_tokens=self.runtime.config.get("max_episode_tokens"),
            metadata={},
        )


class PythonProgramFactory:
    """Create independent workflows using the manager's sampling settings."""

    def __init__(self, runtime: ProgramRuntime, _eos_token_id: int, generation: Mapping[str, Any]):
        self.runtime = runtime
        self.generation = generation

    def __call__(self, prompt: PromptRecord, policy_version: int, sample_index: int) -> PythonEpisode:
        """Require the bound version before constructing each candidate."""
        if policy_version != self.runtime.episode_version:
            raise RuntimeError("Program policy version mismatch")
        settings = harness_generation_settings(
            self.generation, prompt.prompt_id, policy_version, sample_index, ignore_eos=self.generation["ignore_eos"],
        )
        return PythonEpisode(self.runtime, prompt, policy_version, sample_index, settings)
