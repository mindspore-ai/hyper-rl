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
"""Stateful token-first agent episode consumed by the batched runner."""

from copy import deepcopy
from dataclasses import dataclass, replace
import inspect
from typing import Any, Optional, cast
from weakref import ReferenceType, ref

import torch

from hyper_rl.agentic.core.types import (
    Action,
    EpisodeContext,
    EpisodeResult,
    Observation,
    ObservationEncoder,
    RewardResult,
    TerminationReason,
    Transition,
    TurnContext,
)
from hyper_rl.agentic.envs.environment import Environment, EnvironmentBuilder, SnapshotEnvironment
from hyper_rl.data.contracts import PromptRecord, RouterTrace, Trajectory, Turn, resize_router_trace

_TOOL_COUNTER_NAMES = ("tool_call_count", "tool_success_count", "tool_error_count")
_RESERVED_TRANSITION_INFO = frozenset(("reward_components", *_TOOL_COUNTER_NAMES))


@dataclass(frozen=True)
class SessionSnapshot:
    """In-process checkpoint of one owner session at a model decision boundary."""

    context: EpisodeContext
    trajectory: Trajectory
    results: tuple[Transition, ...]
    max_observation_tokens: Optional[int]
    max_episode_tokens: Optional[int]
    environment_type: type
    environment_version: str
    environment_state: bytes
    owner: ReferenceType["AgentSession"]


def _copy_context(context: EpisodeContext) -> EpisodeContext:
    """Copy task data and isolate mutable encoder history without copying the inference engine."""
    encoder = context.observation_encoder
    clone = getattr(encoder, "clone_for_snapshot", None)
    if callable(clone):
        encoder = clone()
        if encoder is context.observation_encoder:
            raise ValueError("Stateful encoders must return an independent copy")
    elif encoder is not None and (hasattr(encoder, "record_action")
                                  or not (inspect.isfunction(encoder) or inspect.ismethod(encoder))):
        raise TypeError("Stateful encoders must implement clone_for_snapshot()")
    return replace(context, prompt=deepcopy(context.prompt), settings=deepcopy(context.settings),
                   observation_encoder=encoder)


def _snapshot_environment(environment: Optional[Environment]) -> SnapshotEnvironment:
    """Require an explicit schema identifier and both asynchronous hooks."""
    version = getattr(environment, "snapshot_version", None)
    if (not isinstance(version, str) or not version.strip()
            or not all(inspect.iscoroutinefunction(getattr(environment, name, None))
                       for name in ("snapshot", "restore"))):
        raise TypeError("Environment must declare snapshot_version and async snapshot/restore")
    return cast(SnapshotEnvironment, environment)


class AgentSession:
    """Own or mirror one environment and accumulate its token-exact trajectory."""

    def __init__(
        self,
        prompt: PromptRecord,
        environment: Optional[Environment],
        policy_version: int,
        sample_index: int,
        max_turns: int,
        max_observation_tokens: Optional[int] = None,
        max_episode_tokens: Optional[int] = None,
        observation_encoder: Optional[ObservationEncoder] = None,
        episode_context: Optional[EpisodeContext] = None,
    ) -> None:
        """Initialize state for one prompt, sample, and policy version."""
        if max_observation_tokens is not None and max_observation_tokens < 0:
            raise ValueError("max_observation_tokens must be non-negative")
        if max_episode_tokens is not None and max_episode_tokens <= 0:
            raise ValueError("max_episode_tokens must be positive when configured")
        if episode_context is None:
            episode_context = EpisodeContext(
                prompt=prompt,
                policy_version=policy_version,
                sample_index=sample_index,
                max_turns=max_turns,
                observation_encoder=observation_encoder,
            )
        elif (
            (episode_context.prompt.prompt_id, episode_context.policy_version)
            != (prompt.prompt_id, policy_version)
            or (episode_context.sample_index, episode_context.max_turns)
            != (sample_index, max_turns)
        ):
            raise ValueError(
                "AgentSession arguments must match the provided EpisodeContext"
            )
        self.prompt = episode_context.prompt
        self.environment = environment
        step_method = getattr(environment, "step", None)
        try:
            inspect.signature(step_method).bind(None, None)
        except (TypeError, ValueError):
            self._step_accepts_context = step_method is None
        else:
            self._step_accepts_context = True
        self.policy_version = policy_version
        self.sample_index = sample_index
        self.max_turns = max_turns
        self.max_observation_tokens = max_observation_tokens
        self.max_episode_tokens = max_episode_tokens
        self.episode_context = episode_context
        self._record_encoded_action = getattr(
            episode_context.observation_encoder,
            "record_action",
            None,
        )
        # These token-aligned lists form the eventual training trajectory:
        # observation masks are 0, assistant-action masks are 1, and rollout
        # log-probabilities occupy the same token positions as their actions.
        self.turns: list[Turn] = []
        self._token_parts: list[Any] = []
        self._token_count = 0
        self._cached_token_ids: Optional[Any] = None
        self._action_mask_parts: list[Any] = []
        self._log_prob_parts: list[Any] = []
        self._collecting_log_probs: Optional[bool] = None
        self._worker_policy_version: Optional[int] = None
        self._router_trace = None
        # Rewards and termination belong to the whole episode. Per-turn values
        # are retained for diagnostics and future credit-assignment strategies.
        self.reward = 0.0
        self.reward_components: dict[str, float] = {}
        self.turn_rewards: list[float] = []
        self.turn_results: list[Transition] = []
        self.turn_infos: list[dict[str, Any]] = []
        self.metadata: dict[str, Any] = {}
        self.done = False
        self.truncated = False
        self.terminal_reason = TerminationReason.RUNNING
        self.action_contents: list[str] = []
        self._started = False
        self._closed = False
        self._at_boundary = False
        self._snapshotting = False
        self._replayed = False

    @property
    def active(self) -> bool:
        """Return whether the episode can accept another action."""
        return self._started and not self._closed and not self.done and not self.truncated

    @property
    def token_ids(self) -> Any:
        """Return all observation and action tokens accumulated so far."""
        if not self._token_parts:
            raise RuntimeError("AgentSession has not been started")
        if self._cached_token_ids is None:
            self._cached_token_ids = torch.cat(self._token_parts)
        return self._cached_token_ids

    @property
    def turn_count(self) -> int:
        """Return the number of model actions already applied."""
        return len(self.action_contents)

    @property
    def turn_context(self) -> TurnContext:
        """Build the environment context for the next model action."""
        if not self.active:
            raise RuntimeError("Cannot build a turn context for an inactive AgentSession")
        return TurnContext(
            episode=self.episode_context,
            turn_index=self.turn_count,
            cumulative_reward=self.reward,
        )

    @property
    def remaining_token_budget(self) -> Optional[int]:
        """Return remaining episode tokens, or ``None`` when unbounded."""
        if self.max_episode_tokens is None:
            return None
        return self.max_episode_tokens - self._token_count

    async def start(self, observation: Optional[Observation] = None) -> Observation:
        """Reset the owned environment or replay its synchronized initial observation."""
        if self._started:
            raise RuntimeError("AgentSession.start() may be called only once")
        if self._closed:
            raise RuntimeError("Cannot start a closed AgentSession")
        self._started = True
        self._replayed = observation is not None
        if observation is None:
            if self.environment is None:
                raise RuntimeError("Replica session requires an owner observation")
            observation = await self.environment.reset(self.episode_context)
        if observation.token_ids.numel() == 0:
            raise ValueError("The initial environment observation must not be empty")
        self._append_observation(observation, initial=True)
        self._at_boundary = True
        return observation

    def _prepare_observation_tokens(self, observation: Observation, initial: bool) -> Any:
        """Validate one observation and move it to the trajectory device."""
        token_ids = observation.token_ids
        if token_ids.ndim != 1:
            raise ValueError("Observation token_ids must be rank one")
        if not initial and self._token_parts and token_ids.device != self._token_parts[0].device:
            token_ids = token_ids.to(self._token_parts[0].device)
        if (
            not initial
            and self.max_observation_tokens is not None
            and token_ids.numel() > self.max_observation_tokens
        ):
            raise ValueError(
                "Environment observation exceeds agentic.max_observation_tokens: "
                f"tokens={token_ids.numel()}, limit={self.max_observation_tokens}"
            )
        return token_ids

    def _observation_span(
        self,
        token_ids: Any,
        initial: bool,
        terminal: bool,
    ) -> Optional[tuple[int, int]]:
        """Reserve a token span or apply the configured context-limit outcome."""
        start = self._token_count
        end = start + int(token_ids.numel())
        if self.max_episode_tokens is None or end <= self.max_episode_tokens:
            return start, end
        if initial:
            raise ValueError(
                "Initial observation exceeds agentic.max_episode_tokens: "
                f"tokens={end}, limit={self.max_episode_tokens}"
            )
        self.metadata["dropped_observation_tokens"] = int(token_ids.numel())
        if not terminal:
            self.truncated = True
            self.terminal_reason = TerminationReason.CONTEXT_LIMIT
        return None

    def _append_observation_turn(
        self,
        observation: Observation,
        token_ids: Any,
        start: int,
        end: int,
    ) -> None:
        """Append one validated observation to token-aligned trajectory state."""
        self._token_parts.append(token_ids)
        self._token_count = end
        self._cached_token_ids = None
        self._action_mask_parts.append(
            token_ids.new_zeros(token_ids.shape, dtype=torch.bool)
        )
        self._log_prob_parts.append(
            token_ids.new_zeros(token_ids.shape, dtype=torch.float32)
        )
        role = str(observation.metadata.get("role", "environment"))
        if role not in {"system", "user", "tool", "environment"}:
            raise ValueError(f"Unsupported observation role: {role}")
        turn_metadata = {
            str(name): value
            for name, value in observation.metadata.items()
            if name != "role"
        }
        self.turns.append(Turn(role, observation.content, start, end, False, metadata=turn_metadata))

    def _append_observation(
        self,
        observation: Observation,
        initial: bool = False,
        terminal: bool = False,
    ) -> bool:
        """Append one non-trainable observation when it fits the episode budget."""
        token_ids = self._prepare_observation_tokens(observation, initial)
        span = self._observation_span(token_ids, initial, terminal)
        if span is None:
            return False
        self._append_observation_turn(observation, token_ids, *span)
        return True

    def _record_router_trace(self, trace: Optional[RouterTrace], token_count: int) -> None:
        """Replace a full capture only when every previously captured input stays identical."""
        previous = self._router_trace
        if self.turn_count and (trace is None) != (previous is None):
            raise ValueError("Every action must consistently provide router traces or omit them")
        if trace is None:
            return
        if trace.expert_ids.shape[0] != token_count:
            raise ValueError("Action router trace must include the exact prompt and action input positions")
        if previous is not None:
            if previous.layer_ids != trace.layer_ids or previous.expert_ids.shape[1:] != trace.expert_ids.shape[1:]:
                raise ValueError("Action router trace layers/top-k changed across turns")
            for start in range(0, previous.expert_ids.shape[0], 4096):
                stop = min(start + 4096, previous.expert_ids.shape[0])
                valid = previous.valid_mask[start:stop]
                if (not bool(trace.valid_mask[start:stop][valid].all()) or not torch.equal(
                        previous.expert_ids[start:stop][valid], trace.expert_ids[start:stop][valid])):
                    raise ValueError("Action router trace changed previously captured input positions")
        self._router_trace = trace

    def _append_action(self, action: Action) -> None:
        """Append one trainable model action and its optional log-probabilities."""
        if action.token_ids.ndim != 1:
            raise ValueError("Action token_ids must be a rank-one tensor")
        has_log_probs = action.rollout_log_probs is not None
        if self._collecting_log_probs is None:
            self._collecting_log_probs = has_log_probs
        elif self._collecting_log_probs != has_log_probs:
            raise ValueError(
                "Every action must consistently provide rollout_log_probs or omit them"
            )
        if has_log_probs and action.rollout_log_probs.numel() != action.token_ids.numel():
            raise ValueError("Action rollout_log_probs must align with action token_ids")
        if self._record_encoded_action is not None:
            self._record_encoded_action(action)
        start = self._token_count
        end = start + int(action.token_ids.numel())
        self._record_router_trace(action.router_trace, end)
        self._token_parts.append(action.token_ids)
        self._token_count = end
        self._cached_token_ids = None
        # Every assistant span is trainable, including actions from later turns.
        self._action_mask_parts.append(
            action.token_ids.new_ones(
                action.token_ids.shape,
                dtype=torch.bool,
            )
        )
        self._log_prob_parts.append(
            action.rollout_log_probs.float()
            if has_log_probs
            else action.token_ids.new_zeros(
                action.token_ids.shape,
                dtype=torch.float32,
            )
        )
        self.turns.append(
            Turn(
                "assistant",
                action.content,
                start,
                end,
                True,
                metadata=dict(action.metadata),
            )
        )
        self.action_contents.append(action.content)

    def record_worker_policy_version(self, version: Optional[int]) -> None:
        """Record one stable worker version across every generated turn."""
        if version is None:
            return
        version = int(version)
        if self._worker_policy_version is not None and version != self._worker_policy_version:
            raise RuntimeError(
                "AgentSession observed multiple rollout policy versions: "
                f"current={self._worker_policy_version}, received={version}"
            )
        self._worker_policy_version = version

    def _record_transition(self, transition: Transition) -> None:
        """Accumulate reward and structured transition diagnostics."""
        turn_reward = float(transition.reward)
        self.reward += turn_reward
        self.turn_rewards.append(turn_reward)
        self.turn_infos.append(dict(transition.info))
        for counter_name in _TOOL_COUNTER_NAMES:
            self.metadata[counter_name] = int(self.metadata.get(counter_name, 0)) + int(
                transition.info.get(counter_name, 0)
            )
        components = transition.info.get("reward_components")
        if components is None:
            components = {"environment": turn_reward}
        for name, value in components.items():
            component_name = str(name)
            self.reward_components[component_name] = (
                self.reward_components.get(component_name, 0.0) + float(value)
            )
        self.metadata.update(
            {
                str(name): value
                for name, value in transition.info.items()
                if name not in _RESERVED_TRANSITION_INFO
            }
        )

    def _update_terminal_reason(self) -> None:
        """Set the stable terminal reason after applying a transition."""
        transition = self.turn_results[-1]
        if transition.termination_reason is not None:
            self.terminal_reason = transition.termination_reason
        elif self.done:
            self.terminal_reason = TerminationReason.COMPLETED
        elif self.truncated and self.terminal_reason is not TerminationReason.CONTEXT_LIMIT:
            self.terminal_reason = TerminationReason.ENVIRONMENT_TRUNCATED

    async def apply(self, action: Action, transition: Optional[Transition] = None) -> Transition:
        """Apply an owned environment action or replay its synchronized transition."""
        if not self.active:
            raise RuntimeError("Cannot apply an action to an inactive AgentSession")
        if self.turn_count >= self.max_turns:
            raise RuntimeError("AgentSession cannot exceed its configured max_turns")
        if self._closed or self._snapshotting or not self._at_boundary:
            raise RuntimeError("AgentSession is closed or not at a decision boundary")
        context = self.turn_context
        self._at_boundary = False
        self._replayed |= transition is not None
        self._append_action(action)
        # Environment.step is the round boundary: it turns the latest inference
        # output into reward, terminal state, and possibly the next model input.
        if transition is None:
            if self.environment is None:
                raise RuntimeError("Replica session requires an owner transition")
            transition = (
                await self.environment.step(action, context)
                if self._step_accepts_context
                else await self.environment.step(action)
            )
        self.turn_results.append(transition)
        self._record_transition(transition)
        self.done = bool(transition.done)
        self.truncated = bool(transition.truncated)
        _ = self._append_observation(
            transition.observation,
            terminal=self.done or self.truncated,
        )
        self._update_terminal_reason()
        self._at_boundary = True
        return transition

    async def snapshot(self) -> SessionSnapshot:
        """Capture a nonterminal owner session without replaying model or tool calls."""
        if self.episode_context.branch_group_id is not None:
            raise RuntimeError("Nested branch snapshots are unsupported")
        if (not self.active or self._closed or self._snapshotting or not self._at_boundary
                or self._replayed or self.environment is None or self.turn_count >= self.max_turns
                or (self.remaining_token_budget is not None and self.remaining_token_budget <= 0)):
            raise RuntimeError("Snapshot requires an active owner at a decision boundary")
        if self._worker_policy_version not in (None, self.policy_version):
            raise ValueError("Snapshot worker policy version mismatch")
        environment = _snapshot_environment(self.environment)
        version = environment.snapshot_version
        self._snapshotting = True
        try:
            state = await environment.snapshot()
            if not isinstance(state, bytes):
                raise TypeError("Environment snapshot must return bytes")
            return SessionSnapshot(
                _copy_context(self.episode_context), deepcopy(self.build()), deepcopy(tuple(self.turn_results)),
                self.max_observation_tokens, self.max_episode_tokens, type(environment), version, state, ref(self),
            )
        finally:
            self._snapshotting = False

    @classmethod
    async def from_snapshot(
        cls, snapshot: SessionSnapshot, builder: EnvironmentBuilder, *, policy_version: int,
    ) -> "AgentSession":
        """Restore the original candidate on a fresh owner at the same policy version."""
        return await cls._restore(snapshot, builder, policy_version)

    @classmethod
    async def restore_branch(
        cls, snapshot: SessionSnapshot, builder: EnvironmentBuilder, *, policy_version: int,
        group_id: str, index: int,
    ) -> "AgentSession":
        """Create a sibling with its own identity and the parent's decision context."""
        if not group_id:
            raise ValueError("Branches require a group ID")
        return await cls._restore(snapshot, builder, policy_version, group_id, index)

    def fork_replica(self, group_id: str, index: int) -> "AgentSession":
        """Fork a replayed TP/CP prefix without accessing the owner's environment state."""
        if (self.environment is not None or not self._replayed or not self._at_boundary
                or self._closed or not self.active or self.episode_context.branch_group_id is not None):
            raise RuntimeError("Branch replica requires an active replayed parent")
        context = replace(self.episode_context, sample_index=index, branch_group_id=group_id)
        replica = AgentSession(self.prompt, None, self.policy_version, index, self.max_turns,
                               self.max_observation_tokens, self.max_episode_tokens, episode_context=context)
        replica._restore_prefix(self.build(), tuple(self.turn_results))
        replica._replayed = True
        return replica

    @classmethod
    async def _restore(
        cls, snapshot: SessionSnapshot, builder: EnvironmentBuilder, policy_version: int,
        group_id: Optional[str] = None, index: int = 0,
    ) -> "AgentSession":
        context = _copy_context(snapshot.context)
        row = deepcopy(snapshot.trajectory)
        if (policy_version != context.policy_version or row.policy_version != policy_version
                or row.prompt_id != context.prompt_id or row.metadata["sample_index"] != context.sample_index):
            raise ValueError("Snapshot prompt, candidate or policy version mismatch")
        if group_id is not None:
            context = replace(context, sample_index=index, branch_group_id=group_id)
        fresh = builder(context)
        owner = snapshot.owner()
        if owner is not None and fresh is owner.environment:
            raise ValueError("Snapshot restore requires a fresh environment")
        try:
            environment = _snapshot_environment(fresh)
            actual_schema = (type(environment), environment.snapshot_version)
            if actual_schema != (snapshot.environment_type, snapshot.environment_version):
                raise ValueError("Snapshot environment type or schema mismatch")
            session = cls(context.prompt, environment, policy_version, context.sample_index, context.max_turns,
                          snapshot.max_observation_tokens, snapshot.max_episode_tokens, episode_context=context)
            await environment.restore(snapshot.environment_state)
            session._restore_prefix(row, snapshot.results)
            return session
        except BaseException:
            await fresh.close()
            raise

    def _restore_prefix(self, row: Trajectory, results: tuple[Transition, ...]) -> None:
        """Restore exact sampled tensors, including the next-token probability offset."""
        self._token_parts = [row.token_ids]
        self._token_count = row.token_ids.numel()
        self._action_mask_parts = [row.action_mask]
        scores = row.token_ids.new_zeros(row.token_ids.shape, dtype=torch.float32)
        if row.rollout_log_probs is not None:
            scores[1:] = row.rollout_log_probs
        self._log_prob_parts = [scores]
        self._collecting_log_probs = None if not results else row.rollout_log_probs is not None
        self._worker_policy_version = row.worker_policy_version
        self._router_trace = row.router_trace
        self.turns = list(row.turns)
        self.action_contents = [turn.content for turn in row.turns if turn.trainable]
        self.reward = row.reward
        if self.episode_context.branch_group_id is None:
            self.turn_results = list(deepcopy(results))
            self.reward_components = row.reward_components
            self.metadata = dict(row.metadata)
            self.turn_rewards = list(self.metadata.pop("turn_rewards"))
            self.turn_infos = list(self.metadata.pop("turn_infos"))
            self.metadata.pop("num_actions")
            self.metadata.pop("sample_index")
        else:
            # Keep cumulative reward and turn index for the environment. Diagnostics
            # and reward components start empty so each shared transition is counted once.
            self._action_mask_parts = [torch.zeros_like(row.action_mask)]
            self.turns = [replace(turn, trainable=False) for turn in row.turns]
            self.metadata = {"parent_trajectory_id": row.trajectory_id, "prefix_tokens": self._token_count}
        self._started = True
        self._at_boundary = True

    def finish_max_turns(self) -> None:
        """Truncate an active session after the configured turn limit."""
        if self.active:
            self.truncated = True
            self.terminal_reason = TerminationReason.MAX_TURNS

    def finish_context_limit(self) -> None:
        """Truncate an active session before a generation that cannot fit."""
        if self.active:
            self.truncated = True
            self.terminal_reason = TerminationReason.CONTEXT_LIMIT

    async def close(self) -> None:
        """Close the environment at most once."""
        if self._snapshotting:
            raise RuntimeError("Cannot close during snapshot capture")
        if not self._closed:
            if self.environment is not None:
                await self.environment.close()
            self._closed = True

    def _episode_id(self) -> str:
        group = self.episode_context.branch_group_id
        if group is not None:
            return f"{group}:{self.sample_index}"
        return f"{self.prompt.prompt_id}:{self.policy_version}:{self.sample_index}"

    def _episode_reward(self) -> float:
        return self.reward if self.episode_context.branch_group_id is None else sum(self.turn_rewards)

    def result(self) -> EpisodeResult:
        """Return the standard episode summary without training-plane tensors."""
        if not self._started:
            raise RuntimeError("Cannot build an EpisodeResult before reset")
        return EpisodeResult(
            episode_id=self._episode_id(),
            reward=RewardResult(
                self._episode_reward(),
                self.reward_components,
                {"turn_rewards": tuple(self.turn_rewards)},
            ),
            turn_results=tuple(self.turn_results),
            done=self.done,
            truncated=self.truncated,
            termination_reason=self.terminal_reason,
            metadata=dict(self.metadata),
        )

    def build(self) -> Trajectory:
        """Build the immutable token-aligned trajectory for this episode."""
        if not self._started:
            raise RuntimeError("Cannot build an AgentSession before reset")
        token_ids = self.token_ids
        action_mask = torch.cat(self._action_mask_parts)
        token_log_probs = torch.cat(self._log_prob_parts)
        # Log-probabilities predict token[t + 1], so remove the first token slot
        # while action_mask remains aligned with the unshifted full sequence.
        rollout_log_probs = (
            token_log_probs[1:] if self._collecting_log_probs else None
        )
        branch_group = self.episode_context.branch_group_id
        return Trajectory(
            trajectory_id=self._episode_id(),
            prompt_id=self.prompt.prompt_id,
            group_id=branch_group if branch_group is not None else self.prompt.prompt_id,
            policy_version=self.policy_version,
            turns=tuple(self.turns),
            token_ids=token_ids,
            attention_mask=token_ids.new_ones(
                token_ids.shape,
                dtype=torch.bool,
            ),
            action_mask=action_mask,
            rollout_log_probs=rollout_log_probs,
            reward=self._episode_reward(),
            reward_components=dict(self.reward_components),
            done=self.done,
            truncated=self.truncated,
            terminal_reason=self.terminal_reason.value,
            worker_policy_version=self._worker_policy_version,
            router_trace=(None if self._router_trace is None else resize_router_trace(
                self._router_trace, int(token_ids.numel()),
            )),
            metadata={
                **self.metadata,
                "sample_index": self.sample_index,
                "num_actions": len(self.turn_rewards),
                "turn_rewards": tuple(self.turn_rewards),
                "turn_infos": tuple(dict(info) for info in self.turn_infos),
            },
        )
