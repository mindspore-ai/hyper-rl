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
"""Derive an exact-prefix training view from validated synchronous model calls."""

from dataclasses import replace

import torch

from hyper_rl.data.contracts import ExperienceBatch, Trajectory, Turn
from hyper_rl.data.episodes import episode_rows
from hyper_rl.tool_protocol.protocol import validate_trainability


def _action_start(row: Trajectory) -> int | None:
    """Accept only unpadded calls with one contiguous sampled suffix."""
    if len(row.turns) != 2 or row.rollout_log_probs is None or row.worker_policy_version is None:
        return None
    prompt, action = row.turns
    start = action.token_start
    size = row.token_ids.numel()
    if (prompt.trainable or not action.trainable or action.role != "assistant"
            or prompt.token_start != 0 or prompt.token_end != start or not 0 < start < size
            or action.token_end != size or not row.attention_mask.all().item()
            or row.action_mask[:start].any().item() or not row.action_mask[start:].all().item()):
        return None
    return start


def _segments(rows: list[Trajectory]) -> list[list[Trajectory]]:
    """Split at every context rewrite, overlap or unsupported call boundary."""
    segments = []
    previous = None
    for row in rows:
        start = _action_start(row)
        if (previous is not None and start is not None and previous.numel() <= start
                and torch.equal(previous, row.token_ids[:previous.numel()])):
            segments[-1].append(row)
        else:
            segments.append([row])
        previous = row.token_ids if start is not None else None
    return segments


def _merge(calls: list[Trajectory], index: int, count: int) -> Trajectory:
    """Reuse the longest exact context, placing each original probability at token offset minus one."""
    last = calls[-1]
    metadata = dict(last.metadata, call_index=index, call_count=count,
                    original_call_indices=tuple(row.metadata["call_index"] for row in calls))
    if len(calls) == 1:
        if _action_start(last) is not None:
            action = last.turns[-1]
            metadata["original_action_spans"] = ((action.token_start, action.token_end),)
        return replace(last, metadata=metadata)
    mask = torch.zeros_like(last.action_mask)
    log_probs = torch.zeros_like(last.rollout_log_probs)
    turns = [calls[0].turns[0]]
    spans = []
    for row in calls:
        action = row.turns[-1]
        start, end = action.token_start, action.token_end
        if turns[-1].token_end < start:
            turns.append(Turn("environment", "", turns[-1].token_end, start, False))
        turns.append(action)
        spans.append((start, end))
        mask[start:end] = True
        log_probs[start - 1:end - 1] = row.rollout_log_probs[start - 1:end - 1]
    metadata["original_action_spans"] = tuple(spans)
    metadata.pop("gateway_record", None)
    metadata["gateway_records"] = [row.metadata["gateway_record"] for row in calls]
    return replace(last, turns=tuple(turns), action_mask=mask, rollout_log_probs=log_probs, metadata=metadata,
                   truncated=any(row.truncated for row in calls))


def compact_training_batch(batch: ExperienceBatch, mini_batch_size: int) -> ExperienceBatch:
    """Compact raw calls before DP padding, retaining the input batch for reporting.

    The configured optimizer mini-batch must already cover all source rows.
    Changing update boundaries would invalidate the comparison with uncompressed GRPO.
    """
    if any(getattr(batch, name) is not None for name in (
        "advantages", "returns", "values", "reference_log_probs", "bootstrap_values",
        "teacher_log_probs", "teacher_keys", "rollout_is_weights",
    )):
        raise ValueError("Call compaction must precede target preparation")
    raw = batch.trajectories
    validate_trainability(raw)
    groups = episode_rows(raw)
    if len(raw) > mini_batch_size:
        raise ValueError("Call compaction requires one optimizer mini-batch per rollout")
    if (batch.mixed_policy_versions or batch.router_traces is not None
            or batch.rollout_log_probs is None or batch.old_log_probs is None
            or any(row.metadata.get("dp_padding") or row.metadata.get("async_training")
                   or "gateway_record" not in row.metadata or "episode_id" not in row.metadata
                   or row.router_trace is not None for row in raw)):
        return batch
    if not torch.equal(batch.old_log_probs, batch.rollout_log_probs):
        return batch
    if any(row.rollout_log_probs is None for row in raw):
        return batch
    compact = []
    selected = []
    for indices in groups:
        calls = [raw[i] for i in indices]
        if len({(row.metadata.get("source"), row.metadata.get("runner")) for row in calls}) != 1:
            raise ValueError("Call compaction cannot cross sources")
        segments = _segments(calls)
        offset = 0
        for ordinal, segment in enumerate(segments):
            offset += len(segment)
            selected.append(indices[offset - 1])
            compact.append(_merge(segment, ordinal, len(segments)))
    if len(compact) == len(raw):
        return batch
    episode_rows(compact)
    keep = torch.tensor(selected, device=batch.sequences.device, dtype=torch.long)
    mask = batch.action_mask.index_select(0, keep)
    probs = batch.rollout_log_probs.index_select(0, keep)
    for i, row in enumerate(compact):
        size = row.token_ids.numel()
        mask[i, :size] = row.action_mask
        probs[i, :size - 1] = row.rollout_log_probs
    responses = tuple("\n".join(turn.content for turn in row.turns if turn.trainable) for row in compact)
    return replace(batch, trajectories=tuple(compact), sequences=batch.sequences.index_select(0, keep),
                   attention_mask=batch.attention_mask.index_select(0, keep), action_mask=mask,
                   rewards=batch.rewards.index_select(0, keep), responses=responses,
                   rollout_log_probs=probs, old_log_probs=probs.detach(),
                   metadata={**batch.metadata, "original_call_count": len(raw), "segment_count": len(compact)})
