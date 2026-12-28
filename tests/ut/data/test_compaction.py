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
"""CPU equivalence checks for exact-prefix call compaction."""

from dataclasses import replace

import pytest
import torch

from hyper_rl.agentic.core.program_runner import build_harness_call_trajectories
from hyper_rl.algorithm.loss import GRPOAlgorithm, GRPOConfig
from hyper_rl.data.compaction import compact_training_batch
from hyper_rl.data.contracts import Message, PromptRecord
from hyper_rl.data.episodes import episode_rows
from hyper_rl.data.experience import ExperiencePreparer, build_experience_batch
from hyper_rl.rollout.base import GenerationSettings


def _episode(sample, calls):
    """Use different sampled probabilities on each call to expose offset mistakes."""
    records = []
    for index, (prompt, action) in enumerate(calls):
        choice = {"token_ids": action, "finish_reason": "stop", "logprobs": {"content": [
            {"token_id": token, "logprob": -0.1 * (index + token)} for token in action]}}
        records.append({"ordinal": index, "request": {"messages": []},
                        "response": {"prompt_token_ids": prompt, "choices": [choice]}})
    return build_harness_call_trajectories(
        label="Codex", runner_name="codex", policy_version=3, sample_index=sample,
        prompt=PromptRecord("task", (Message("user", "test"),), metadata={"input_ids": torch.tensor([1])}),
        completion_records=records, reward=float(sample == 0), reward_components={}, max_episode_tokens=64, metadata={},
    )


def _batch(rows):
    """Construct the same tensors as uncompressed rollout."""
    return build_experience_batch(rows, 0.5, GenerationSettings(16, 1.0, 1.0, 0, True, 0, 2), {})


def _gradient(batch):
    """Use a causal prefix-dependent toy policy and the real GRPO objective."""
    algorithm = GRPOAlgorithm(GRPOConfig(kl_coef=0))
    prepared = ExperiencePreparer(algorithm).prepare(batch)
    parameter = torch.tensor(0.001, requires_grad=True)
    prefix = prepared.sequences[:, :-1].float().cumsum(dim=1)
    current = prepared.old_log_probs + parameter * prefix
    loss = algorithm.compute_actor_loss(current, prepared.old_log_probs, None,
                                        prepared.advantages, prepared.loss_action_mask)
    mean = loss.total_loss_sum / loss.valid_token_count
    mean.backward()
    return mean.detach(), parameter.grad


def test_compact_and_rewrite():
    """Five calls form three segments and preserve the original episode evidence."""
    first = _episode(0, [([1, 2], [3, 4]), ([1, 2, 3, 4, 5], [6])])
    second = _episode(1, [([1], [7]), ([1, 7], [8]), ([9, 10], [11])])
    raw = _batch(first + second)
    snapshot = raw.action_mask.clone()
    compact = compact_training_batch(raw, 5)
    assert episode_rows(compact.trajectories) == [[0], [1, 2]]
    assert compact.trajectories[0].metadata["original_action_spans"] == ((2, 4), (5, 6))
    assert compact.trajectories[1].metadata["original_call_indices"] == (0, 1)
    assert compact.trajectories[2].metadata["original_call_indices"] == (2,)
    assert [row.metadata["call_count"] for row in compact.trajectories] == [1, 2, 2]
    assert compact.action_mask[0].tolist() == [False, False, True, True, False, True]
    assert torch.equal(raw.action_mask, snapshot)
    assert raw.trajectories[0].metadata["call_count"] == 2
    assert torch.equal(raw.rollout_log_probs[raw.loss_action_mask], compact.rollout_log_probs[compact.loss_action_mask])
    assert torch.equal(raw.sequences[raw.action_mask], compact.sequences[compact.action_mask])
    torch.testing.assert_close(_gradient(raw), _gradient(compact))


@pytest.mark.parametrize("context", [[1, 2], [9, 2, 3], [1, 2, 4], [8]])
def test_non_prefix_stays_separate(context):
    """Retries, template edits, changed actions and summaries must keep separate rows."""
    raw = _batch(_episode(0, [([1, 2], [3]), (context, [6])]))
    assert compact_training_batch(raw, 2) is raw


def test_reject_incomplete_or_version_mixed():
    """Validate complete episodes before deriving segments."""
    rows = _episode(0, [([1], [2]), ([1, 2], [3])])
    raw = _batch(rows)
    with pytest.raises(ValueError, match="policy version"):
        compact_training_batch(replace(raw, trajectories=(rows[0], replace(
            rows[1], policy_version=4, worker_policy_version=4))), 2)
    with pytest.raises(ValueError, match="Incomplete"):
        compact_training_batch(replace(raw, trajectories=rows[:1]), 2)
    with pytest.raises(ValueError, match="optimizer"):
        compact_training_batch(raw, 1)
    mixed = replace(raw, mixed_policy_versions=True, worker_policy_version=None)
    assert compact_training_batch(mixed, 2) is mixed


def test_unsupported_evidence_preserves_input():
    """Never overwrite recomputed old probabilities or compact a batch after target preparation."""
    raw = _batch(_episode(0, [([1], [2]), ([1, 2], [3])]))
    anchored = replace(raw, old_log_probs=raw.old_log_probs + 0.1)
    assert compact_training_batch(anchored, 2) is anchored
    with pytest.raises(ValueError, match="target preparation"):
        compact_training_batch(replace(raw, advantages=torch.ones_like(raw.old_log_probs)), 2)


def test_missing_gateway_record_and_source_mismatch():
    """Missing evidence falls back, contradictory source identities fail closed."""
    rows = _episode(0, [([1], [2]), ([1, 2], [3])])
    metadata = dict(rows[1].metadata)
    metadata.pop("gateway_record")
    raw = _batch((rows[0], replace(rows[1], metadata=metadata)))
    assert compact_training_batch(raw, 2) is raw
    mixed = _batch((rows[0], replace(rows[1], metadata={**rows[1].metadata, "source": "other"})))
    with pytest.raises(ValueError, match="cross sources"):
        compact_training_batch(mixed, 2)
