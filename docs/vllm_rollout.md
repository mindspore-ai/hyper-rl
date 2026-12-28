# vLLM Rollout

**English** | [简体中文](vllm_rollout.zh.md)

## Scope

Native vLLM is the default. [Unified execution](../hyper_rl/unified_execution/README.md) registers the HP model with vLLM.
Use [Qwen3 on A2](../hyper_rl/unified_execution/models/qwen3/README.md) or [DeepSeek-V4.1 BF16 on A5](../hyper_rl/unified_execution/models/deepseek_v41/README.md) with the matching [0.30 runtime](../docker/README.md).
The plugin entry point is `hyper_rl.rollout.vllm_plugin:install_runtime_hooks`, which installs weight synchronization, tool evidence, and partial service.
Version-sensitive private lifecycle hooks must match supported vLLM/vLLM-Ascend combinations; unknown versions fail explicitly.

## Qwen3-30B-A3B

Native MoE uses the HP replacement rules declared in this run's YAML and native rollout. Existing constraints such as GRPO, colocation, and disabled EPLB remain; MoE PPO and disjoint deployment are unsupported.
full_gather reconstructs per-expert checkpoint weights from GroupedExperts shards and updates target storage through native layerwise reload.
Receivers retain independent tensors to prevent dangling references after bucket release; acknowledgments must cover every DP×TP worker.

<!-- markdownlint-disable-next-line MD033 -->
<a id="moe-r3-路由重放"></a>

### MoE R3 Router Replay

`train.router_replay.mode: R3` enables expert capture and Actor replay; the default is `disabled`.
See the [MoE guide](moe_code_agent.md#moe-r3) for detailed scope.

## Ownership

All training ranks participate in parameter gathering; the coordinator rank manages the shared HTTP control endpoint.
Workers acknowledge versions after actual loading completes; a DP engine return value cannot replace acknowledgment from every physical worker.
Configuration validation distinguishes colocated device mappings from disjoint device sets and verifies endpoint consistency across training ranks.

## Requests and Admission

Requests must carry a committed policy version. After pausing admission, wait for active requests to finish or pause them through the partial protocol before updating parameters.
Token IDs, raw logprobs, worker version, and optional routing traces return together; tool/observation tokens do not become model actions.

## Policy Lifecycle

Rollout wakes only after training releases shard and optimizer residency. Publication failure neither wakes the KV cache nor commits a version.
Admission resumes only after loading, cache handling, and committed-version checks all succeed.
Synchronous colocated Level 2 jobs [stage periodic checkpoints](architecture.md#checkpoints-and-recovery)
while the transferred weights are resident and KV storage is still asleep.
Restart recovery begins with the new process's actual state and republishes Actor; an old checkpoint version does not prove that new workers have loaded it.

## Weight Synchronization

`WeightPublisher` directly implements streaming full_gather, without a strategy-selection layer around a single implementation.
Colocation uses IPC; disjoint deployment uses HCCL. Transfer one bucket at a time and release it after acknowledgment; an oversized parameter occupies its own bucket.
Bucket plans cache only names and layouts, not fully gathered parameters; tied weights and MoE mappings retain their respective native loading semantics.
The old `direct_reshard` configuration and RPCs have been removed.

### Closing a weight publication group

In disjoint deployments, Trainer rank 0 and the rollout workers share a stateless HCCL communicator.
The [HCCL transport](../hyper_rl/weight_sync/hccl.py) checks membership and bucket receipts across every DP engine.
On shutdown it closes the producer concurrently with the [worker close RPC](../hyper_rl/weight_sync/vllm_worker.py).
The controller checks that every receiver acknowledged the same group exactly once before stopping the API server.
The log entry `Closed packed HCCL group` records the number of confirmed receivers. Runs that never created
a group skip this step. Colocated IPC keeps its existing buffer lifetime through worker shutdown.

If a group fails to close or a reply is missing, the trainer still attempts to stop the server and clean up the
distributed runtime. A release failure reaches the caller. An existing training error stays primary.
The transport avoids repeating a native destroy after an uncertain result. The close RPC has a 90-second wait
limit, subject to the configured HTTP timeout. Native device synchronization follows the backend's own timeouts.

Check the launcher exit status and worker teardown messages as well as the final policy version.
The [vLLM 0.30 shutdown patch](../hyper_rl/unified_execution/README.md#vllm-停服顺序)
stops the engine watchdog once the HTTP server receives an explicit shutdown signal.
This keeps the watchdog from closing HTTP while the engine manager is still joining workers.
The patch cancels the output consumer before queue teardown when the engine is healthy and no requests remain.
It covers both the API process owning the engine manager and API children without a manager.
Pending requests and detected engine failures keep the original shutdown order.
Investigate any `EngineDeadError` during generation at the worker that first failed.

## Configuration

```yaml
rollout:
  engine: vllm
  vllm:
    model_implementation: native
    weight_sync:
      strategy: full_gather
      bucket_size_mb: 128
```

This illustrates fields only; launch with a complete example configuration declaring the model, data, algorithm, and devices.
Use the [runtime installer](installation.md) and check that the service loads the same plugin and checkout as training.

## Validation Status

CPU unit tests validate transaction ordering, failure propagation, parameter content, single-bucket memory lifecycles, and recovery protocols.
NPU training, actual IPC/HCCL, MoE, vLLM graph capture, and long-term learning must each be accepted separately on explicitly allocated devices.
Historical device results do not automatically establish that device paths pass after this refactor.

## Change Gates

Do not make tests pass by disabling probability recording, relaxing version checks, or skipping worker acknowledgments.
Entry points, configuration, plugins, and receivers must migrate together; see the [architecture](architecture.md) for the complete contract.
