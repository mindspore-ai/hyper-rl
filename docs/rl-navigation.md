# Hyper-RL Feature Navigation

**English** | [简体中文](rl-navigation.zh.md)

Paths are relative to the repository root.

| Feature | Configuration / entry point | Implementation | Validation |
| --- | --- | --- | --- |
| [Compute and storage meshes](architecture.md#compute-and-storage-meshes) | `train.world_size`, `train.accelerator`, `train.fsdp_config` | `hyper_rl/config/parallel.py` | `tests/ut/trainer/test_parallel.py` |
| Construction and support matrix | `scripts/train_rl.py`, this run's YAML | `hyper_rl/config/loader.py`, `hyper_rl/config/`, `hyper_rl/trainer/build.py` | `tests/ut/trainer/test_config_runtime.py` |
| Explicit replacement rules | `train.plan_overrides`, role overrides | `hyper_rl/config/resolve.py`, `hyper_rl/workers/adapters/qwen3.py` | `test_qwen3_master.py`, `test_moe_config.py` |
| Synchronous training | Default execution mode | `hyper_rl/trainer/sync.py` | `test_trainer_orchestration.py` |
| Disjoint asynchronous training | `async_training` | `hyper_rl/trainer/fully_async.py`, `hyper_rl/async_runtime/producer.py` | `tests/ut/fully_async/` |
| Colocated asynchronous training | `colocate_async` | `hyper_rl/trainer/colocate_async.py`, `hyper_rl/async_runtime/colocated.py` | `tests/ut/colocate_async/` |
| GRPO/PPO/GSPO | `algorithm.name` | `hyper_rl/algorithm/`, `hyper_rl/workers/actor.py`, `critic.py` | `tests/ut/algorithm/`, `policy/` |
| Probabilities, targets, and bootstrap | `old_log_prob_source`, algorithm requirements | `hyper_rl/workers/targets.py`, `hyper_rl/data/experience.py` | Target ordering, probability identity, and PPO tests |
| Shared optimizer and residency | `train.optimizer`, `train.fsdp_config`, `train.offload_during_rollout` | `hyper_rl/workers/engine/` | Optimizer precision, phase offload, and checkpoint tests |
| Dynamic batching / DP balance | Three token-budget types, `balance_dp_tokens` | `hyper_rl/workers/input/` | Batch budget, gradient, and row-order tests |
| Agent and actual trajectories | `agentic`, examples | `hyper_rl/agentic/`, `hyper_rl/data/` | `tests/ut/agentic/`, `data/` |
| Native-vLLM | `model_implementation: native` | `hyper_rl/rollout/vllm.py`, `vllm_plugin.py` | Rollout runtime, plugin, and sampler tests |
| full_gather IPC/HCCL | weight_sync, deployment | `hyper_rl/weight_sync/` | Transaction, transport, worker, and MoE mapping tests |
| RM | `reward_model` | `hyper_rl/reward_model/runtime.py` | `tests/ut/reward_model/` |
| Teacher / OPD / MOPD | `distillation` | `hyper_rl/distillation/`, `hyper_rl/algorithm/distillation.py` | `tests/ut/distillation/` |
| MoE R3 | `train.router_replay.mode` | `hyper_rl/workers/adapters/router_*`, `hyper_rl/rollout/router_capture.py` | Router replay and MoE tests |
| [Save and resume](architecture.md#checkpoints-and-recovery) | `train.checkpoint`, `rollout.vllm.sleep_level` | `hyper_rl/trainer/checkpoint.py`, `hyper_rl/trainer/sync.py`, `hyper_rl/weight_sync/publication.py`, `hyper_rl/async_runtime/protocol.py` | `tests/ut/trainer/test_checkpoint.py`, `tests/ut/trainer/test_trainer_orchestration.py`, async recovery tests |
| [DeepSeek-V4.1 BF16 · A5](../hyper_rl/unified_execution/models/deepseek_v41/README.md) | `examples/gsm8k/configs/deepseek_v41_unified_*npu.yaml` | `hyper_rl/unified_execution/models/deepseek_v41/` | `tests/st/_deepseek_v41_moe_graph.py` |
| [Qwen3 Dense/MoE · A2](../hyper_rl/unified_execution/models/qwen3/README.md) | `examples/consistency/configs/` | `hyper_rl/unified_execution/models/qwen3/` | `tests/ut/unified_execution/test_unified_ep.py` |
| [Qwen3 PIK 梯度](../hyper_rl/unified_execution/models/qwen3/README.md#pik-固定全局规约树) | TP > 1 | HyperParallel 的 PIK 负责非 SP 的 dY 求和，SP 按序列轴收集梯度 | `tests/ut/unified_execution/test_row_parallel_linear.py`、`tests/st/_context_parallel_model.py` |
| [R = O = T](../hyper_rl/unified_execution/README.md) | `consistency.mode: batch_invariant` | `hyper_rl/unified_execution/training/audit.py` | `examples/consistency/scripts/run_consistency.py --audit-actions` |

[System tests](../.jenkins/README.md#3-门禁触发与测试命令) · [Runtime architecture](architecture.md) · [vLLM deployment](vllm_rollout.md)
