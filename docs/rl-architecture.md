# Hyper-RL Architecture and Main-Project Boundaries

**English** | [简体中文](rl-architecture.zh.md)

The main project owns models, parallelism, optimizers, and DCP; RL owns algorithms, trajectories, rewards, and training scheduling.
This refactor retains the separate `hyper_rl` distribution and top-level `hyper_rl` import without changing main-project implementations.

`train_rl.main → trainer/build.py` is the assembly entry point.
Synchronous, disjoint asynchronous, and colocated asynchronous loops reside in `trainer/`, each with explicit component dependencies rather than inheriting a generic role runtime.
Configuration is split into schema, resolve, limits, and validate; model replacement rules are declared directly in this run's RL YAML.
Data contracts reside in `data/`, algorithms and roles in `algorithm/` and `workers/`, generation in `rollout/`, and CPU asynchronous protocols in `async_runtime/`.

Native vLLM is the default. [Unified execution](../hyper_rl/unified_execution/README.md) shares the HP model between synchronous training and rollout for Qwen3 on A2 and DeepSeek-V4.1 BF16 on A5.
The `hyper_rl/weight_sync/` package publishes weights over IPC or HCCL according to deployment. Checkpoints use schema 2.

See the [runtime architecture](../docs/architecture.md) for detailed ordering and state contracts,
[feature navigation](rl-navigation.md) for configuration and validation entry points, and [RL rules](../.agent/rules/hyper-rl.md) for development boundaries.
Record CPU contract validation, short device flows, and learning outcomes separately.
