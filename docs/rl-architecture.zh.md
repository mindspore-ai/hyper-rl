# Hyper-RL 架构与主项目边界

[English](rl-architecture.md) | **简体中文**

主项目负责模型、并行、优化器及 DCP；RL 负责算法、轨迹、奖励与训练调度。
本次重构保留独立发行包 `hyper_rl` 和顶层导入 `hyper_rl`，不改变主项目实现。

`train_rl.main → trainer/build.py` 是组装入口。
同步、分离异步和共卡异步循环位于 `trainer/`，分别持有明确的组件依赖，不继承通用角色运行时。
配置拆分为 schema、resolve、limits 和 validate；模型替换规则直接在本次 RL YAML 中声明。
数据合同在 `data/`，算法和角色在 `algorithm/`、`workers/`，生成在 `rollout/`，CPU 异步协议在 `async_runtime/`。

默认使用原生 vLLM。[统一执行](../hyper_rl/unified_execution/README.md)支持 Qwen3 在 A2、DeepSeek-V4.1 BF16 在 A5 上使用同一套 HP 模型进行同步训练与采样。
训练和推理按部署选择 IPC 或 HCCL，权重发布由 `hyper_rl/weight_sync/` 管理。Checkpoint 使用 schema 2。

详细顺序与状态合同见[运行时架构](../docs/architecture.zh.md)，
配置及验证入口见[功能导航](rl-navigation.zh.md)，开发边界见[RL 规则](../.agent/rules/hyper-rl.md)。
CPU 合同验证、设备短流程和学习效果应分别记录。
