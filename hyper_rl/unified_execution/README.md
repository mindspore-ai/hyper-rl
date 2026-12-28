# Ascend BF16 训推一致性

[选择配方](#选择配方) · [运行与验收](#运行与验收) · [执行流程与代码入口](#执行流程与代码入口) · [新模型接入](#新模型接入与验收) · [构建补丁](#构建补丁) · [排查位差](#排查位差)

在同步 GRPO 中，同一个动作在采样时可能只执行一次 Decode，训练时却要随整段序列一起计算。
Hyper-RL 让训练角色和 vLLM worker 各自构建 HyperParallel（HP）模型，在同一策略版本、同一前缀和逻辑位置上，逐位比较实际采样动作的三份 FP32 logprob。

| 记号 | 来源 | 采集时机 |
| --- | --- | --- |
| R | vLLM 原始分数 | 生成动作时，保留采样变换前的分数 |
| O | Actor 无梯度重算 | 使用实际生成的 token，在参数更新前独立评分 |
| T | Actor 可微前向 | 取 GRPO 损失实际使用的分数 |

| 模型手册 | 生产设备 | 主要实现 |
| --- | --- | --- |
| [Qwen3 Dense 与 MoE](models/qwen3/README.md) | A2，已验证 Ascend 910B4 | HP 替换计划、FlashAttention V4、PIK、训练 CP 和推理 PCP |
| [DeepSeek-V4.1](models/deepseek_v41/README.md) | A5，训练与推理都要求 Ascend 950 | HP 原生 checkpoint、压缩稀疏 Attention、MC2、Engram |

## 选择配方

从完整 YAML 开始。表中的卡数指总设备数，跨节点时按集群启动器分配。`torchrun` 只启动训练进程，Hyper-RL 负责启动 vLLM。

| 模型与入口 | 训练 | 推理 | 使用场景 |
| --- | --- | --- | --- |
| [Qwen3-4B 双卡](../../examples/consistency/configs/qwen3_4b_rl.yaml) | TP2、SP | TP2 | 完整 Dense 权重，两步验收 |
| [Qwen3-4B 八卡](../../examples/gsm8k/configs/qwen3_4b_gsm8k_unified_50step.yaml) | TP1、稠密分片 8 | DP4、TP2 | 跨 TP 的长配方 |
| [Qwen3-30B-A3B 前四层](../../examples/consistency/configs/qwen3_moe_4l_rl.yaml) | TP4、SP、EP4 | DP2、TP2、EP4 | 四卡检查静态图和权重发布，另有 [CP/PCP 配方](../../examples/consistency/configs/qwen3_moe_4l_cp_rl.yaml) |
| [Qwen3-30B-A3B 完整模型](../../examples/gsm8k/configs/qwen3_30b_a3b_gsm8k_unified_16npu.yaml) | TP2、EP8 | DP8、TP2、EP16 | 16 卡配方，单机四卡结果不能代替此项验收 |
| [DS4.1 Ascend 950 双卡](../../examples/gsm8k/configs/deepseek_v41_unified_2npu.yaml) | DP2、EP2、VP1 | DP2、EP2 | 共卡，IPC，休眠 Level 1 |
| [DS4.1 Ascend 950 四卡](../../examples/gsm8k/configs/deepseek_v41_unified_4npu.yaml) | 0、1 卡，DP2、EP2 | 2、3 卡，DP2、EP2 | 分卡，HCCL，训练进程数为 2 |
| [DS4.1 Ascend 950 八卡](../../examples/gsm8k/configs/deepseek_v41_unified_8npu.yaml) | DP2、CP4、EP8、VP8，稠密分片 8 | DP8、EP8 | 共卡，IPC，休眠 Level 2 |

训练逻辑 DP 由 HP 根据训练进程数和计算网格推导。EP、VP 复用已有设备，`train.fsdp_config` 单独描述参数分片。分卡时仅向训练进程暴露训练卡，在 `rollout.vllm.visible_devices` 指定推理卡。

### 配置两端的算子

三个模型共用 `consistency` 区块。以 Qwen3-30B-A3B 为例，完整 YAML 还包含模型路径、HP 替换计划、调度和发布设置。

```yaml
consistency:
  schema_version: 1
  mode: batch_invariant
  attention_backend: flash_attention_npu_v4
  moe_backend: all_gather
  batch_invariant:
    provider: torch_npu_level3
    fill_uninitialized_memory: false
```

| `model.name` | `attention_backend` | `moe_backend` 选择 | HP 训练组件 |
| --- | --- | --- | --- |
| `qwen3` | `flash_attention_npu_v4` | `none` | GQA、PIK 行投影，普通 MLP |
| `qwen3_moe` | `flash_attention_npu_v4` | EP1 为 `local`，EP>1 默认 `all_gather`，可选 `all_gather_rs` | GQA、PIK、HP GroupedExperts，两端共用专家 FFN |
| `deepseek_v41` | `sparse_flash_mla` | EP1 为 `local`，EP>1 为 `mc2` | HP 融合工厂，EP1 用 GMM，推理多卡用 MC2 和 HP GMM |

`moe_backend` 指定推理专家执行方式。DS4.1 的值必须与增量目录 `config.json` 一致。Qwen3 经 `rollout.vllm.expert_parallel_size` 指定 HP 分片，不打开 vLLM 自己的专家切分。DS4.1 多卡由 vLLM 建立 DP=EP 的通信组，需要 `enable_expert_parallel: true`。

- Qwen3 使用 `train.plan_overrides` 显式声明替换。`num_leaves: auto` 在训练和推理构建之前共同解析。`all_gather_rs` 只用于推理 TP>1、SP 关闭、EP 包含多个完整连续 TP 组的配置。它减少结果回传范围，对专家输入的收集量没有影响。
- DS4.1 使用 `model.training_backend: deepseek_v41_ascend_bf16`、`model.indexer_backend: cann` 和 `train.plan_overrides: []`。`model.engram_storage: shared_host` 让同机训练 VP 和推理 UVA 共享冻结大表，`device` 可用于对照。完整 Decode 图选择 `FULL_DECODE_ONLY`、`mode: 0`、至少一次预热，关闭异步调度和嵌套 MoE 局部图。
- 所有数值配方均设 `rollout.vllm.batch_invariant: false`，不要设置 `VLLM_BATCH_INVARIANT=1`。[数值策略](batch_invariant.py)在两个角色中设置 TorchNPU Level 3。`sleep_level` 控制内存生命周期，与数值确定性等级无关。

## 运行与验收

1. 按 [SWR 指南](../../docker/README.zh.md#从华为云拉取镜像)拉取 A5 或 A2 镜像。镜像已包含[固定版本的 HP wheel](../../.artifacts/manifest.json)、vLLM 插件和设备算子。训练、服务和 worker 加载同一份 Hyper-RL。
2. 首次运行按[双卡示例](../../docker/README.zh.md#双卡运行与验收)挂载目录。Qwen3 按[示例](../../examples/consistency/README.md)准备权重与数据，前四层 MoE 可用[裁剪脚本](../../examples/consistency/scripts/prepare_checkpoint.py)生成。DS4.1 先准备 [HP 训练目录与分页推理目录](models/deepseek_v41/README.md#模型目录与配方)。
3. 确认 YAML 中的本机路径、服务端口、可见设备和输出目录。在仓库根目录运行以下示例之一。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
recipe=examples/consistency/configs/qwen3_4b_rl.yaml
torchrun --standalone --nproc-per-node=2 examples/consistency/scripts/run_consistency.py \
  "$recipe" --audit-actions --report /results/qwen3_4b/consistency.json
```

同一入口也可验证 DS4.1 八卡共卡训练。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HCCL_BUFFSIZE=384
recipe=examples/gsm8k/configs/deepseek_v41_unified_8npu.yaml
torchrun --standalone --nproc-per-node=8 examples/consistency/scripts/run_consistency.py \
  "$recipe" --train.max_steps=2 --audit-actions --report /results/ds41/consistency.json
```

[验收脚本](../../examples/consistency/scripts/run_consistency.py)默认比较 R 与 O 的最大和平均绝对差。
加入 `--audit-actions` 后，[审计钩子](training/audit.py)在优化器更新前逐项检查 R、O、T 的 FP32 位模式。
每个 CP rank 只检查本地损失掩码内的动作，跨卡只汇总计数。TP 副本都参与检查，报告对重复计数去重。

- 审计要求每步记录诊断、`old_log_prob_source: actor`、`logprobs_mode: raw_logprobs`、每次采样只更新一次。
- 核对报告中的 `passed` 和 `audit_actions` 均为真，每步 `audited_actions == log_probs_valid_tokens > 0`、`bit_mismatches == 0`、`sampled_version == step - 1`。同时确认权重发布成功、所有 worker 正常退出和启动器返回零。
- 常规训练使用 `scripts/train_rl.py`。性能测试关闭审计，排除图捕获和预热，分别统计生成、重算、更新、权重发布与整步耗时。训练效果另查奖励分布、梯度及更新后重采样的结果。

### 已验证范围

- [Qwen3 A2 验收](models/qwen3/README.md#支持范围与验收)覆盖完整 4B 和 30B-A3B 前四层，包括不同 TP 度及 CP/PCP 的组合。
- [DS4.1 A5 验收](models/deepseek_v41/README.md#验收范围)覆盖四层合成文本模型、完整 Decode 图、共卡与分卡发布，以及 Level 2 周期存档与恢复。

## 执行流程与代码入口

```mermaid
flowchart TB
    C["配置、模型注册、拓扑"] --> P["校验执行计划和指纹"]
    P --> A["HP Actor 和 Reference"]
    P --> V["vLLM 注册的 HP worker"]
    V --> S["分页 Attention、专家通信、图回放"]
    S --> R["采样动作、原始分数 R、策略版本 v"]
    R --> O["Actor 无梯度重算 O"]
    A --> O
    O --> T["同版本的可微前向 T 与 GRPO 损失"]
    T --> U["反向和一次更新"]
    U --> W["发布可变权重并失效旧缓存"]
    W --> V
```

| 职责 | 从哪里读 | 哪些模型使用 |
| --- | --- | --- |
| 模型注册与执行计划 | [注册表](models/registry.py)、[执行契约](contract.py)、[替换计划](execution_plan.py) | 各模型共用注册与计划校验。模型声明在各自的 `registration.py`，注册阶段不加载设备运行时 |
| 训练角色绑定 | [Trainer](../trainer/build.py)、[绑定入口](training/bindings.py)、[数值策略](batch_invariant.py) | Actor 与 Reference 共用数值检查。注册表按需加载 [Qwen3 训练适配](models/qwen3/training.py)，DS4.1 的融合组件由 [HP 训练工厂](models/deepseek_v41/training.py)直接选择 |
| 动作审计 | [audit.py](training/audit.py) | 跨模型共用，仅由验收脚本按需安装 |
| HP 模块装配 | [模块目录](modules/)、[算子目录](ops/) | 模块适配 HP 的参数、布局和前向接口。算子实现依赖具体的张量格式和设备能力 |
| vLLM 运行时 | [插件入口](vllm/entrypoints.py)、[并行上下文](vllm/parallel_context.py)、[V4 后端](vllm/backend_v4.py)、[PCP 评分](vllm/pcp_log_probs.py) | 注册时按需解析模型。并行组、调度元数据和缓存由运行时提供，模型按配方选用适配器 |
| Qwen3 推理 | [建模](models/qwen3/builder.py)、[worker](models/qwen3/rollout.py)、[分页 GQA](models/qwen3/paged_attention.py)、[路由专家](models/qwen3/moe.py) | 从 Actor 原始计划构建推理副本，按调度行拼接请求，EP>1 时使用 AllGather 专家后端 |
| DS4.1 推理 | [worker](models/deepseek_v41/rollout.py)、[增量解码](models/deepseek_v41/attention.py)、[DP 有效行](models/deepseek_v41/schedule.py) | 直接加载 HP checkpoint。每步刷新本地有效行，空队列仍参加 MC2 通信 |
| 权重更新 | [发布流程](../weight_sync/transfer.py)、[Qwen3 加载器](models/qwen3/weight_loader.py)、[DS4.1 发布](models/deepseek_v41/README.md#在正式-synctrainer-中按桶发布) | 从训练分片恢复逻辑参数，按推理侧归属原地写入图引用的地址，全部确认并清除旧缓存后恢复采样 |

## 新模型接入与验收

从 HP 已能训练的模型开始。先确定目标设备、精度、模型版本和训练与推理拓扑。用一份可重放样本逐步核对权重、算子、并行通信和更新后的输出。已有组件的证据只覆盖当时的张量布局、舍入顺序和设备实现。

### 选择模型接入方式

| 要解决的问题 | Qwen3 的做法 | DS4.1 的做法 |
| --- | --- | --- |
| 如何构建两端模型 | [构建器](models/qwen3/builder.py)复用 HP 模型和训练替换计划，按推理拓扑切分 | [训练工厂](models/deepseek_v41/training.py)和[推理工厂](models/deepseek_v41/builder.py)从 HP 配置构建，共用融合组件选择 |
| 哪些信息由模型声明 | [注册声明](models/qwen3/registration.py)提供 GQA、行投影、专家路径及角色绑定 | [注册声明](models/deepseek_v41/registration.py)提供 HP checkpoint 注册函数、架构名和 MC2 后端 |
| 如何加载与刷新参数 | 通过 HF 逻辑名称恢复融合 QKV 和专家投影，按本地分片原址写入 | 保留 HP 参数名，发布可变参数，恢复时分别核验冻结的 Engram 表 |
| 如何接入 vLLM | 在 HP GQA 内替换分页 Attention 核心，沿用原生调度与缓存写入 | 按调度结果更新窗口、压缩 KV、索引页和跨步状态，复用 HP 稀疏 Attention |

1. 在 `models/<family>/registration.py` 中声明 `FAMILIES`。[注册表](models/registry.py)按目录发现声明，检查模型名、架构名及 MoE 后端。使用字符串记录运行时符号，让读配置的进程可以不加载 Torch、vLLM 和设备扩展。
2. 训练端在 RL 配方中声明替换计划或选择模型工厂。[公共绑定](training/bindings.py)通过 `training_binding` 按需调用模型适配。[vLLM 插件](../rollout/vllm_plugin.py)按模型注册架构或调用 `checkpoint_registration`。新增模型要同时核对配置校验、并行域、加载器和发布入口。
3. 记录每个逻辑参数及影响前向的持久状态在各 rank 的位置。覆盖 QKV 头序、Gate/Up 排列、专家编号、词表补齐、共享参数、路由偏置和缩放量。每个目标切片由一个加载器负责。推理若使用预打包副本，发布时也要刷新图引用的存储。
4. 冷启动和在线发布各检查一次。用非零更新确认参数实际变化，核对接收者、策略版本、前缀失效和唤醒后的首个请求。中途失败时，保持请求暂停，恢复到同一完整版本后再开放服务。

[契约指纹](contract.py)能发现两端配置漂移。[结构校验](models/structure.py)核对实际模块、逻辑形状、参数别名和前向归属。分页适配、融合和图捕获可能在结构校验后发生，需要从运行中的 worker 确认最终选择的实现。

### 定位最早的前向差异

保留 checkpoint、策略及 tokenizer 版本、提示和实际回答的 token ID、绝对位置、文档边界、动作掩码、原始采样分数与 dtype。按相同 token 回放，避免采样随机数改变后续上下文。至少准备短请求、跨页长请求和同一请求单独及混批运行的样本。

| 路径 | 固定输入下怎样比较 | 常见首个差异 |
| --- | --- | --- |
| Decode | 逐步读取同一前缀，记录实际动作对应的 R | 位置偏移、KV 写回、递归状态、采样前后概率口径 |
| Prefill | 回放同一续写，改变分块边界、混批顺序和前缀命中 | 尾块规约、因果掩码、页映射、缓存精度 |
| Actor 重算 | 使用发布前的同版权重，恢复全局位置并计算 O | next-token 移位、补齐、文档边界、词表归一化 |
| 训练前向 | 保持 autograd，读取损失入口的 T，再跑非零反向 | 训练专用融合、激活重算、梯度同步和损失缩放 |

先在能运行的最小拓扑上比较四条路径。若模型过大，可先裁层并保留专家、头数和状态维度。定位首个分歧 token 后，按层保存投影、位置编码、Attention、路由槽位、残差和词表 logits。记录张量的形状、步长、累加类型及内核。只在诊断进程替换首个不同的中间结果，检查它能否解释后续分差。

例如 DS4.1 的 [Indexer](models/deepseek_v41/README.md#连续-kv-与分页-kv) 在输入完全相同时，单行和双行的加权求和顺序也可能改变 TopK 边界。只测完全同分会漏掉这种情况。新模型复用算子时，应同时检查主体块、尾块、近同分和不同批次形状。

### 扩展并行与图执行

| 变化 | 需要固定的语义 | 对照方法 |
| --- | --- | --- |
| TP、SP | 投影的全局 K 维分块、子树精度、最终转换与序列行归属 | 改变 TP 度或 SP 开关，分别比较行投影和整层输出 |
| DP、FSDP | 逻辑样本、参数分片、有效 token 数和损失分母 | 重新分配样本，核对副本权重、梯度平均和同一条请求的输出 |
| CP、PCP | 绝对位置、可见 KV 前缀、掩码和跨段标签 | 分别只开训练 CP、只开推理 PCP，再测目标组合。空 rank 仍参加必要通信 |
| EP | 全局专家编号、TopK 槽位、权重精度与合并次序 | 固定路由及非均匀分数，逐槽比较，再恢复真实 router。覆盖偏斜、空来源和跨 PCP 专家组 |

在目标机器先记录原生 vLLM 实际调用的组件。若原生路径的 Prefill 与 Decode 已一致，逐层对照 HP，优先保留验证通过的实现。若原生路径自身随分块分叉，先修正导致分差的算子。替换训练计算时，用独立参考验证输入与参数梯度，并记录容差。

尽早在 eager 基线后捕获最小图。改变输入、长度、路由和权重，确认实际回放、新版本读取、图档位边界及大批次回退。图内通信使用全组一致的缓冲上界，设备计数决定有效行。容量边界的上下各一行都要检查。仅有图捕获日志时，单独记录回放尚未确认。

### 性能与上线范围

在相同资源、权重和请求分布下分别对照原生服务与上一个已验收版本。固定 EOS 策略、并发或到达率、缓存命中比例、KV 配额、图档位及 CPU 线程。预热后关闭审计和 profiler，重复测量并单列冷启动与图捕获开销。优化单个算子后，还要计入布局转换、通信和图断点的成本。

| 负载 | 记录指标 |
| --- | --- |
| 短提示、小批量 Decode | 成功返回的有效输出 token/s、每个输出 token 用时、p95 和 p99 延迟 |
| 长短请求混排 | 满足时限的请求数/秒、排队时长、超时率、峰值 HBM |
| 长 Prefill 与前缀复用 | 首 token 延迟、后续 token 延迟、各卡缓存容量、命中和未命中的差异 |
| 持续训练 | 每步耗时、有效训练 token/s、权重发布时间、休眠唤醒和恢复后的错误率 |

验收记录注明模型层数、权重来源、精度、设备和软件版本、双侧拓扑、有效动作数、首个分差、非零梯度、发布确认和退出状态。完整模型和目标负载需要单独验收。缺少业务预算时报告实测曲线和未覆盖范围。出现分差、混合版本或性能回退时，保留触发输入，并回到上一份已验证的配方和匹配权重。

从仓库根目录运行 `python -m pytest -q tests/ut/unified_execution` 检查契约。真机验证见 [Qwen3 实验矩阵](../../examples/consistency/README.md#配置与验证矩阵)和 [DS4.1 单机验收](models/deepseek_v41/README.md#验收范围)。

### 设计参考

- [TorchTitan 与 vLLM](https://vllm.ai/blog/2025-11-10-bitwise-consistent-train-inference)和 [TitanRL](https://github.com/pytorch/torchtitan/tree/90ae735851d35b2e52b6740719ab9f7ba1ebed04/torchtitan/hyper_rl)讨论训练与推理共享前向计算和模型定义。
- [IsoExec](https://github.com/zanderjiang/SkyRL-IsoExec)可用于对照不同执行位置的实现声明和运行时契约。
- [LongCat 技术说明](https://longcat.ai/blog/longcat-2.5)介绍完整 K 维计算和 KV 分块的取舍。[XoRL 组件分析](https://kiddyboots216.github.io/mismatch/)提供专家贡献和递归状态对照的例子。

## 构建补丁

[补丁清单](patches/__init__.py)按上游版本记录应用顺序。`python -m hyper_rl.unified_execution.patches` 列出组合。
[检查命令](patches/__main__.py)验证目标文件并执行 `git apply --check`。模型导入和检查命令都不会修改第三方包。

| 对象 | 使用条件 | 构建入口 |
| --- | --- | --- |
| Qwen3 FlashAttention V4 | 固定行求和顺序，使用 `flash_attn_npu-0.5.0+hpbi1` | [Docker 构建补丁 wheel](../../docker/README.md#构建-v4-补丁-wheel) |
| DS4.1 MegaGate | Ascend 950 BF16 路由前反向 | [构建 mega-gate-950](models/deepseek_v41/README.md#950-megagate) |
| DS4.1 Lightning Indexer V2 | Ascend 950 BF16，统一单行和双行的多头加权归约 | [构建 indexer-950](models/deepseek_v41/README.md#950-lightning-indexer-v2) |
| vLLM 0.30 单 API 和多 API | 正常停服时先取消空闲输出任务，基准提交 `ced6857a` | [vllm-shutdown](patches/vllm/runtime/idle-shutdown.patch) |

### vLLM 停服顺序

SWR 发布镜像已包含此补丁。自行准备 vLLM 0.30.0 时，在与部署版本一致的干净源码副本上应用 [vllm-shutdown](patches/vllm/runtime/idle-shutdown.patch)。`VLLM_SOURCE` 指向包含 `vllm/v1/engine/async_llm.py` 的根目录。基于旧补丁部署过的环境应从干净副本重建。以下命令校验并修改该副本。

```bash
set -e
shutdown_patch=$(python -m hyper_rl.unified_execution.patches vllm-shutdown --check "$VLLM_SOURCE")
git -C "$VLLM_SOURCE" apply "$shutdown_patch"
```

让 API 服务和 worker 加载同一份已打补丁的 vLLM。可用 `python -c 'import vllm; print(vllm.__file__)'` 核对实际导入路径。[Qwen3 四卡 Docker 示例](../../examples/consistency/scripts/run_qwen3_moe_consistency_docker.sh)在临时容器内应用补丁，宿主机环境保持原样。

关闭引擎时，输出队列任务被取消，可能向队列写入 `EngineDeadError`。单 API 的引擎管理进程和多 API 的子进程共用以下顺序。

1. HTTP 服务收到明确的停服信号后，先停止监测引擎存活状态的看门狗，避免它把主动取消输出任务当作引擎故障，提前关闭 HTTP 服务。
2. 若引擎健康且无未完成请求，`AsyncLLM.shutdown()` 先取消输出消费者，再关闭引擎。仍有请求待处理或引擎已报错时，继续按原有顺序排空或传播异常。
3. 引擎客户端完成清理后，启动器通知 HTTP 服务退出。运行期间的看门狗、异常日志和错误传播保持启用。

排查退出问题时，先确认最后一次权重发布和[分卡 HCCL 释放](../../docs/vllm_rollout.md#closing-a-weight-publication-group)，再检查各组 worker 的退出消息、API 日志和启动器退出码。生成期间出现 `EngineDeadError` 时，优先查看对应 worker 的首个错误。仅凭 `CONSISTENCY_PASS` 无法判定服务是否正常退出。

## 排查位差

| 现象 | 首先核对 |
| --- | --- |
| 模型尚未启动就报错 | 注册名与 `model.name`、两端分片度、组件选择、checkpoint 元数据、实际加载的算子和 wheel |
| 第一次 Prefill 正常，分块或 Decode 后出现位差 | 按请求恢复绝对位置，检查页表、缓存命中长度、SWA 计算块及 [TopK 边界的分数和入选键](models/deepseek_v41/README.md#连续-kv-与分页-kv) |
| 更换 TP、EP 或加入另一条请求后出现位差 | PIK 叶数、TP 副本归属、空来源是否参与通信、加权顺序和权重版本 |
| 更新后第一条请求开始偏离 | 桶确认、权重原址写入、派生权重刷新、旧前缀失效和休眠后映射 |
| 报告有零差值却没有学习 | 确认实际动作非空、独立重算、组内奖励有差异、梯度非零且参数发生变化 |
