# Qwen3 在 Ascend 910B 上的 BF16 训推一致性

[通用指南](../../README.md) · [运行环境](#运行环境) · [模型构建](#模型构建与职责归属) · [训练 CP](#训练-attention-与-cp) · [推理 PCP](#推理-attention-与-pcp) · [MoE](#moe-与专家并行) · [权重发布](#权重加载与在线发布) · [验收范围](#支持范围与验收)

Qwen3 Dense 和 Qwen3-MoE 的生产路径使用 Ascend A2，已在 910B4 验证。Actor 和 vLLM worker 各自构建 HyperParallel（HP）模型。训练使用连续或变长 Attention，推理沿用 vLLM 调度和分页缓存。两端在同一版本、相同前缀和相同逻辑位置上比较实际采样动作的原始 FP32 分数。

## 运行环境

按 [SWR 指南](../../../../docker/README.zh.md#从华为云拉取镜像)选择 `DEVICE=a2`，拉取 `swr.cn-east-3.myhuaweicloud.com/huawei-hyper-rl/hyper-rl:0.30.0-a2-hp55584f6d`。可直接运行 [Qwen3-4B 双卡验收](../../../../docker/README.zh.md#双卡运行与验收)。
已验证的 ARM64 环境为 CANN 9.2.1、PyTorch 2.10.0、torch-npu 2.10.0.post7、vLLM 和 vLLM-Ascend 0.30.0、Transformers 5.14.1、[HP 55584f6d](../../../../.artifacts/manifest.json)。
两端加载带固定行规约补丁的 `flash_attn_npu-0.5.0+hpbi1`。参阅[镜像与 wheel 校验](../../../../examples/consistency/README.md#本地复现)、[V4 构建方法](../../../../docker/README.md#构建-v4-补丁-wheel)和[服务停服补丁](../../README.md#vllm-停服顺序)。

[V4 入口](../../ops/attention/flash_attention_v4.py)检查 910 版接口。950 扩展的独立实验仍有变长确定性反向和多 KV 头非连续缓存限制。DS4.1 的 [950 部署要求](../deepseek_v41/README.md#部署准备)只适用于该模型。

## 从配置到一次训练更新

从仓库根目录选择一份完整配方。先核对模型、tokenizer、数据路径、空闲设备、服务端口和输出目录。四层 MoE 保留原始专家和头数，使用[裁剪脚本](../../../../examples/consistency/scripts/prepare_checkpoint.py)准备权重。

| 配方 | 训练 | 推理 | 主要验证项 |
| --- | --- | --- | --- |
| [Qwen3-4B](../../../../examples/consistency/configs/qwen3_4b_rl.yaml) | TP2、SP | TP2 | 完整模型，Attention 和 MLP 行投影 |
| [Qwen3-30B-A3B 前四层](../../../../examples/consistency/configs/qwen3_moe_4l_rl.yaml) | TP4、SP、EP4 | DP2、TP2、EP4 | 不同 TP 度的专家所有权和发布 |
| [前四层 CP/PCP](../../../../examples/consistency/configs/qwen3_moe_4l_cp_rl.yaml) | TP2、SP、CP2、EP2 | DP1、TP2、PCP2、EP4 | 跨 CP 标签和跨 PCP 专家分片 |

以第三组为例，训练 CP 和推理 PCP 分别由 `train.accelerator.cp_size` 和 `rollout.vllm.context_parallel_size` 控制。机器上两端共用四张卡，推理 SP 关闭。已在容器内准备好依赖和权重时可运行

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
torchrun --standalone --local-addr=127.0.0.1 --nproc-per-node=4 \
  examples/consistency/scripts/run_consistency.py \
  examples/consistency/configs/qwen3_moe_4l_cp_rl.yaml \
  --audit-actions --report /results/qwen3-cp/consistency.json
```

[同步训练循环](../../../trainer/sync.py)先用当前策略生成回答。`targets.prepare()` 让 Actor 对原始 token 进行无梯度重算，`actor.update()` 使用相同策略做可微前向，之后才更新参数并发布新版本。[三路动作审计](../../training/audit.py)在更新前比较 R、O、T 的位模式，能区分正零和负零。固定同一条采样轨迹可以避免随机选词改变后续上下文。审计不保证跨拓扑梯度逐位相同。

## 模型构建与职责归属

| 阶段 | 代码入口 | 运行时检查 |
| --- | --- | --- |
| 配置与声明 | [模型注册](registration.py)、[契约](../../contract.py)、[执行计划](../../execution_plan.py) | `build_unified_payload()` 携带完整替换规则、数值策略和双侧拓扑。worker 重新解析并核验指纹 |
| Actor 和 Reference | [Qwen3 适配器](../../../workers/adapters/qwen3.py)、[公共绑定](../../training/bindings.py)、[训练接口](training.py) | 通过 `training_binding` 安装 V4 和专家适配，只有 Actor 记录原始结构 |
| 推理入口 | [vLLM 插件](../../../rollout/vllm_plugin.py)、[架构入口](entrypoints.py)、[worker](rollout.py) | 先建立[并行上下文](../../vllm/parallel_context.py)，PCP>1 时安装返回分数适配 |
| HP 推理副本 | [构建器](builder.py)、[结构检查](../structure.py) | 深拷贝训练计划，按推理侧 TP、SP、EP 设置布局。EP>1 时校验在注册表声明的专家类 |
| 分页与权重 | [GQA 桥接](paged_attention.py)、[V4 后端](../../vllm/backend_v4.py)、[权重加载器](weight_loader.py) | 结构核验后安装分页核心，按调度行读取前缀，在线发布原址刷新参数 |

训练和推理复用 HP 的模块替换和分片逻辑。Qwen3 的 [GQA 工厂](attention.py)负责头布局和权重转换，借助[共享 GQA 模块](../../modules/grouped_query_attention.py)选择本地或 CP 实现。`o_proj` 和稠密模型的 `down_proj` 使用 [PIK 行投影](../../modules/row_parallel_linear.py)。HP planner 将输出声明为已完成规约的布局，避免重复求和。

worker 在 `capture_training_structure()` 后绑定推理投影，编译前解析 RMSNorm、RoPE 和本地专家实现。HP decoder 接收调度行和逻辑位置，关闭 HF cache。worker 裁去对齐行，等 vLLM 选定评分行后再由 `compute_logits()` 调用 HP 词表头。

## Batch 与 TP/SP 的数值规则

### Level 3 与 Attention 补丁

[公共 Level 3 实现](https://github.com/mindspore-ai/hyper-parallel/blob/55584f6df180c3d4ce125c0d90e1e6decd394c9a/hyper_parallel/components/parallelism_invariant/utils/batch_invariant.py) 在训练进程和每个推理 worker 中分别安装、核验数值策略。
[RL 适配层](../../batch_invariant.py) 在初始化和核验时检查 vLLM 的全局补丁冲突。
默认关闭 `fill_uninitialized_memory`，但保留各算子的有效性掩码，两者含义不同。
不额外叠加 vLLM-Ascend 的全局 batch-invariant 补丁。

Attention 使用 [V4 适配](../../ops/attention/flash_attention_v4.py) 和
[canonical rowsum 补丁](../../../../docker/patches/flash-attn-npu-v4-canonical-rowsum.patch)，
使完整 KV tile 与尾块遵循同一 softmax 规约规则。只开 Level 3 不能代替这个补丁。

### PIK 固定全局规约树

[公共 PIK 算子](https://github.com/mindspore-ai/hyper-parallel/blob/55584f6df180c3d4ce125c0d90e1e6decd394c9a/hyper_parallel/components/parallelism_invariant/row_parallel_linear) 将矩阵乘法的全局 K 维划成固定数量的 leaf。
改变 TP 只改变 leaf 的归属，不改变 leaf 内的计算和全局二叉树。

配方默认使用 `num_leaves: auto`，配置解析时取 `G=max(训练 TP, 推理 TP)`，
并将同一个具体 G 写入训练计划和推理 payload，运行中保持不变。两侧 TP 必须是 2 的幂（包括 1），
且模型全局 K 必须可被 G 整除。例如 TP4/TP4 使用 G4，每 rank 一个 leaf，TP4/TP2 同样使用 G4，
推理每 rank 两个 leaf。仅要求 TP 为偶数不足以满足完整子树约束。

仍可显式指定较大的 `num_leaves`，以便多种拓扑使用同一数值基线。
自动模式保证当前训练/推理配置对共用一棵树，如果另一次运行的最大 TP 改变，G 也会改变，
不承诺这两次运行的结果逐位相同。改变 G 后，需要按新的共享计划重新验证训推一致性。

```text
输入 [..., K/TP]、权重 [N, K/TP]
    → 本地 leaf BMM [L_local, M, N]
    → FP32 固定子树 [M, N]
    → 搬运各 rank 子树，按全局固定树合并
    → 转为 BF16，SP 时返回本 rank 的序列行
```

以 G4 为例，TP1 在一张卡上计算四个叶子，TP2 让 rank 0 持有 L0、L1，rank 1 持有 L2、L3。两者最终都计算 `(L0 + L1) + (L2 + L3)`。中途若把各 rank 的 FP32 子树根先转回 BF16，就会在 TP2 中额外引入一次舍入。公共实现分别处理本地叶子乘法、子树搬运和最终输出转换。[本地 GEMM](https://github.com/mindspore-ai/hyper-parallel/blob/55584f6df180c3d4ce125c0d90e1e6decd394c9a/hyper_parallel/components/parallelism_invariant/row_parallel_linear/gemm.py) · [子树通信](https://github.com/mindspore-ai/hyper-parallel/blob/55584f6df180c3d4ce125c0d90e1e6decd394c9a/hyper_parallel/components/parallelism_invariant/row_parallel_linear/collectives.py) · [输出与反向](https://github.com/mindspore-ai/hyper-parallel/blob/55584f6df180c3d4ce125c0d90e1e6decd394c9a/hyper_parallel/components/parallelism_invariant/row_parallel_linear/linear.py)

普通 AllReduce 的树可能随 TP 改变，因此 PIK 自己拥有最终规约，HP 的输出边界声明为
已经完成规约的 Replicate，或 SP 的 Shard(1)，避免重复求和。
TP > 1 时，[HP 的 PIK 反向](https://github.com/mindspore-ai/hyper-parallel/blob/55584f6df180c3d4ce125c0d90e1e6decd394c9a/hyper_parallel/components/parallelism_invariant/row_parallel_linear/linear.py#L203-L219)在非 SP 路径对各 rank 的输出梯度贡献求和一次，SP 路径沿序列轴收集梯度分片。
HyperRL 直接返回投影结果。请使用本版本配套的 wheel 和镜像，缺少这次求和的旧版 HP 会漏算其他 rank 的梯度贡献。

统一 rollout 在 HP 替换产生的 `PikLinear` 上按组件选择优化，在 `G=TP=2`、strided 叶布局、默认 all-gather 配方下可使用两叶特例。稠密 4B 的这条路径覆盖 Attention 的 `o_proj` 和 MLP 的 `down_proj`。每个 rank 用本地 BF16 Linear 产生一个 BF16 叶值，全局树仅有一个加法节点，其最终 BF16 舍入可由这两个叶值的 BF16 SUM 实现。bias 加在规约后，SP 按原序列轴取回本地行。其他树形仍用显式固定树。训练和 Actor 重算保留原有梯度路径。[公共 PIK 推理入口](https://github.com/mindspore-ai/hyper-parallel/blob/55584f6df180c3d4ce125c0d90e1e6decd394c9a/hyper_parallel/components/parallelism_invariant/row_parallel_linear/linear.py)
Dense 模型覆盖 `o_proj` 和 MLP `down_proj`，当前 MoE 配方仅对 `o_proj` 使用 PIK，专家内部没有 ETP/PIK。

## 训练 Attention 与 CP

[bind_gqa_v4_backend()](training.py) 安装共享 Attention
接口和模型入口元数据准备。投影、Q/K norm、RoPE、输出投影仍使用原 HP 模型。

设 batch 为 B，物理序列长度为 S，本地头数为 Nq/Nkv，head dim 为 D。

| 情况 | 输入与计算 | 返回 |
| --- | --- | --- |
| CP1、无 padding、未按文档打包 | Q/K/V 从 BNSD 转为 BSND，直接调用 dense V4 | `[B,S,Nq,D]` |
| CP1、有 padding | 只取有效行为 `[T,N,D]`，用每个样本的累计长度调用 varlen V4 | scatter 回 `[B,S,Nq,D]`，padding 行为零 |
| CP>1 | 本地 Q `[B,Nq,S/CP,D]`，先汇聚全局 K/V，再按文档前缀打包 | `[B,S/CP,Nq,D]` |

模型入口为本批次保存有效 token mask。第一层收到 HP 的文档边界后生成 V4 长度和索引，后续层和重计算复用。去 padding 只发生在 Attention 核心，不能理解为
整个模型的 embedding、线性层或 RL batch 都没有 padding。不同样本通过各自累计长度隔离，
不会把两个样本或 packed 文档当作同一个因果序列。

### CP 的前缀算法

组合后的 GQA 沿用 HP 的参数和输入分片，并将计算输出声明为 PIK 已完成规约的布局。HP planner 根据模块声明为 CP 成员绑定已有 mesh。
[HP CP GQA](https://github.com/mindspore-ai/hyper-parallel/blob/55584f6df180c3d4ce125c0d90e1e6decd394c9a/hyper_parallel/components/modules/attention/grouped_query_attention/cp_grouped_query_attention.py) 负责可微 K/V 交换、物理文档前缀和输出恢复。V4 接口根据同一组文档边界剔除 padding。
对一个文档内本地查询区间 `[a,b)`，按以下前缀计算。

```text
Q = Q[a:b]                长度 b-a
K/V = K/V[:b]            长度 b
右下对齐 causal mask    第 i 个本地 Q 可见到 a+i
```

V4 仍按完整 KV 前缀进行一次 Attention，没有跨 CP 的 softmax、LSE 或 attention output 合并。
例如文档有 8 个有效 token，某 rank 持有位置 4–7 的 Q。该 rank 提供 4 行 Q 和 8 行 K/V，第一行 Q 可见位置 0–4，最后一行可见位置 0–7。HP 将实际的 Q/KV 文档结束位置交给 `gqa_v4_forward()`。无 padding 时 V4 直接消费这些片段，有 padding 时 `prepare_v4_batch()` 为本次前向缓存有效行索引和 V4 累计长度，各层共享。

这保留了前向规约顺序，K/V 的反向通信可能改变浮点累加顺序，因此梯度验证使用容差。
空查询 rank 仍参与 K/V 前向与反向通信，避免通信次数不一致。

### RL 坐标与 loss

[workers/adapters/context_parallel.py](../../../workers/adapters/context_parallel.py) 在**全局序列**上生成
next-token labels，再调用 `CPBatchSharder` 切片。这样一个 rank 的最后一个 query 仍预测下一个
rank 的首 token，RoPE 使用全局位置，padding mask 也保持全局坐标。

Actor 的训练 loss 留在 CP 本地，仅对 detached 的 old/reference log-prob 汇聚每 token 的标量，
不汇聚完整词表 logits。末尾虚拟 label 和对齐 padding 由零 loss mask 排除。
[actor.py](../../../workers/actor.py) 区分逻辑 DP 与 DP×CP 梯度域，按全局有效 token 数缩放 loss，
补偿梯度平均，同一 TP×CP 组只提交一次 rollout 请求。

## 推理 Attention 与 PCP

[Qwen3 分页注意力](paged_attention.py) 把 HP 的
`[1,N,L,D]` Q/K/V 转成原生调度行 `[T,N*D]`，剔除 HP SP 对齐行，随后恢复 `[1,L,Nq,D]` 输出。
原生调度产生的请求、图 bucket 和 PCP padding 仍由 vLLM 元数据解释。

统一 rollout 按 HP `GroupedQueryAttentionModule` 的布局和 Q/K 归一化实现选择快路径。对于已覆盖的完整半旋转布局，128 维 BF16 Q/K head 使用融合的 RMSNorm 和半旋转 RoPE。算子直接读取 HP 的交错 QKV、本地归一化参数及当前 token 的 cos/sin。先按 head 计算 FP32 均方与 epsilon，保留训练参考的设备 `torch.rsqrt`，再融合归一化、权重乘法及旋转，保留中间 BF16 舍入点。HP 完成 TP/SP 切分后，worker 将该实现绑定到本地 GQA 的 `project_qkv`，在线发布后继续读取同一参数地址。其他 Attention 布局沿用共享实现。[Q/K 内核](../../ops/attention/qk_norm_rope.py) · [推理绑定](paged_attention.py)

[vLLM V4 后端](../../vllm/backend_v4.py) 保留原生 KV 写入，
把缓存、block table、query 起点和每请求 KV 长度交给共享 V4。

```text
GroupedQueryAttentionModule 的 QKV / RoPE
    → vLLM Attention
    → 原生 slot_mapping 写入 KV cache
    → UnifiedAscendAttentionImpl.forward_impl
    → V4 直接读取 paged KV，原址写入 output
```

KV 按逻辑 `[pages, block_size, Nkv, D]` 视图读取，物理 strides 由后端保留。
`UnifiedAttentionMetadataBuilder` 在图捕获外准备/刷新设备元数据，避免捕获中临时构建调度信息。
原生 runner 决定 prefix 命中、chunked prefill、decode 和图档位。V4 实现在图模式下接受 `FULL_AND_PIECEWISE` 和 `FULL_DECODE_ONLY`。后者只捕获 decode，因此分析 prefill 性能时需记录实际图模式。

PCP>1 复用 Ascend MRV2 的 prefill 分段、decode 请求归属、KV 汇聚与缓存机制。
局部 Q 仍匹配完整 KV 前缀，不进行跨 PCP 的 Attention 部分和规约。
HP 推理模型的 CP 维度保持 1，worker 数是 `DP × PCP × TP`，调度器副本数仍是 DP。
专家域与跨 PCP 分片见 [专家域与权重所有权](#专家域与权重所有权)。

仅 PCP>1 worker 将返回概率适配为以下公式，输入来自推理自身。

```python
# logits: [R,V]，原生采样/top-k 已选定 token_ids: [R,K]
logits.float().log_softmax(dim=-1).gather(-1, token_ids.long())
```

这对应 [compute_pcp_token_log_probs()](../../vllm/pcp_log_probs.py)，
只统一最后的概率规约，不改变采样 token、top-k IDs 或排名，也不从 Actor 回填结果。
PCP1 不安装该适配。FP32 全词表临时结果需要按 R×V 预算显存。
PCP-only 不保证 KV cache 显存按 PCP 倍数下降，收益取决于 prefill 占比与通信成本。

## MoE 与专家并行

### 数值契约

设本 rank 有 T 个 token、每 token 选择 K 个专家、hidden size 为 H、专家总数为 E，EP 度为 P。

| 张量 | shape | 含义 |
| --- | --- | --- |
| `states` | `[T,H]` | 进入 MoE 的本地 token 行 |
| `indices` | `[T,K]` | 原始 top-k 槽位顺序中的全局专家 ID |
| `weights` | `[T,K]` | router 输出的原始分数（Qwen3 BF16 模型会将归一化分数转回 BF16） |
| `routes` | `[T,K,H]` | 每个槽位对应的未加权专家输出 |
| 输出 | `[T,H]` | 按固定顺序合并后的结果 |

每条 `(source rank, token, top-k slot)` 路由恰好计算一次，不丢弃拥塞专家的 token。
训练专家使用 HP 模块族的 `[E,2I,H]` 和 `[E,H,I]` 参数，执行 SwiGLU 和 grouped GEMM。发布时按专家和投影切成 HF 逻辑权重，接收端按自身物理布局写入。
专家输出回到源 token 后，两端使用 [HP 原生 unpermute](https://github.com/mindspore-ai/hyper-parallel/blob/55584f6df180c3d4ce125c0d90e1e6decd394c9a/hyper_parallel/components/ops/impl/moe_token_unpermute.py) 按 router 的原始权重合并。
训练传入专家排列的逆索引，推理 EP>1 已在通信前还原槽位，传入顺序索引。源端收齐各槽位后才进行加权求和。

Qwen3 的 BF16 专家先得到 `BF16(SiLU(gate))`，再与 Up 相乘。
直接使用一次融合的 `npu_swiglu(gate, up)` 会省掉中间舍入。即便路由和通信完全正确，FC2 读到的向量也会改变。
例如 gate 为 `0.6171875`，Up 为 `1.828125`，一次融合得到 `0.734375`，HP 得到 `0.73046875`。
[BF16 回归测试](../../../../tests/ut/unified_execution/test_unified_ep.py)用这组值检查第二层的已发布投影。
两种回传策略都复用 HP 的 GMM、SwiGLU 和第二次 GMM。vLLM-Ascend 的路由打包仍在图内完成，分组长度无需送回主机。

### 绑定和执行边界

训练和推理均执行 Qwen3 原生 MoE block 和 router。router 选择专家后调用 `self.experts(states, ids, weights)`。两侧使用 HP 的专家分片声明，沿专家维切分完整矩阵。

| 角色 | 专家子模块的执行路径 |
| --- | --- |
| 训练 EP1/EP>1 | HP GroupedExperts 的五阶段 forward，源端调用 [GroupedExpertsModule.unpermute](https://github.com/mindspore-ai/hyper-parallel/blob/55584f6df180c3d4ce125c0d90e1e6decd394c9a/hyper_parallel/components/modules/moe/grouped_experts/grouped_experts.py) |
| 推理 EP1 | 直接复用上述 HP 本地专家模块和原生 unpermute，可捕获固定 token 档位 |
| 推理 EP>1 | 构造 [RolloutEPGroupedExperts](moe.py)，使用 vLLM-Ascend 路由打包及 HP 专家 FFN，未加权槽位回到源 rank 后合并 |

角色在建模前由 worker 的 EP 配置决定。`*.mlp.experts` 是唯一的专家替换边界。推理侧的变体只作用于 worker 自己的配方副本。

### 专家域与权重所有权

训练继续使用 HP 的专家 mesh，CP 可以参与专家域，不另设一套专家分片。
推理在原生 `DP × PCP × TP` 的 rank 顺序上构建 HP mesh，EP 度必须整除该域。

```text
DP1 × PCP2 × TP2：rank 顺序 [0,1,2,3]
EP2 → [0,1] 与 [2,3]，每组各有完整专家集合的两个分片
EP4 → [0,1,2,3]，专家分片跨两个 PCP 平面
```

较小的 EP 自然落在 TP 内，较大的 EP 跨 PCP 或 DP，没有额外的“跨 PCP”开关。
PCP1 时退化为 DP×TP。推理把 PCP 折入 HP 的非 TP 构建轴，但 HP 模型 CP 仍为 1，
不改变 vLLM 调度器的 DP/PCP 语义。

一个 EP rank 拥有连续的 E/P 个专家。
[parallel_context.py](../../vllm/parallel_context.py) 负责通信域，
[LogicalWeightLoader](weight_loader.py) 按同一布局解释权重。
发布按逻辑 `[E,O,I]` 坐标写入本地专家参数，
只复制本 rank 所有的专家。发布接收端覆盖 DP×PCP 副本坐标，并保留实际 TP 宽度。

更新使用原址 `copy_`，不替换 Parameter，图中的地址保持有效。EP1 使用 HP 本地专家路径。专家所有权由 HP 管理，也没有专家内部 ETP/PIK。

### 训练端的动态 AllToAll

模型 router 调用 [HP GroupedExperts](https://github.com/mindspore-ai/hyper-parallel/blob/55584f6df180c3d4ce125c0d90e1e6decd394c9a/hyper_parallel/components/modules/moe/grouped_experts/grouped_experts.py)。
EP 成员将槽位发送给专家所在 rank，完成本地 grouped GEMM 后将结果送回源端，
EP1 执行相同的专家数学。Actor 与 Reference 在 `unpermute` 使用本次 permute 返回的索引，
将未加权的专家输出和 router 权重交给同一个 NPU 算子，恢复槽位并返回 `[T,H]`。空源 rank 经过 [RL 空输入适配](../../modules/grouped_experts.py)，保留专家输出 dtype 以及到 router 的梯度连接。
反向检查输入、router 权重和专家参数的梯度正确性。

### 推理端的专家计算与图回放

EP>1 时每个 worker 创建一个模型级的 [AllGather](all_gather.py)。每层的 `RolloutEPGroupedExperts.forward()` 调用 [rollout_experts 图算子](moe.py)。该算子把本层的当前权重和路由结果传给 [run_experts](../../ops/moe/routing.py)。AllGather 后端依次调用 `token_dispatch()` 收集并排列专家输入、`compute_experts()` 执行 HP 本地专家 MLP、`token_combine()` 归还未加权槽位，最后调用 `moe_token_unpermute()` 加权求和。每层沿用自己的 router 和 HP 分片。初始化、在线发布和下一次 forward 均使用同一组参数地址。

1. **确定行归属。** 在一个 HP EP 组内，同一 TP 平面且 SP 关闭的 lane 共享 token 行。每个 lane 只与其他平面的对应 lane 交换不同的源行。SP 开启时每个 lane 都是独立来源。EP 子组独立处理自己的 token 和全局编号的专家。
2. **收集输入。** 多来源组对齐实际调度行数，将 BF16 隐状态和 int32 专家 ID 的原始位装入一条 AllGather 消息。ID 不会因低精度舍入改变。padding 使用超出真实专家范围的哨兵。整个 EP 组都拥有同一份行时省略这次交换。router 权重留在源 rank。
3. **执行本地专家。** 调用 vLLM-Ascend 的 `DeviceOperator.npu_moe_init_routing`，显式传入当前 HP 分片的专家区间。将设备侧分组计数与本层两份投影交给 HP 的 `GroupedExpertsModule.compute_experts`。HP 使用输入主序的 GMM 视图，SiLU 在乘 Up 之前按训练规则舍入。
4. **归还并合并。** [槽位还原内核](../../ops/moe/restore_slots.py) 在一次访存中判断专家所有权、按逆排列读出真实贡献、为非 owner 填零。每个 rank 拥有不同源行时，EP reduce-scatter 将槽位送回各自的源 rank。组内有 TP 副本时，默认 `all_gather` 通过 EP AllReduce 拼齐槽位，各 rank 取回自己的源行。不同 DP 副本按公共物理行数通信，再裁回各自的实际行数。每个槽位恰有一个 owner，其余 rank 填零，通信将 BF16 视作等宽 int16，对唯一有效贡献和其他 rank 的零求和，保留负零等位模式。

源行尺寸由 `_gather_source_rows()` 取得。在需要对齐不同来源时，多 DP 使用调度元数据中的最大行数，单副本可使用图描述符的物理 token 数，再换算为每个 SP rank 的行数。padding 使用 ID E（真实专家编号为 0 至 E−1）。路由算子只接收本 rank 的 `active_expert_range`，HP 按返回的专家计数计算有效行。这样每个 rank 可按相同形状参与通信，同时每块本地专家权重只作用于路由到它的 token。[源行、专家计算和返回分支](all_gather.py)

例如 TP2、PCP2、EP4 且关闭 SP 时，rank 0 与 1 共享一组 token，2 与 3 共享另一组。0 与 2、1 与 3 分别交换源行。四个 rank 用一次 EP all-reduce 拼齐未加权槽位，0 与 1 取第一份源行，2 与 3 取第二份。开启 SP 后，四个 rank 各自代表一个来源，reduce-scatter 直接把所需的行送回各自的 rank。

源端用顺序索引 `arange(T*K)`、按槽位展平的专家输出和原始 router 分数调用训练侧同一个算子。[源端合并调用](all_gather.py)

### 图执行的职责划分

`hyper_rl::rollout_experts` 将本层的两份权重、hidden states 和 router 的选择显式传入图。EP>1 worker 为每个模型前缀在 `static_forward_context` 中注册一个通信与计算后端。每个图节点直接引用自己的层权重，图重放继续读取原址发布后的值。分片完成后一次性将本地参数整理为 GMM 需要的物理顺序，保留 HP 的逻辑形状和参数对象，每轮 decode 通过转置视图读取连续的 `[E,I,O]` 矩阵。

eager 和图模式共用同一套专家计算。
图回放主要减少主机发射开销，未被图覆盖的 prefill 或尺寸仍由原生 runner 执行。
训练动态通信与推理图通信可以不同，数值契约不能因此放宽。

### Qwen3-30B-A3B 如何减少结果回传

在 `consistency.moe_backend` 中选择 `all_gather_rs` 时，只改变回传阶段。输入收集、本地专家、源端加权和发布保持不变。

以推理 DP2、TP2、EP4、SP 关闭为例。rank 0、1 都处理请求组 A，rank 2、3 都处理 B。四张卡各自只持有四分之一专家。`all_gather` 的副本路径对 A、B 全部槽位执行 EP AllReduce，每卡最后只取自己需要的一组。可选的 `all_gather_rs` 利用 rank 顺序 `[A0,A1,B0,B1]` 做两步通信。

```text
EP ReduceScatter    rank 0 ← A 前半    rank 1 ← A 后半    rank 2 ← B 前半    rank 3 ← B 后半
TP AllGather         [0,1] 拼回 A                        [2,3] 拼回 B
来源加权             两个 A 副本各自按原 TopK 加权       两个 B 副本各自按原 TopK 加权
```

切分的是连续结果缓冲，两半可以落在同一 token 内部。TP 拼回后才执行任何浮点合并。只有一个来源、SP 开启、EP 小于或等于 TP、EP 无法分成完整 TP 组、实际 rank 顺序不匹配时，都拒绝这个显式选择。独立行的常规路径已经使用 ReduceScatter。[归属校验与通信](../../ops/moe/collectives.py)

设每个来源的结果大小为 `B`，来源数 `S`，TP 度数 `P`，EP 度数 `E=S×P`。用环形集合通信估计每个 rank 的发送字节，原回传为 `2(E−1)/E × SB`，分段回传为 `(E−1)/E × SB + (P−1)/P × B`。DP8、TP2、EP16 时从 `15B` 降至 `8B`。这个估计只涉及回传。输入 AllGather、专家矩阵乘和槽位缓冲仍在，新路径多一次 collective 启动。小批量能否提速，需要按实际网络和图档位实测。

[四卡和八卡槽位回放](../../../../tests/st/_moe_slot_return.py)使用 Top-8、隐藏宽度 2048，覆盖空来源、负零、集中路由和所有权变化。
在单机 910B4、EP8、TP2 的独立回传图中，1 行时分段回传约慢 7%，8 行和 32 行时分别约快 14% 和 12%。
这解释了为什么保留配置开关。实际整网还受计算、输入交换、并发和调度影响。

## 权重加载与在线发布

[hyper_rl/weight_sync/](../../../weight_sync) 拥有发布协议，
[LogicalWeightLoader](weight_loader.py) 拥有统一模型的权重解释。
两端按 HF 逻辑名称和张量含义衔接，实际分片由各自的拓扑决定。

```text
训练参数 / DTensor → full_gather 发布桶与转换元数据
    → 推理 worker 恢复逻辑 HF 权重
    → HP WeightConverter 逆映射得到融合参数的全局行
    → 与当前 TP/EP shard 求交
    → copy_ / index_copy_ 写入原 Parameter
```

Q/K/V 可以独立到达，不必暂存完整融合投影。专家的逐专家 HF 权重写入 HP 的逻辑专家切片，
只写本 rank 拥有的专家。`begin()`/`finish()` 检查重复、缺失和 tied aliases 的一致性。
原址写入保留图持有的参数地址，下一次回放使用新权重。
PCP 发布将 DP×PCP 作为接收副本坐标，保持实际 TP 宽度，覆盖所有 worker。

例如训练 EP2、推理 EP4 时，同一个逻辑专家可能在两端属于不同 rank。`LogicalWeightLoader._load_weight()` 先根据逻辑名称和预期形状识别投影，再查看 `destination.local_region`。目标在本地时，按逻辑切片原址复制矩阵，目标在别的 rank 时，只记录该逻辑名称已收到。融合 QKV 则通过 `_copy_rows()` 写入本地拥有的行。这样 sender 可以按逻辑名称统一发流，各 receiver 按自身拓扑定位参数。[逻辑权重到本地分片](weight_loader.py)

### Rollout 期间的训练状态卸载

同步共置 GRPO 中，`train.fsdp_config.enable_offload` 控制 Actor 更新时的驻留位置，
`reference_cpu_offload` 独立控制 Reference。`offload_during_rollout` 控制生成期间的训练状态卸载。开启后，首次生成前各训练 rank 将本地模型分片和优化器状态搬到 CPU。
后续每步先发布新权重，等推理 worker 确认接收，再卸载 Actor 的参数分片、FP32 主权重与 Adam 状态并唤醒 KV cache。
下次训练时先让 vLLM 休眠，再将每个张量恢复到原设备，原本在 CPU 上的 Reference 分片继续由 FSDP 管理。
已有配方也可直接传入 `--train.offload_during_rollout=true`。
各 rank 只搬运自己持有的张量，沿用模型已有的 FSDP、TP、SP、CP 和专家布局。推理侧的 DP、TP、PCP 和 EP 在发布时决定接收分片。[发布与训练状态卸载的调用顺序](../../../weight_sync/publication.py)

## 支持范围与验收

当前统一路径覆盖 Qwen3 Dense/MoE 的已验证配置。训练使用 FSDP/TP/SP/CP/EP，推理使用
DP/TP/SP/PCP/EP，支持这些轴不等于所有组合都已验收。
CP 可选 1/2/4，PCP 可选 1/2/4，PP 与 GQA DCP 固定为 1。

CP>1 的 RL 路径限定同步 token-mean GRPO、dense token log-prob、BF16、Level 3、V4 和 PIK，
MoE 两侧需 EP>1。动态 token batching、DP balancing、AC、loss parallel、R3、Critic/PPO 和蒸馏
不在该 CP 路径范围。任意 Attention bias 和滑窗也不受支持。
TP1 的 PIK 在构造时使用本地上下文。完整模型验收还需核对实际采样与权重发布。

| 检查 | 入口与判定 |
| --- | --- |
| 三路逐位验收 | [动作审计](../../training/audit.py)核对采样版本及每个有效动作的 R、O、T，使用 `--audit-actions` 开启 |
| 正常 RL 训推前向 | [两步示例](../../../../examples/consistency/README.md)要求每步有效 token 非空、有限，采样 log-prob 最大/平均差值为 0 |

模型测试将初始参数、有效 token 的全词表 logits、梯度、更新后参数分别与 CP1 基线比较。梯度逐张量要求 `||Δg||₂ <= 0.02*||g_ref||₂ + 1e-7` 且 `max|Δg| <= 0.05*max|g_ref| + 1e-7`，更新后的权重另做 `allclose(atol=.002, rtol=.02)`。两项独立记录，便于区分反向误差与优化器更新后的误差。[逐参数判定](../../../../tests/st/_context_parallel_gradients.py)

### A2 双卡与四卡验收

下表按同一策略版本逐动作核对 R、O、T。每组运行两步，每步 128 个有效动作，并检查两次 IPC 权重发布。每个桶都应有接收确认和释放记录。

| 配置 | R=O=T 的动作数 | 更新证据 | 图执行证据 |
| --- | ---: | --- | --- |
| 4B 完整模型，双卡 TP2 | 256 | GSM8K 短回答的规则奖励为零，覆盖同权重发布 | 确认 ACL 图回放 |
| 30B-A3B 前四层，推理 DP2、TP2、EP4 | 256 | 组内测试奖励，验证非零梯度和更新后发布 | 确认 ACL 图回放 |
| 30B-A3B 前四层，训练 CP2、推理 PCP2 | 256 | 组内测试奖励，验证非零梯度和跨 PCP 发布 | 四个 worker 完成图捕获，未单独确认回放 |

[组内测试奖励](../../../../tests/st/_deepseek_v41_reward_fixture.py)按同一提示内的样本序号赋分，只用于验证更新与发布。四层 MoE 的 `all_gather` 和 `all_gather_rs` 另有两步非零更新对照，各 256 个动作逐位一致。完整 30B 模型的[十六卡配方](../../../../examples/gsm8k/configs/qwen3_30b_a3b_gsm8k_unified_16npu.yaml)仍需单独验收。

### 运行问题排查

- 同卡部署遇到 HCCL 监听冲突时，为训练与推理配置互不重叠的可用端口段，见[启动示例](../../../../examples/consistency/README.md#2-运行两步-rl-实验)。
- 隔离网络下，vLLM-Ascend 的 `npu_generate_uuid()` 可能回退到主机名解析。若在 IPC 发布准备时报 `Temporary failure in name resolution`，先在运行容器内检查 `getent hosts "$(hostname)"`，确认同卡两端得到相同主机地址。
- 发布后首次 Decode 出现分差时，按逻辑专家编号和 TP 行核对目标分片、图引用的地址及旧前缀失效。若异常只在退出时发生，检查[服务停服顺序](../../README.md#vllm-停服顺序)。
