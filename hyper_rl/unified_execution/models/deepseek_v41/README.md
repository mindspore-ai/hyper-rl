# DeepSeek-V4.1 在 Ascend 950 上的 BF16 训推一致性

[通用指南](../../README.md) · [环境与补丁](#部署准备) · [模型目录与配方](#模型目录与配方) · [保存、重启与审计](#保存重启与审计) · [实现原理](#实现原理) · [验收范围](#验收范围)

**生产环境要求训练和推理都使用 Ascend 950。** [设备检查](../../ops/ascend_bf16.py)在每个角色构建时校验实际使用的 NPU。CPU 模型仅供参考测试。
本文覆盖未量化的 BF16 文本模型、同步 GRPO 和单机部署。所有命令在 Hyper-RL 根目录执行。

| 组件 | 训练 | 推理 |
| --- | --- | --- |
| HP 模型 | [Actor 与 Reference 工厂](training.py)，连续序列、可微前向 | [vLLM worker](rollout.py) 调用 [HP 工厂](builder.py)，按调度处理新增 token |
| Attention | CANN SparseFlashMLA，连续 KV 与 HP 反向 | 同一套 CANN 算子，TND 查询、PA_BBND 历史页与页表 |
| 路由和专家 | MegaGate，EP1 用 HP GMM，多卡用 Hyper-Multicore MegaMoE Push | MegaGate，单卡用 HP GMM，多卡用 MC2 V2 与 HP GMM |
| Engram | 冻结主机表，按 VP 分行查询 | 同机 worker 通过 UVA 读取同一份完整表，各自维护 token 历史 |
| 执行方式 | TorchNPU Level 3，单文档微批 | TorchNPU Level 3，纯 Decode 回放整图，Prefill 和混合调度使用 eager |

## 部署准备

按 [SWR 指南](../../../../docker/README.zh.md#从华为云拉取镜像)选择 `DEVICE=a5`，拉取 `swr.cn-east-3.myhuaweicloud.com/huawei-hyper-rl/hyper-rl:0.30.0-a5-hp55584f6d`。
镜像已包含 MegaGate、Indexer 和停服补丁。保留容器入口，直接[准备模型与配方](#模型目录与配方)并运行[双卡示例](../../../../docker/README.zh.md#双卡运行与验收)。
以下算子编译步骤适用于重新构建镜像或准备宿主环境。
使用[固定的 HP wheel](../../../../.artifacts/manifest.json)和 [vLLM 插件](../../../rollout/vllm_plugin.py)。
已验收环境为 HP `55584f6d`、CANN 9.2.1、PyTorch 2.10.0、torch-npu 2.10.0.post7、vLLM 与 vLLM-Ascend 0.30.0。
训练、服务与 worker 加载同版本的 Hyper-RL、HP 和算子。单 API 和多 API 的退出检查及补丁应用方法见 [vLLM 停服顺序](../../README.md#vllm-停服顺序)。

### 950 Lightning Indexer V2

在 CANN 9.2.1 上，单行与双行归约的加法顺序可能不同。请在已加载 CANN 环境的 Ascend 950DT_9582 上构建一次，
并在启动训练和推理前设置同一个 `ASCEND_OPP_PATH`。

```bash
set -e
opp="$HOME/ops/ds41-indexer-950/opp"
python -m hyper_rl.unified_execution.patches.build_indexer_950 "$opp"
export ASCEND_OPP_PATH="$opp"
```

[构建工具](../../patches/build_indexer_950.py)从 `ASCEND_HOME_PATH` 读取随包源码和算子签名，在临时副本上应用
[逐头累加补丁](../../patches/ops-transformer/arch35/lightning_indexer_v2/ordered-heads.patch)，用 `asc_opc` 只编译 BF16 内核。
输出目录必须是新路径。其余文件通过符号链接指向原 CANN 安装，训练和推理进程都要能访问原路径。升级 CANN 后请重新构建。
再次运行只需在加载 CANN 环境后导出上述变量。撤销时恢复原来的 `ASCEND_OPP_PATH`。不修改系统安装或 Qwen3 的运行环境。

### 950 MegaGate

Hyper-Multicore 基准版本为 `716051ac`。按[上游适配](https://github.com/mindspore-ai/hyper-parallel/pull/1288)，
[Host 补丁](../../patches/hyper-multicore/arch35/mega_gate/scatter-indices.patch)让 ScatterElementsV2 在 950 上直接使用轴内 INT64 专家编号。
[设备补丁](../../patches/hyper-multicore/arch35/mega_gate/route-precision.patch)在 3510 上使用高精度 FP32 平方根和反向除法，超出平方根精度模式范围时保留默认计算结果。

将 `HMC_SOURCE` 指向与 wheel 匹配的干净源码副本。以下命令先检查两份补丁的上下文，再按清单顺序写入该副本。

```bash
set -e
patches=$(python -m hyper_rl.unified_execution.patches mega-gate-950 --check "$HMC_SOURCE")
while IFS= read -r patch; do
    git -C "$HMC_SOURCE" apply "$patch"
done <<< "$patches"
```

按 Hyper-Multicore 的构建流程编译，同时部署 Host 库和设备内核。核对两个角色实际加载的产物，并运行[单卡和多卡测试](#单卡和多卡测试)。

### 模型目录与配方

从[双卡共卡](../../../../examples/gsm8k/configs/deepseek_v41_unified_2npu.yaml)、[四卡分卡](../../../../examples/gsm8k/configs/deepseek_v41_unified_4npu.yaml)或[八卡共卡](../../../../examples/gsm8k/configs/deepseek_v41_unified_8npu.yaml)复制作业 YAML。
按[配置校验](../../../config/deepseek_v41.py)准备两个目录，沿用 HP 参数名。两端可用只读链接共享同一份 safetensors 和索引。

| 位置 | 必要设置 |
| --- | --- |
| `model.weights_path` 和 `model.tokenizer_path` | HP 文本 checkpoint 和匹配的 tokenizer。保留 `engram_storage_backend=device` 构建 meta 骨架，确保 `v41_engram_assets_path` 可读 |
| `rollout.vllm.model_path` | 指向独立的增量目录。用 [incremental_config](rollout.py) 生成 `config.json`，使用相同的初始权重、tokenizer 及 Engram 资产 |
| 模型与训练 | `model.training_backend: deepseek_v41_ascend_bf16`、`model.indexer_backend: cann`、`train.plan_overrides: []`、TP1、`micro_batch_size: 1`、`loss_parallel: false` |
| 一致性 | `consistency.attention_backend: sparse_flash_mla`。多卡时 YAML 和增量目录的 `moe_backend` 同为 `mc2`，推理 DP=EP，开启 `enable_expert_parallel`。单卡用 `local`，关闭 EP |
| 推理 | `block_size: 128`、`async_scheduling: false`、`batch_invariant: false`、TP1、PP1、PCP1。保持 `VLLM_BATCH_INVARIANT` 关闭 |

以下示例用于已有的 HP 文本 `recipe`，其中包含 `config`、`engram_assets_path` 和与 `max_model_len` 相等的 `capacity`。将返回的 `metadata` 写入增量目录的 `config.json`。

```python
from hyper_rl.unified_execution.models.deepseek_v41.rollout import incremental_config

recipe.update(attention_backend="ascend_paged_bf16", fusion_backend="ascend_bf16",
              indexer_backend="cann", swa_backend="aligned")
metadata = incremental_config(recipe, moe_backend="mc2")
```

- 关闭量化、视觉、DSpark、候选池与词嵌入绑定。使用单 KV 头、头维 512、窗口 128、Indexer TopK 512、8 或 32 个 128 维索引头。缓存分组要求层数能被 KV 来源层数整除，且至少有一个 C2 来源层。
- Gate 使用 `sqrtsoftplus`、Top-6 和 `swiglu_limit=10`。关闭辅助损失和动态路由偏置更新。[训练配置解析](../../../config/resolve.py)自动通过 `custom_params` 保留 shifted mHC 系数和门控偏置的 FP32 精度。
- 示例使用 `model.engram_storage: shared_host`，需要同机可见的 `/dev/shm` 和足够的 CANN 注册额度。每层表至少需要物理行数 × 行宽 × 2 字节。设备表对照可显式设置 `device`，共享表失败时不会自动切换。
- 修改训练和评估数据路径、列名及服务端口。检查 HCCL、Gloo 和 SHMEM 网卡，`SHMEM_UID_SOCK_IFNAME` 指向实际可用的物理接口。确认训练和推理设备空闲。

## 启动与恢复

双卡和八卡共卡配方使用 IPC，分别启动 2 个和 8 个训练进程，训练和服务轮流使用同一组设备。
四卡分卡配方使用 HCCL，在 0、1 卡启动 2 个训练进程，推理从 YAML 读取 2、3 卡。
[通用指南](../../README.md#运行与验收)给出两步动作审计命令。常规训练使用以下入口，替换 `RECIPE` 为已完成本机配置的文件。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HCCL_BUFFSIZE=384
RECIPE=examples/gsm8k/configs/deepseek_v41_unified_8npu.yaml
torchrun --standalone --nproc-per-node=8 scripts/train_rl.py "$RECIPE"
```

### 八卡长序列配置

八卡示例默认的最大总长为 1,152。复现四层裁剪模型的长序列回归时，保留训练 DP2、CP4、EP8、VP8、稠密分片 8，推理 DP8、EP8 和 Level 2，同时调整以下参数。

| 设置 | 值 |
| --- | --- |
| 两端模型的 `max_position_embeddings` | 4096 |
| tokenizer 上限、分页 `hp_recipe.capacity`、`rollout.vllm.max_model_len` | 4096 |
| `data.max_prompt_length`、`rollout.max_new_tokens` | 4080、16 |
| `rollout.vllm.max_num_batched_tokens`、`max_num_seqs` | 513、16 |
| `compilation_config.cudagraph_capture_sizes` | [1, 2, 4, 8, 16] |
| 图模式 | `FULL_DECODE_ONLY`，Prefill 保持 eager |
| `train.old_log_prob_source`、`rollout.vllm.logprobs_mode` | `actor`、`raw_logprobs` |
| `rollout.num_return_sequences`、`train.response_mini_batch_size` | 8、8，单个提示组一次更新 |

更换模型时需按真实上下文容量重新核对提示、回复及训练并行补齐长度，还要核算 HCCL 缓冲、激活、优化器和 KV 池大小。不要单独提高 YAML 中的最大长度。这里的 513 是调度预算，MC2 单次通信仍由适配层独立切块。

### 保存、重启与审计

`RECIPE` 指向本机作业配置，`RUN_DIR` 指向一个新的绝对输出目录。先确认首个作业成功退出，再用新进程从第 2 步恢复。

```bash
set -e
: "${RECIPE:?Set RECIPE}" "${RUN_DIR:?Set RUN_DIR}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HCCL_BUFFSIZE=384
runner=examples/consistency/scripts/run_consistency.py
torchrun --standalone --nproc-per-node=8 "$runner" "$RECIPE" \
  --train.max_steps=5 --train.checkpoint.save_steps=2 --train.checkpoint.output_dir="$RUN_DIR/source" \
  --train.checkpoint.save_final=true --train.checkpoint.verify_reload=true \
  --audit-actions --report "$RUN_DIR/source/report.json"

torchrun --standalone --nproc-per-node=8 "$runner" "$RECIPE" \
  --train.max_steps=5 --train.checkpoint.save_steps=2 --train.checkpoint.load_path="$RUN_DIR/source/step_2" \
  --train.checkpoint.output_dir="$RUN_DIR/restarted" --train.checkpoint.save_final=false --train.checkpoint.verify_reload=false \
  --audit-actions --report "$RUN_DIR/restarted/report.json"
```

| 检查项 | 预期结果 |
| --- | --- |
| 初次运行 | 第 2、4 步周期保存。第 5 步停服后保存、重载并导出 HF。每步只发布一次 |
| 新进程恢复 | 检查 `checkpoint_complete.json`、`extra_state.json`、模型分片与各 rank 运行状态。沿用同一基座、网格、优化器精度、数据顺序和调度配置 |
| 恢复后的步骤 | 先发布恢复版本 2，再采样版本 2、3、4，完成第 3～5 步，第 4 步再次保存。`max_steps` 是累计目标步数 |
| 报告 | `initial_step=2`、`completed_steps=5`，`checks` 含三次新增更新。按[统一审计要求](../../README.md#运行与验收)核对有效动作、策略版本和位差 |

Level 2 在发布成功后、训练状态卸载前写入分片，此时 KV 仍休眠。KV 唤醒、版本检查、学习检查及本步评估通过后，各 rank 确认步号再提交完成标记。
`timing_s/checkpoint_stage` 计入整步耗时，从权重同步耗时中扣除。缺少完成标记的目录不能恢复。关闭周期存档时用 `save_steps=0`。
同时启用奖励模型和评估时仍需 Level 1。详见[存档与恢复顺序](../../../../docs/architecture.md#checkpoints-and-recovery)。

`consumed_samples` 累计全局候选数，`consumed_tokens` 累计全局有效动作数，CP、EP、VP 不重复计数。下一条提示由数据加载器状态决定。
同步恢复在重建迭代器时保留 CPU 随机数状态。存档与 HF 导出的容量按实际类型估算，BF16 前向可以同时使用 FP32 主参数。

## 实现原理

[HP 模型](https://github.com/mindspore-ai/hyper-parallel/blob/55584f6df180c3d4ce125c0d90e1e6decd394c9a/hyper_parallel/models/deepseek_v41/modeling_deepseek_v41.py#L378-L504)定义解码层、参数名、压缩、门控与输出头。vLLM 决定哪些新增 token 一起进入前向，提供分页历史，并在 HP 输出隐状态后选择采样位置。

```mermaid
flowchart TB
    H["输入隐状态"] --> E["部分层注入 Engram 历史信息"]
    E --> A["MegaMHC 组织 Attention 输入与残差"]
    A --> B["CSA2 Attention<br/>滑动窗口与压缩稀疏注意力"]
    B --> C["MegaMHC 组织 MoE 输入与残差"]
    C --> G["MegaGate<br/>选出 6 个专家及其权重"]
    C --> S["共享专家"]
    G --> R["路由专家<br/>投影 → SwiGLU → 投影"]
    R --> W["按路由权重合并"]
    W --> Y["与共享专家输出相加"]
    S --> Y
```

### 连续 KV 与分页 KV

两端共用 HP 加载的 CANN SparseFlashMLA。训练在连续 KV 上执行可微的整段 Attention，HP 保存 LSE 并为反向准备元数据。
[分页推理](../../ops/attention/paged_sparse_mla.py)使用 TND 查询和 PA_BBND 历史页，只处理新 token。
每次调度针对各个压缩比准备一次元数据。窗口长度为 128，采用隐式因果窗口。纯窗口调用没有压缩页，传给 CANN 的压缩比仍须为正。
启动时检查长度为 1 和 17 的后缀与完整预填的结果一致，并用物理页倒序、窗口和压缩键的可见性探针检查当前算子安装。

- **压缩组可能跨步。** C2 将相邻两个 token 压成一个键。若 Prefill 恰好在第一个 token 后结束，推理端暂存它的投影和旋转系数。第二个 token 到达后才调用 HP 完成池化，并把完整的键写入长程 KV 和索引缓存。其他层按 HP 定义的来源层读取共享状态。
- **[同分选键](../../ops/attention/paged_indexer.py)。** 单行与双行路径都按头顺序累加 FP32 分数。Top-512 截止处同分时优先选小逻辑编号。HP 对入选键按逻辑编号升序排列，右侧无效项填 `-1`。
- **归约自检。** 两端启动时用 642 个键检查连续和分页布局。键 512 的前三个加权项是 1、2⁻²⁴、−1。按头依次累加得到 0，与其他键同分，预期选中 0～511。若奇偶头分开累加则得到 2⁻²⁴，键 512 会挤掉键 511。自检失败时先核对两端加载的 [Indexer 内核](#950-lightning-indexer-v2) 和页距。
- **真实页距。** vLLM 为窗口、压缩 KV 和 Index K 分配缓存。适配器显式声明 BF16 视图，保留分配器需要的 scale 区域。C1 每行跨度为 512 + 128 + 4 个 BF16 元素。C2 使用对应的物理页距。[写入函数](attention.py)按页号、页内行及实际 stride 换算槽位，直接调用 `npu_scatter_pa_cache`。读取直接传递页表与 Index K 视图，避免复制整个 KV 池。

### 上下文并行与短样本

[训练适配器](../../../workers/adapters/deepseek_v41.py)与[本地损失切片](../../../workers/adapters/context_parallel.py)共用补齐规则。[MegaMHC 的反向最小行数](../../modules/shifted_mhc.py)取设备向量核数和算子下限中的较大值。
本机下限为 64。CP4、TP1 下，193 个 token 只按 CP 均分会得到每卡 49 行。Actor 把它右补到 256，
每卡 64 行。257 个 token 只需补到 260。无梯度重算、带梯度前向和本地损失切片都采用相同的全局长度。

### 多卡 MoE

训练 EP>1 使用 HP 的 Hyper-Multicore MegaMoE Push。该版本的普通入口依赖动态接收缓冲，无法直接用于完整 Decode 图。
推理保留 HP 的 MegaGate、共享专家和最终加法。EP1 使用本地 GMM，多卡路由专家由 [MC2 V2](../../ops/moe/mc2.py) 通信，计算交给 HP GMM。

对于一个 token，HP 主干的计算可以简写为下式。这里的 `i` 对应 Top-6 中的一个位置，`wᵢ` 是 Gate 给这个位置分配的权重。

```text
专家输出ᵢ = FC2ᵢ(SwiGLU(FC1ᵢ(x)))
MoE 输出  = 共享专家(x) + Σᵢ wᵢ × 专家输出ᵢ
```

选中相同的六个专家后，还需检查激活舍入和结果加权。

1. **激活如何舍入。** 即使 FC1 输出相同，不同的 SwiGLU 实现也可能在 BF16 舍入边界上相差一个值。
   例如 FC1 的两个分量为 `5.9375` 和 `1` 时，实测 torch-npu 融合激活给出 `5.9375`，HP 原生激活和 Hyper-Multicore Push 都给出 `5.90625`。
   因此普通专家在 NPU 上复用 HP 的 `native` SwiGLU，在 FP32 中完成截断、SiLU 和乘法，到 FC2 输入处再转回 BF16。
2. **专家结果如何合并。** 若先在专家所在卡上把本卡的贡献相加，再把各卡的部分和相加，调整 EP 规模就会改变分组。
   HP 普通 EP 和所用的 BF16 Push 路径都将结果恢复到 token 来源卡的原始 Top-6 槽位，按路由权重合并。
   推理后端也要对齐这个输出加权结果，最后再加共享专家输出。

Dispatch V2 按专家归属发送 BF16 行，并返回每个专家的计数。Combine V2 接收加权信息和 TP 接收计数，在来源卡合并。
两次调用都显式使用单成员 TP 组，传入同一个有效行掩码。单次通信的行数取调度容量、HCCL 缓冲允许的行数和 512 三者的最小值。
超出时按同一边界切分输入、专家编号、权重和掩码。空闲来源可能收到未定义值，Combine 后必须把无效行清零。

[单机推理](moe.py)使用 TP=1、DP=EP。以两张卡、16 个路由专家为例。
两卡都有完整的 Attention、路由器和共享专家，各自维护请求进度和 KV 页。
卡 0 保存专家 0 至 7，卡 1 保存专家 8 至 15。假设卡 0 正在做一条请求的 Decode，
卡 1 正在做另一条请求的 Prefill。卡 0 的 token 如果选中了专家 12，就要送到卡 1 计算。
Combine 把贡献送回卡 0，和这个 token 的其余专家贡献合并，再加上卡 0 的共享专家结果。
**下一层只需要本队列的隐藏向量。** 两张卡之间无需再 AllGather 整批输出，也不会交换 KV 页。

两边可以有不同数量的请求和 token，但同一层必须按相同顺序调用专家通信。
假如卡 0 已经完成全部请求，卡 1 仍可能选中专家 3。vLLM 此时会给卡 0 一个空调度步。
[增量解码器](attention.py)在 eager 空调度时可以跳过 Attention，
只参加每层 MoE，继续计算其他卡发来的专家任务。整图回放时也要保证专家通信顺序，处理方式见下文。

### 完整 Decode 图

设置 `enforce_eager: false`，在 `compilation_config` 选择 `mode: 0`、`cudagraph_mode: FULL_DECODE_ONLY`，至少预热一次。
图覆盖 Embedding、Engram、mHC、分页 Attention、MoE 和末端归一化。vLLM 在图外处理调度和采样。完整图不能嵌套[局部 MoE 图](moe_graph.py)，增量目录中留空 `moe_graph_sizes`。

**各卡选择同一个图规格，图中参与路由的行可以不同。** vLLM-Ascend 在调度时已经同步了执行模式和行数。
例如两张卡各有 3 条和 1 条请求，纯 Decode 时两边都回放 4 行图。各卡在图内从设备上的序列长度和
SWA 槽位得到有效行，分别只发出 3 行和 1 行专家请求。若某张卡要做分块 Prefill，
这一步两卡都使用 eager。HP 沿用这一决策，不再增加一次跨卡同步。

空队列是最容易出错的情况。vLLM 为它生成的占位请求也可能有长度 1，但没有可写的 SWA 槽位。
整图仍会执行 Attention 和各层 MoE。这张卡不更新真实的 Engram 和压缩状态，不发送占位行，
仍然接收和计算其他卡的专家任务。下一步只需更新设备元数据，同一张图就能恢复处理真实请求。

这里不能拿压缩 KV 的槽位判断请求是否有效。每条请求只增加一个 token，C2 却可能只有部分请求正好完成一对。
[DecodeBatch](incremental.py)从 vLLM 提供的设备端长度和页表取数，
每行把上一条待配对投影和当前投影交给 HP Compressor。未成对时更新请求自己的状态，
vLLM 的无效槽位阻止写入尚不存在的压缩键。补齐行不会更新有效请求的历史。
分页 Lightning Indexer 直接读取有效键，避免为固定形状而将全批次的键展开到最大上下文长度。

[调度器的固定行号](schedule.py)和[捕获时的 MegaMHC 计划](../../modules/shifted_mhc.py)保存在可丢弃的权重池外。
Prefill 可能将某个计划逐出形状缓存。即使后来又捕获同一行数的图，早期图引用的计划地址仍须保留到解码器销毁。

### 在正式 SyncTrainer 中按桶发布

八卡时，训练侧两个 CP 组各有 4 张卡，同组处理同一提示组的不同序列区间。每组的一个 rank 提交请求并广播生成结果。
vLLM 将请求分给 8 个独立队列。每提示生成 8 条回答时，全局仍有 16 条回答。VP8 切分表的行，EP8 切分专家，两者共用物理设备。

1. 共卡时，`train.offload_during_rollout=true` 让训练分片和优化器在采样期间驻留 CPU。采样结束后 vLLM 休眠，Trainer 恢复训练状态、重算旧策略分数并更新 Actor。
2. 先唤醒推理权重，保持 KV 休眠。[发布流程](../../../weight_sync/transfer.py)暂停请求并清除旧前缀，按 `full_gather` 还原和传输参数桶。分卡时直接向独立推理组发布。
3. [加载器](rollout.py)按 HP 原名校验形状和类型，根据 EP 归属截取完整专家投影，写入图引用的地址。收齐所有可变权重后清空历史并检查权重地址。部分覆盖时保持暂停。
4. 全部接收方确认后释放传输缓冲。共卡时再卸载训练状态、唤醒 KV 池。清除旧前缀并核对所有 worker 的提交版本后恢复采样。分卡停服前[协同释放 HCCL 发布组](../../../../docs/vllm_rollout.md#closing-a-weight-publication-group)。

### 冻结 Engram 后，哪些内容随策略更新

[共享表管理器](shared_engram.py)从初始 checkpoint 分块写入每层 BF16 表，记录文件身份、表内容和哈希布局摘要。
训练侧通过 VP 将去重后的行号发给对应 owner，推理侧通过 UVA 查本地请求对应的行。两端按原 token 与哈希头顺序恢复 BF16 向量。
[读取适配](host_lookup.py)保留 HP 的 WKV、归一化和门控。[冻结规则](engram.py)在 HP 规划分片前生效。

| 内容 | 训练时 | 发布和唤醒时 |
| --- | --- | --- |
| `engram.embed.weight` | 按 VP 分行查表，无梯度和优化器状态 | 仅从初始 checkpoint 加载，在分桶前排除，跳过这张表的聚合与传输 |
| `engram.wkv.weight`、`q_weight`、`k_weight` | 正常反向和更新 | 每轮必须收齐，原地写回图引用的地址 |
| 请求的 token 历史 | 由当前样本计算 | 按请求维护，换版本时清空，避免旧前缀影响新请求 |

普通词嵌入 `model.embed_tokens.weight` 继续训练和发布。续训检查点用摘要绑定原始表与哈希资产，
恢复时检查两者是否一致。最终 HF 导出时再将完整 CPU 表加回模型权重。
共享主机模式下 `dp_shard_size` 只作用于 HP 管理的参数，整张查表权重无需 FSDP 聚合，也不随优化器卸载。

Level 1 保留权重池的 CPU 备份。Level 2 丢弃权重池，唤醒时必须完整发布可变权重。共享表在 CPU 上跨轮存活，图引用的分块地址数组位于可丢弃的池外。服务退出后再由 Trainer 清理共享文件。

### 直接使用 vLLM

在每个外部启动进程中调用 [`register_replay(ModelRegistry)`](rollout.py)，再从增量目录构造 `LLM`。
双卡整图设置 `distributed_executor_backend="external_launcher"`、`data_parallel_size=2`、`tensor_parallel_size=1`、`enable_expert_parallel=True`。
单卡使用 `local`，省略外部启动器。测试参数和设备初始化顺序见[双卡用例](../../../../tests/st/_deepseek_v41_moe_graph.py)。

等待上一轮请求全部结束后，使用 `reload_incremental_weights(engine, actor)` 发布完整状态，各 rank 同步切换版本。
清除旧前缀失败时拒绝发布。正式多进程训练使用[按桶发布](#在正式-synctrainer-中按桶发布)。

## 验收范围

### 单卡和多卡测试

在匹配的环境中按卡数分别运行。双卡用例覆盖不同长度、空队列、前缀复用、实际回放和权重发布后的重算。

```bash
python -m tests.st._deepseek_v41_fused
export VLLM_ENABLE_V1_MULTIPROCESSING=0 HCCL_BUFFSIZE=384
python -m tests.st._deepseek_v41_decode
python -m tests.st._deepseek_v41_decode --reuse
DS41_TEST_DP=1 DS41_TEST_FULL_DECODE=1 DS41_TEST_MOE_BACKEND=mc2 \
  torchrun --standalone --nproc-per-node=2 -m tests.st._deepseek_v41_moe_graph
```

[融合组件测试](../../../../tests/st/_deepseek_v41_fused.py)用 HP 原生 Attention 检查梯度和舍入。[单卡整图](../../../../tests/st/_deepseek_v41_decode.py)检查 C1、C2 独立来源和跨层复用。
[双卡整图](../../../../tests/st/_deepseek_v41_moe_graph.py)检查回放与 HP 重算。需要单独核对连续与分页算子时用[跨进程训练与采样测试](../../../../tests/st/_deepseek_v41_training.py)。
正式同步训练用 `--audit-actions` 比较 R、O、T。该入口也核对 CP 分片上的有效动作数和策略版本。

### 已验证的单机场景

| 场景 | 四层合成文本模型的结果 |
| --- | --- |
| 八卡长序列 | 总长达到 4,096，每卡最多 16 路请求。整图与 eager 的 3,904 个动作及原始分数逐位相同，独立 Actor 的无梯度与可微前向也一致 |
| 八卡共卡长回归 | 32 步非零更新，6,144 个有效动作 R=O=T，256 次 Level 2 休眠和唤醒。最后发布版本 32，未再采样该版 |
| 共卡周期存档 | 四卡、八卡分别完成 5 步，各 1,280 个动作三路一致。八卡从第 2 步恢复后续训 3 步，复跑的 768 个动作三路一致 |
| 分卡发布 | 两卡训练、两卡推理完成 5 步，960 个动作三路一致。四卡训练、四卡推理另跑 8 步，2,048 个动作的 R 与 O 最大绝对差为零，后者未启用 T 审计 |

一次八卡续训在第 4 步采样时出现 HTTP 断连，原配置复跑通过，原因尚未确认。验收应检查完整退出状态。
固定输入重放 HyperMegaMhcGrad 时，部分 FP32 参数梯度仍有尾数差异。同一策略的动作分数逐位一致不保证独立训练轨迹逐位相同。
以上结果不覆盖完整权重、跨机、低精度或真实训练收敛。
