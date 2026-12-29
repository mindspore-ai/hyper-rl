# DeepSeek V4.1 Flash 原生 vLLM-Ascend GRPO 示例

本例在同一策略版本下，先用 vLLM-Ascend 分页推理生成回答，再用 HyperParallel（HP）对采样动作重算 LogP 和梯度。每步先按题目计算组内优势，再累积四个微批的梯度，最后更新并同步权重。原生模式记录两次 LogP 的偏差，允许非零差异。

| 入口 | 采样与训练 | 评测 |
| --- | --- | --- |
| `bash scripts/ds41_batch4.sh epoch-check` | 检查输入、算子与作业模板，执行服务端 dry-run | 无 |
| `bash scripts/ds41_batch4.sh epoch` | 50 批，每批 128 题 × 8 条，回答上限 256 token | 第 0、10、20、30、40、50 批各 500 题 |

每个 rank 一次调度 4 条请求。模型使用 TP1、EP128，两组专家并行副本。按题目分组后若整批没有奖励差异，会记录跳过更新，批次和权重版本可能不同。评测集不参与梯度计算。

## 1. 准备独立运行目录

示例依赖 [统一执行运行时](https://github.com/mindspore-ai/hyper-rl/pull/15) 的模型构建、批次一致性和分页注意力接口。下面的命令从本地仓库导出对应公开版本的 Python 源码，不会切换分支。先确保本地已有该依赖提交。缺少时可先执行 `git fetch origin refs/pull/15/head`（origin 指向上游时）。

```bash
# 在本 PR 的仓库根目录执行。RUN_ROOT 指向新的、可供计算节点挂载的目录。
set -eo pipefail
umask 077
: "${RUN_ROOT:?Set RUN_ROOT to a new absolute directory}"
mkdir "$RUN_ROOT"
git archive HEAD:examples/ds41 | tar -x -C "$RUN_ROOT"
git archive 089b98bfacde37bdd9971ed5d5eefe1abc12b134 hyper_rl tests/__init__.py tests/support | tar -x -C "$RUN_ROOT"
cd "$RUN_ROOT"
```

后续在运行目录操作。使用兼容的 Linux 环境、Ray、PyTorch / torch_npu、vLLM / vLLM-Ascend、PyArrow 和 tokenizers。管理端需要 Python 3.9+、Bash 和已授权的 kubectl，计算端使用 Python 3.12。依赖构建说明见统一执行运行时的 `hyper_rl/unified_execution/patches/README.md`。按下表放置已获授权的对应构建产物，使用与运行时匹配的官方 HP wheel。示例不提供权重、数据、镜像、集群模板或已编译制品。

| 运行目录下的路径 | 所需内容 |
| --- | --- |
| `.validation/hp`、`.validation/multicore` | 分别安装 HyperParallel、HyperMulticore 的目标目录 |
| `.validation/train_smla`、`.validation/rollout_csa` | 训练、推理的算子包，各含 opp 和 python |
| `.validation/indexer_topk` | Indexer 的 gen 和 opp，使用单一目标架构 |
| `.validation/train_smla_paged` | 原生分页推理所需的元数据扩展。将 `DS41_CANN_ROOT` 设为工具链根目录，在构建环境用 `bash scripts/ds41_build_paged.sh "$OPS_SOURCE"` 单独生成，OPS_SOURCE 指向脚本指定版本的 ops-transformer 仓库 |

## 2. 配置输入

在本地导出下列变量。使用专用且受访问控制的共享目录，确保运行用户可以读取输入并写入结果。

- `TEMPLATE` 指向集群管理员提供的 AscendJob JSON，包含命名空间、单个 Master 模板、单容器及可写的内存型 /dev/shm。模板须以可写 hostPath 挂载运行目录。脚本扩展到 1 个 Master 和 15 个 Worker，每个进程组所在节点请求 16 个逻辑设备，总计 256 个 rank。若有多个候选资源键，设置 `DS41_RESOURCE` 指定加速器资源。仅在需要覆盖模板时设置 `ZONE`。
- `MODEL` 指向对应的 BF16 文本模型分片目录，`ASSET` 指向同一检查点的原版 engram_released.json。`DATA` 包含 train.parquet（6,400 题）和 test.parquet（500 题），列为 question 与 answer。两个输入目录须与可写挂载分离。
- `AUDIT_POD` 指向同一命名空间内已经将运行目录挂载到 `/repo` 的辅助容器所在 Pod。原生模式仅在管理端无权读取分页算子时使用它。

```bash
META=$(python -B scripts/ds41_metadata.py "$MODEL" "$DATA" "$ASSET")
export META
python -B scripts/ds41_preflight.py --artifacts .validation --artifacts-only
bash scripts/ds41_batch4.sh epoch-check
```

## 3. 提交与验收

确认预检通过、资源已授权后，在持久会话中执行一次 `bash scripts/ds41_batch4.sh epoch`。启动器检查作业 UID 后回收本次资源。dry-run 只能验证配置，无法证明算子加载或数值一致。

在 `results/<job>/` 下查看 `report.html`、`metrics.json`、`metrics.csv`、`test_rewards.csv`。逐批核对回答数、奖励、权重版本和 LogP 的 MAE、最大绝对误差。报告中的训练奖励来自更新前的采样，测试奖励来自标注版本的独立评测。发生中断时可用 `python -B ds41_report.py "$RESULT" --interrupted` 从已保存的记录重建部分报告。报告不提供断点续训。

**数据边界**　运行目录含有输入元数据、作业配置、逐条回答的摘要、可还原内容的 token ID、日志和性能记录。禁止直接将运行目录加入版本控制。共享结果前需单独审查导出的指标。

## 本地测试

在已准备好的运行目录中安装 CPU 版 PyTorch、NumPy 等依赖，执行 `python -B -m unittest discover -s tests -p 'test_ds41*.py'`。测试模拟调度和部分模型接口，不申请集群资源。
