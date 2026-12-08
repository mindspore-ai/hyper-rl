# CI integration

## 独立门禁团队部署

门禁使用执行节点提供的驱动、CANN、算子包和 NNAL/ATB。平台负责在每个作业 shell 加载节点环境。9.2.1 和 9.3.0.beta.2 仅为已验证版本；平台升级后需重新验证锁定依赖与设备运行时的兼容性。

### 首次安装与资源准备

以服务账号从待测 checkout 根目录执行。平台提供同机 8 张 910B、可写工作区及匹配锁文件的 wheel。

```bash
set -e
uname -m
npu-smi info
python3 -m pip install --user uv==0.13.13
export PATH="$HOME/.local/bin:$PATH"
uv python install 3.12
uv sync --project .jenkins/ascend --locked --python 3.12
uv sync --project .jenkins/ascend-full --locked --python 3.12
```

初装需要两个锁文件引用的分发文件，或预置匹配的 uv 缓存。四个项目专用 wheel 位于交付包的 `.artifacts/`。平台侧另行提供完整的 Hugging Face
Qwen3-30B-A3B 权重、配置、tokenizer 和约定版本的 GSM8K parquet 两个 split。
多分片模型目录应提供完整的 safetensors 分片及对应的 `model.safetensors.index.json`。
训练使用 FSDP4、TP2、EP4；同机推理使用 DP4、TP2，统一执行使用 EP8。
训练期间 BF16 Actor 在 NPU 上执行 AdamW，Reference 使用 CPU offload。原生 GRPO 使用 eager、vLLM 同步调度和一级休眠，以避免异步采样结果依赖额外的主机锁页内存。统一执行使用二级休眠。两项 8 卡 ST 均关闭数据加载器的锁页内存，并在下次采样前通过 full gather 发布权重。已有训练配方省略 `rollout.vllm.async_scheduling` 时沿用 vLLM 的原有默认行为。
示例配方读取 `prompt` 和 `extra_info`，请使用与模型和奖励函数匹配的数据格式。

### Jenkins 作业

正式 PR 作业从待测提交的 checkout 根目录运行；
把与该提交 lockfile 匹配的四个 wheel 配置到 checkout 的 `.artifacts/`，并确保该提交包含
门禁脚本、两个 uv 项目和测试源码。源码采用 editable 安装，覆盖 checkout 会改变受测版本。
各并发作业使用独立工作区。平台在每个执行 shell 注入以下设置，
根据真实挂载、设备分配及本机空闲端口调整示例值。

```bash
set -eo pipefail
export PATH="$HOME/.local/bin:$PATH"
# The worker job prologue loads its CANN and ATB environment.
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2
export RL_ST_MODEL=/models/Qwen3-30B-A3B RL_ST_DATA=/data/gsm8k
export RL_ST_DEVICES=0,1,2,3,4,5,6,7
export RL_ST_RESULT_ROOT="$PWD/output/grpo"
mkdir -p reports "$RL_ST_RESULT_ROOT"
```

首次准入顺序执行以下四个入口。常规 PR 可按本文的变更范围表选择阶段。
拆成不同 Jenkins stage 时，每个 shell 重新加载上述环境。

```bash
bash .jenkins/ascend/gate.sh ut -q --junitxml=reports/ut.xml
bash .jenkins/ascend/gate.sh st-pr -q --junitxml=reports/st-pr.xml
export RL_ST_HCCL_BASE_PORT=62000
bash .jenkins/ascend/gate.sh st-grpo -q --junitxml=reports/st-grpo.xml
```

两项 NPU 测试复用完整模型配方，以单机 8 卡运行两步作业。训练端预留 62000–62099，推理端预留 62600–62799。首次部署需分别取得两个通过结果。

```bash
bash .jenkins/ascend/gate.sh st-consistency -q --junitxml=reports/st-consistency.xml
```

Jenkins 记录平台提供的 CANN 版本和 NPU 进程实际加载的 libascendcl.so 路径，同时记录受测 Git SHA、制品版本、设备/驱动/CANN、模型和数据版本，保留
`reports/*.xml`、生成的 YAML 以及 `RL_ST_RESULT_ROOT` 中的结果。
作业应传播脚本退出码。首次准入要求 UT 成功，三个 ST 的 XML **各含一个通过用例，
零失败、零错误、零跳过**。缺报告或被选中的 ST 跳过应判为未完成；
独立平台还需将 Jenkins 状态回传并配置为仓库合并检查。

## GRPO merge and environment gates

| Stage | When to select | Acceptance |
| --- | --- | --- |
| `st-pr` | GRPO PRs | Two CPU/Gloo ranks run real GRPO with controlled rewards and a tiny DDP actor. Check parameter updates, publication order, resume and replica equality. |
| `st-grpo` | New Ascend worker, runtime/lock changes, synchronous training or publication changes | 8 colocated NPUs, full Qwen3-30B-A3B, TP2, FSDP4 and EP4. Both steps must produce rewards and valid tokens, run the optimizer, report finite metrics and publish the expected policy version via full gather. Equal rewards can produce a zero gradient. |
| `st-consistency` | Model onboarding, attention kernels or rollout/replay changes | A two-step model-specific GRPO recipe must produce independent rollout log probabilities. Before **each** update require positive valid-token count, finite metrics, and zero maximum sampled-token log-probability difference from actor replay. |

Run `bash .jenkins/ascend/gate.sh st-pr -q` for the CPU check. For the NPU
stages, load the full environment described below, then run:

```bash
# The worker job prologue loads its CANN and ATB environment.
export RL_ST_MODEL=/models/Qwen3-30B-A3B RL_ST_DATA=/data/gsm8k
export RL_ST_DEVICES=0,1,2,3,4,5,6,7
bash .jenkins/ascend/gate.sh st-grpo -q
bash .jenkins/ascend/gate.sh st-consistency -q
```

No external Jenkins job is provisioned by this checkout.
Run the host gate from the repository root on Linux aarch64 with an Ascend
driver and CANN installed. The checked-in HyperParallel wheel requires CPython
3.12. Install uv once with an existing Python, then load the host toolkit
(adjust its path for your installation).

```bash
python3 -m pip install --user uv==0.13.13
export PATH="$HOME/.local/bin:$PATH"
# The worker job prologue loads its CANN and ATB environment.
OMP_NUM_THREADS=2 bash .jenkins/ascend/gate.sh ut -q
bash .jenkins/ascend/gate.sh st-pr -q
```

UT and st-pr use the lightweight lockfile. Use separate workspaces for concurrent jobs.
Pass pytest options after the stage, e.g. `ut --junitxml=ut.xml`.

On dependency changes, edit [the gate manifest](ascend/pyproject.toml),
run `uv lock --project .jenkins/ascend` and validate both stages before
submitting the manifest and lockfile together. Initial setup needs access
to the configured PyPI mirror, the PyTorch CPU index and, if Python 3.12
is missing, uv's Python download service.

Run `.agent/scripts/check_agents_catalog.py`, pre-commit checks and `./build.sh` before release.

## Full ST on an Ascend 910B worker

Use the full gate bundle for a fresh worker. It contains the source, a separate
Python 3.12 lockfile and the ARM64 wheels for HyperParallel, vLLM (empty backend),
Arctic Inference and the patched V4 attention operator. The lock verifies the
wheel hashes. Public dependencies are downloaded on the first sync.

```bash
# Run in the CANN and ATB environment initialized by the worker.
# Optional: export HYPER_RL_CXX_LIB=/path/to/compatible/lib
source .jenkins/ascend-full/env.sh
uv sync --project .jenkins/ascend-full --locked
```

The V4 wheel requires libstdc++ with GLIBCXX_3.4.29. On a worker with an
older system library, put a compatible GCC runtime library directory first
in LD_LIBRARY_PATH for the job. The validated host used libstdc++ 15.2.0.
Use separate workspaces and scheduler-allocated devices for concurrent jobs.
