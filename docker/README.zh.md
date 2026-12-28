# Hyper-RL 运行镜像

[English](README.md) | **简体中文**

## 从华为云拉取镜像

在 Linux ARM64 主机上安装 Docker 和匹配的 Ascend 驱动。用 `npu-smi info` 确认设备型号和空闲卡。
镜像已安装 HyperParallel、Hyper-RL、vLLM 插件和相应的算子补丁。使用发布镜像时可跳过源码构建和 wheel 安装。

| 硬件 | 本地镜像 | 使用场景 |
| --- | --- | --- |
| Ascend 910B | `hyper-rl:0.30.0-a2` | Qwen3 原生与统一执行、Agent controller、Search-R1、SWE 与代码训练 |
| Ascend 950 | `hyper-rl:0.30.0-a5` | [DeepSeek-V4.1 BF16 训推一致性](../hyper_rl/unified_execution/models/deepseek_v41/README.md) |

在同一个 Bash 终端中操作。Ascend 950 使用 `DEVICE=a5`，Ascend 910B 使用 `DEVICE=a2`。
本版本使用 HyperParallel `55584f6d`。Qwen3 多卡非 SP 训练依赖该版本的 PIK 梯度求和。升级代码时请重新拉取镜像，并用下面的命令更新启动器使用的本地短标签。

```bash
DEVICE=a5
REGISTRY=swr.cn-east-3.myhuaweicloud.com
IMAGE="hyper-rl:0.30.0-$DEVICE"
REMOTE="$REGISTRY/huawei-hyper-rl/${IMAGE}-hp55584f6d"
docker pull "$REMOTE" && \
  docker image inspect --format '{{.Id}} {{.Architecture}} {{.RepoDigests}}' "$REMOTE" && \
  docker tag "$REMOTE" "$IMAGE"
```

检查架构为 `arm64`，并将输出的 `RepoDigests` 与下表对照。收到权限错误时，使用有读取权限的账号执行 `docker login "$REGISTRY"`，按提示输入 SWR 凭据后重试。

| SWR 标签 | 清单摘要 |
| --- | --- |
| `0.30.0-a2-hp55584f6d` | `sha256:90412f548122caab8ea4e03e5c9fc3b03d3c26ae61706e9346114ca5c10d40ba` |
| `0.30.0-a5-hp55584f6d` | `sha256:2fcc0635a0aeb892cd08928bcf2a6cb498874547231a6a47ec209b06d16ae418` |

## 双卡运行与验收

从匹配本版本的 Hyper-RL 仓库根目录运行。示例在 0、1 号卡上运行两步同步 GRPO。请在整个运行期间为该作业预留这两张卡。模型与数据需自行准备，按实际位置调整宿主目录。

- 两端都需要 `../data/gsm8k/{train,test}.parquet`，格式见 [GSM8K](../examples/gsm8k/README.zh.md)。
- A2 需要 `../models/Qwen3-4B/` 下的完整权重和 tokenizer，见 [Qwen3 配方](../examples/consistency/README.md#qwen3-4b)。
- A5 需要 `../models/ds41-hp/` 和 `../models/ds41-hp-paged/`。按 [DS4.1 手册](../hyper_rl/unified_execution/models/deepseek_v41/README.md#模型目录与配方)准备裁剪的 BF16 模型，确保分页权重链接和 Engram 路径在容器的 `/models` 下可访问。

以下示例使用特权容器，仅在已获授权的专用主机运行。保留镜像入口以加载 CANN、Hyper-Multicore 和 A5 Indexer。
训练端口段为 `62400-62550`，推理端口段为 `62600-62799`。回环主机名映射供本机权重发布使用。

- A2 使用隔离网络。
- A5 使用宿主网络。MegaMoE 的 SHMEM 初始化需要运行中的非回环网卡，`lo` 会导致 `SHMEM bootstrap failed`。示例选取默认 IPv4 路由对应的网卡。若有多张网卡或没有默认路由，请用 `ip -br -4 addr show up` 检查并提前设置 `SHMEM_UID_SOCK_IFNAME`。vLLM 服务仍绑定 `127.0.0.1`。

A5 示例在结果目录生成 `ds41-2npu.yaml`，为每个推理 worker 固定 2 GiB KV 缓存。共卡时其他进程释放显存可能干扰 vLLM 的自动估算。显式设置 `kv_cache_memory_bytes` 后，KV 容量以该值为准。这个预算仅用于四层裁剪模型的短序列验收，增加层数、序列长度或并发前应重新评估。

```bash
MODELS=$(realpath ../models)
GSM8K=$(realpath ../data/gsm8k)
RESULTS=$(mktemp -d "$PWD/../results-$DEVICE-XXXXXX")
echo "$RESULTS"
(
set -eo pipefail
npu-smi info
if [[ $DEVICE == a5 ]]; then
    nic=${SHMEM_UID_SOCK_IFNAME:-$(ip -4 route show default | awk '{for (i=1; i<NF; i++) if ($i=="dev") {print $(i+1); exit}}')}
    if [[ -z $nic || $nic == lo ]] || ! ip -o -4 addr show up dev "$nic" scope global | grep -q 'inet '; then
        echo "Set SHMEM_UID_SOCK_IFNAME to an active IPv4 interface" >&2
        exit 1
    fi
    network=(--network host --add-host "$(hostname):127.0.0.1" -e "SHMEM_UID_SOCK_IFNAME=$nic")
else
    network=(--network none --hostname hyper-rl --add-host hyper-rl:127.0.0.1)
fi
docker run --rm -i --privileged --shm-size=64g \
  "${network[@]}" \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v "$PWD:/workspace:ro" -w /workspace \
  -v "$MODELS:/models:ro" -v "$GSM8K:/data/gsm8k:ro" -v "$RESULTS:/results" \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1 -e HCCL_DETERMINISTIC=true -e HCCL_BUFFSIZE=384 \
  -e HCCL_IF_BASE_PORT=62400 -e HCCL_NPU_SOCKET_PORT_RANGE=62400-62550 \
  -e HCCL_SOCKET_IFNAME=lo -e GLOO_SOCKET_IFNAME=lo \
  -e VLLM_HOST_IP=127.0.0.1 -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  -e OMP_NUM_THREADS=4 -e MAX_JOBS=4 -e PYTHONDONTWRITEBYTECODE=1 \
  -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
  "$IMAGE" bash -s <<'RL'
set -eo pipefail
export PYTHONPATH="/workspace${PYTHONPATH:+:$PYTHONPATH}"
getent hosts "$(hostname)"
python -c 'import torch, torch_npu, hyper_rl; print(hyper_rl.__file__, torch.npu.get_device_name(0), torch.npu.device_count())'
if [[ $HYPER_RL_DEVICE == a5 ]]; then
    recipe=/results/ds41-2npu.yaml
    sed '/^    gpu_memory_utilization:/a\    kv_cache_memory_bytes: 2147483648' \
      examples/gsm8k/configs/deepseek_v41_unified_2npu.yaml > "$recipe"
else
    recipe=examples/consistency/configs/qwen3_4b_rl.yaml
fi
torchrun --standalone --local-addr=127.0.0.1 --nproc-per-node=2 \
  examples/consistency/scripts/run_consistency.py "$recipe" \
  --train.max_steps=2 --audit-actions --report /results/run/consistency.json
RL
)
```

检查容器退出码为 0，并在宿主机查看 `$RESULTS/run/consistency.json`。应有 `passed: true`、`completed_steps: 2`，每步 `audited_actions > 0` 且 `bit_mismatches: 0`。
常规训练可将最后的验收命令换为 `torchrun --standalone --nproc-per-node=2 scripts/train_rl.py "$recipe"`。更多拓扑见[统一执行指南](../hyper_rl/unified_execution/README.md#选择配方)。

如 vLLM 报 `Error in memory profiling` 且测量结束时的空闲显存多于初始值，先用 `npu-smi info` 核实是否有其他作业在占用或释放显存。待设备空闲后重新启动容器。

## 从源码构建镜像（可选）

两种 ARM64 设备共用一份 [Dockerfile](Dockerfile)。
两端使用 Python 3.12、CANN 9.2.1、PyTorch 2.10.0、torch-npu 2.10.0.post7、Transformers 5.14.1 和 vLLM / vLLM-Ascend 0.30.0。
构建时安装 Hyper-RL 插件并应用 [vLLM 停服补丁](../hyper_rl/unified_execution/README.md#vllm-停服顺序)。

在仓库根目录按目标设备分别构建。先准备对应的基底镜像，已有同一镜像的本地副本时可通过 `--build-arg BASE_IMAGE=...` 指定。
仓库[自带的三个 wheel](../.artifacts/manifest.json)提供 HyperParallel、OmegaConf 和 ANTLR。
将以下额外 wheel 放在构建目录的 `.artifacts/runtime/` 下。该目录由 Git 忽略，每次只放目标设备所需的制品。

- 两种设备都需要 `peft==0.21.2` 和 `accelerate==1.12.0`。
- A2 源码构建需要 Dockerfile 固定的 0.30 基底。本次使用本地缓存的镜像 ID `f139fa4776cf`。请另行准备 [Ascend 910 V4 wheel](README.md#构建-v4-补丁-wheel)。镜像包含 Codex CLI 0.152.1 和 DeepSeek Harness SDK/runtime 0.1.1rc1。
- A5 需要已包含 Host 库和 arch35 内核的 [Hyper-Multicore 补丁 wheel](../hyper_rl/unified_execution/models/deepseek_v41/README.md#950-megagate)，以及[离线依赖](../docs/installation.md#ascend-950-wheels)。Indexer BF16 内核由 CANN 开发库在镜像内编译。

构建时会校验目标设备算子 wheel 的 SHA-256。自行编译并验证后，可通过 `--build-arg OP_WHEEL_SHA256=...` 指定已核验的摘要。

```bash
# A2
docker build --network none -f docker/Dockerfile -t hyper-rl:0.30.0-a2 .

# A5
docker build --network none -f docker/Dockerfile --build-arg DEVICE=a5 \
  --build-arg BASE_IMAGE=quay.io/ascend/vllm-ascend@sha256:5d6ce41217e2b8010f77efa7cb3fe7c364ab93ce435a70a8f0e839db0b9e24f8 \
  -t hyper-rl:0.30.0-a5 .
```

## Search-R1 的独立 Codex 候选容器

训练/推理仍使用上面的运行镜像。Search-R1候选使用独立的`hyper-rl-codex:0.152.1-arm64`，
仅包含原版Codex二进制、Python、Bash、Git和必要搜索工具；不包含Torch、vLLM、CANN或模型权重。
该标签是本地构建产物，不是已发布的镜像地址。在候选执行宿主构建：

```bash
docker build --network host -f docker/Dockerfile.codex --build-arg AGENT_IMAGE=hyper-rl:0.30.0-a2 \
  -t hyper-rl-codex:0.152.1-arm64 docker
```

构建文件固定基础镜像与Codex来源，并校验CLI二进制SHA256和版本。已有离线镜像可通过
`BASE_IMAGE`、`AGENT_IMAGE`构建参数指定；须记录实际Image ID，不将不同来源视作同一构建。
`--network host`仅用于镜像构建，候选运行时仍是`network=none`。
启动器的`--image`选择训练镜像，`--candidate-image`选择候选镜像；启动训练前单独核验候选工具，
将Image ID、大小和版本写入`candidate-runtime.json`，本次所有候选使用解析后的不可变ID。
镜像构建时预编译Python标准库，避免只读候选在每次启动时重复编译模块。

候选使用与仓库任务共用的`DockerWorkspace`及Codex执行中继；每个episode仍创建干净容器，
不使用容器池。不挂载NPU或Docker socket，仅挂载本题工作目录、独立Codex home和只读文章。
CPU候选显式使用`runc`，避免继承宿主的加速器运行时；训练/推理容器继续使用其原有运行时。
由宿主中继通过当前会话的Unix socket转发模型请求；容器不能访问训练管理接口或外部网络。
隔离探针在正式候选容器内执行，不再另建探针容器；仍逐题检查文件范围、只读文章和非root身份。
`execution-timing.json`记录排队、容器启动、中继、隔离检查、CLI执行和清理耗时。
宿主执行器将原始输出写入会话的`container/`目录，再由控制器收集；两者不共用可写日志文件。

候选启动环境显式设置`SHELL=/bin/bash`。固定CLI依赖的`portable-pty 0.9.0`在缺少`SHELL`时，
会使用非线程安全的`getpwuid`查询默认shell；并发TTY创建可能触发原生崩溃。
通用Codex启动器保留已有`SHELL`设置，候选执行器补齐缺失值；不改写工具参数或关闭TTY。
进程被信号终止时保留信号名和负退出码，返回`128 + signal`；容器边界记录保留Docker `State`。

R3 采集与模型计算发生在训练/推理容器中，见 [MoE R3](../docs/moe_code_agent.zh.md#moe-r3)。
无模型隔离测试 `tests/st/search_r1_isolation.py` 验证工具和请求转发边界，不代替 NPU 训练验收。

## 单轮 code 的 SandboxFusion 镜像

沙箱服务独立于训练和推理镜像，不需要 NPU。公开镜像：
`swr.cn-east-3.myhuaweicloud.com/huawei-hyper-rl/sandboxfusion-python:v2-arm64`。

```bash
docker pull swr.cn-east-3.myhuaweicloud.com/huawei-hyper-rl/sandboxfusion-python:v2-arm64
```

| 项目 | 值 |
| --- | --- |
| 平台 | `linux/arm64`，Python 3.12.13 / Debian bookworm slim |
| SWR manifest digest | `sha256:edcb45e18b4b7d4f608df13ee9436a504087fb7d7213cabdac42b26654086069` |
| Image ID | `sha256:5f5c291ba3d15d9ec20bc3b5695f87f107ee26d39c86817d92283fbd79a0f856` |
| 展开大小 | 约 192 MB |
| 基础镜像 ARM64 digest | `sha256:3f9c7f75b916e8279e24136d7a57769aba9e193715be52570417698c52d6eed0` |
| SandboxFusion revision | `469de0845cb7d665bc68044d541aa3aa28c5b30a` |

直接下载上述已发布镜像，无需在本仓库构建。拉取后核对身份：

```bash
sandbox_image=swr.cn-east-3.myhuaweicloud.com/huawei-hyper-rl/sandboxfusion-python:v2-arm64
docker image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}} {{json .RepoDigests}}' "$sandbox_image"
```

镜像仅保留 Python HTTP 服务与执行器依赖。
服务使用 `/opt/sandbox-server`，候选使用仅含标准库、无 pip 的 `/opt/candidate`。
运行系统工具为 bash、coreutils、util-linux、mount、sudo、iproute2、cgroup-tools、procps，以及回收退出子进程的 tini；
编译工具仅在构建阶段使用，不进入最终镜像。镜像不包含 Torch、vLLM、CANN、Conda 或其他语言运行时。

沙箱以非 root 身份执行候选程序，使用无桥网络隔离，限制合并 stdout/stderr 原始输出为 1 MiB，
并清理超时进程；服务仅开放 Python 请求，不加载数据集/数据库后端，也不引入训练代码。
`agentic.code.runtime_version` 使用上表的 Image ID，不使用 registry manifest 或基础镜像 digest。
若显式更换镜像，须同步实际 Image ID 并重新验证隔离和执行合同。
完整系统包清单保存在镜像 `/opt/sandboxfusion/system-packages.lock`。

启动方式、cgroup 与隔离要求见 [code 示例](../examples/code/README.zh.md#sandboxfusion-部署)。
真实 ST 覆盖正确/错误答案、异常、超时、输出限制、候选权限/依赖/网络及跨请求文件隔离；
普通 CPU UT 不启动服务。更换沙箱镜像无需重新执行 NPU 训练即可验证此执行合同。

## 仓库型 Code Agent 与 Qwen3.5 家族

9B 和 27B 任务使用 A2 controller 镜像。SWE-Smith 候选和 grader 继续按仓库任务使用专用镜像。
启动前核对工具版本、模型挂载和任务镜像清单。

非特权 NPU controller 映射所需 `davinci`、`davinci_manager`、`devmm_svm` 和 `hisi_hdc`，
只读挂载驱动；用户须有设备及 socket 的属组权限、匹配 UID 的用户记录和可写家目录/缓存。
同时核对 CANN 和算子目录读取权限。`ASCEND_RT_VISIBLE_DEVICES` 使用容器内枚举编号；
例如只映射四张物理卡时，容器内编号为 0–3。启动前用同一用户核验小算子及实际占卡。
模型加载前核对 `torch.npu.device_count()` 与计划卡数一致，避免设备发现失败后意外构建 CPU 网格。

候选和 grader 的 `pids_limit` 使用 1024，为 CLI 与 pytest 线程留出空间。
纯 CPU controller 不分配 NPU，设置 `TORCH_DEVICE_BACKEND_AUTOLOAD=0`。
SWE 准备、训练/恢复命令、图配置和验收边界统一见
[Code Agent 示例](../examples/swe_smith/README.zh.md)。
