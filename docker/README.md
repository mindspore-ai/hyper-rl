# Hyper-RL Runtime Image

**English** | [简体中文](README.zh.md)

## Pull from Huawei Cloud

Use a Linux ARM64 host with Docker and a matching Ascend driver. Check device type and availability with `npu-smi info`.
The published images include HyperParallel, Hyper-RL, its vLLM plugin and the device patches. No wheel installation or local image build is required.

| Device | Image | Workloads |
| --- | --- | --- |
| Ascend 910B | `hyper-rl:0.30.0-a2` | Qwen3 native and unified, Agent controllers, Search-R1, SWE and code training |
| Ascend 950 | `hyper-rl:0.30.0-a5` | [DeepSeek-V4.1 BF16](../hyper_rl/unified_execution/models/deepseek_v41/README.md) |

Use the same Bash session throughout. Set `DEVICE=a5` for Ascend 950 or `DEVICE=a2` for Ascend 910B.
This checkout uses HyperParallel `55584f6d`. Multi-rank Qwen3 training without sequence parallelism relies on its PIK gradient reduction. Pull the matching image from SWR and refresh the local launcher tag when upgrading.

```bash
DEVICE=a5
REGISTRY=swr.cn-east-3.myhuaweicloud.com
IMAGE="hyper-rl:0.30.0-$DEVICE"
REMOTE="$REGISTRY/huawei-hyper-rl/${IMAGE}-hp55584f6d"
docker pull "$REMOTE" && \
  docker image inspect --format '{{.Id}} {{.Architecture}} {{.RepoDigests}}' "$REMOTE" && \
  docker tag "$REMOTE" "$IMAGE"
```

Check for `arm64` and compare `RepoDigests` with the table. If access is denied, run `docker login "$REGISTRY"` with a read-enabled SWR account, enter credentials at the prompt and retry.

| SWR tag | Manifest digest |
| --- | --- |
| `0.30.0-a2-hp55584f6d` | `sha256:90412f548122caab8ea4e03e5c9fc3b03d3c26ae61706e9346114ca5c10d40ba` |
| `0.30.0-a5-hp55584f6d` | `sha256:2fcc0635a0aeb892cd08928bcf2a6cb498874547231a6a47ec209b06d16ae418` |

## Run a two-device check

Start in the matching Hyper-RL checkout. Reserve devices 0 and 1 for the duration of the two-step synchronous GRPO run. Adjust the host paths for your model and data.

- Both recipes read `../data/gsm8k/{train,test}.parquet`. See [GSM8K](../examples/gsm8k/README.md) for the format.
- A2 uses a full [Qwen3-4B](../examples/consistency/README.md#qwen3-4b) checkpoint and tokenizer in `../models/Qwen3-4B/`.
- A5 uses a cropped BF16 [DS4.1 checkpoint](../hyper_rl/unified_execution/models/deepseek_v41/README.md#模型目录与配方) in `../models/ds41-hp/` and `../models/ds41-hp-paged/`. Check that the paged weights and Engram assets resolve under `/models` inside the container.

Use this privileged container only on a dedicated host where you have permission. Preserve the entrypoint to load CANN and the A5 operator environment.
Training uses ports `62400-62550` and rollout uses `62600-62799`. The hostname mapping supports local weight publication.

- A2 runs with networking disabled.
- A5 uses host networking. MegaMoE requires a running non-loopback interface for SHMEM initialization. Selecting `lo` causes `SHMEM bootstrap failed`. The example uses the default IPv4 route. If the host has multiple interfaces or lacks a default route, inspect `ip -br -4 addr show up` and set `SHMEM_UID_SOCK_IFNAME` before starting. The vLLM API still binds to `127.0.0.1`.

The A5 example writes `ds41-2npu.yaml` to the results directory. It reserves 2 GiB of KV cache per worker to avoid fluctuations in free device memory during colocated startup. Explicit `kv_cache_memory_bytes` takes precedence over automatic sizing. This budget targets the four-layer short-sequence check. Reassess it for more layers, longer requests or higher concurrency.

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

Require a zero exit code and inspect `$RESULTS/run/consistency.json` on the host. Expect `passed: true`, `completed_steps: 2`, positive `audited_actions` and zero `bit_mismatches` at every step.
For regular training replace the final audit command with `torchrun --standalone --nproc-per-node=2 scripts/train_rl.py "$recipe"`. See [other topologies](../hyper_rl/unified_execution/README.md#选择配方).

If vLLM reports `Error in memory profiling` and free memory increased during startup, check for other workloads allocating or releasing memory with `npu-smi info`. Start a fresh container once the devices are available.

## Optional source build

Use [one Dockerfile](Dockerfile) for both ARM64 targets.
Both use Python 3.12, CANN 9.2.1, PyTorch 2.10.0, torch-npu 2.10.0.post7,
Transformers 5.14.1, vLLM and vLLM-Ascend 0.30.0. Each image installs the Hyper-RL plugin and [shutdown patch](../hyper_rl/unified_execution/README.md#vllm-停服顺序).

From the repository root, prepare **one target at a time**. Pull the matching base first or supply its verified local copy with `--build-arg BASE_IMAGE=...`.
The [checked-in wheels](../.artifacts/manifest.json) supply HyperParallel, OmegaConf and ANTLR. Stage additional wheels under `.artifacts/runtime/` in the build checkout. Git ignores this directory.

- Both targets need `peft==0.21.2` and `accelerate==1.12.0`.
- A2 source builds require the consistency base pinned in the Dockerfile. This build used a cached copy with image ID `f139fa4776cf`. Stage the [V4 wheel](#构建-v4-补丁-wheel) for Ascend 910. The resulting image includes Codex CLI 0.152.1 and DeepSeek Harness SDK/runtime 0.1.1rc1.
- A5 needs the [patched Hyper-Multicore wheel](../hyper_rl/unified_execution/models/deepseek_v41/README.md#950-megagate) with both host and arch35 kernels. The build compiles the BF16 Indexer using CANN development libraries. The A5 base requires additional offline packages listed in [the installation guide](../docs/installation.md#ascend-950-wheels).

The build checks the selected operator wheel against its tested SHA-256. For a separately built and verified wheel, pass its approved digest with `--build-arg OP_WHEEL_SHA256=...`.

```bash
# A2
docker build --network none -f docker/Dockerfile -t hyper-rl:0.30.0-a2 .

# A5
docker build --network none -f docker/Dockerfile --build-arg DEVICE=a5 \
  --build-arg BASE_IMAGE=quay.io/ascend/vllm-ascend@sha256:5d6ce41217e2b8010f77efa7cb3fe7c364ab93ce435a70a8f0e839db0b9e24f8 \
  -t hyper-rl:0.30.0-a5 .
```

## Independent Codex Candidate Containers for Search-R1

Training/inference continues to use the runtime image above. Search-R1 candidates use the separate `hyper-rl-codex:0.152.1-arm64` image,
containing only the unmodified Codex binary, Python, Bash, Git, and required search tools; it excludes Torch, vLLM, CANN, and model weights.
This tag is a local build artifact, not a published image address. Build it on the candidate execution host:

```bash
docker build --network host -f docker/Dockerfile.codex --build-arg AGENT_IMAGE=hyper-rl:0.30.0-a2 \
  -t hyper-rl-codex:0.152.1-arm64 docker
```

The Dockerfile pins the base image and Codex source, verifies the CLI binary's SHA256 and version, and accepts existing offline images through
`BASE_IMAGE` and `AGENT_IMAGE` build arguments. Record the actual Image ID; images from different sources are not equivalent builds.
`--network host` applies only during the build; candidates still run with `network=none`.
The launcher's `--image` selects the training image; `--candidate-image` selects the candidate image. Candidate tools are verified separately before training,
with Image ID, size, and versions recorded in `candidate-runtime.json`. All candidates in the run use the resolved immutable ID.
The image build precompiles the Python standard library so read-only candidates do not repeatedly compile modules at startup.

Candidates share `DockerWorkspace` and the Codex execution relay with repository tasks. Each episode still creates a clean container,
without a container pool. No NPU or Docker socket is mounted: only the current question's workspace, a separate Codex home, and read-only articles.
CPU candidates explicitly use `runc` to avoid inheriting the host's accelerator runtime; training/inference containers retain their existing runtime.
The host relay forwards model requests through the current session's Unix socket; containers cannot access training administration endpoints or external networks.
Isolation probes run inside the actual candidate container, without a separate probe container, and still check file scope, read-only articles, and non-root identity per question.
`execution-timing.json` records queueing, container startup, relay, isolation checks, CLI execution, and cleanup durations.
The host executor writes raw output to the session's `container/` directory for collection by the controller; they do not share writable log files.

Candidate environments explicitly set `SHELL=/bin/bash`. When `SHELL` is absent, the pinned CLI's `portable-pty 0.9.0` dependency
uses the non-thread-safe `getpwuid` to find the default shell; concurrent TTY creation can cause native crashes.
The generic Codex launcher preserves existing `SHELL` settings, and the candidate executor supplies missing values; neither rewrites tool arguments nor disables TTYs.
Signal termination preserves the signal name and negative exit code, returning `128 + signal`; container-boundary records retain Docker `State`.

R3 collection and model computation occur in the training/inference container; see [MoE R3](../docs/moe_code_agent.md#moe-r3).
The model-free test `tests/st/search_r1_isolation.py` validates tools and request relay boundaries; it does not replace NPU training acceptance.

## SandboxFusion Image for Single-Turn Code

The sandbox service is independent of training and inference images and requires no NPU. Public image:
`swr.cn-east-3.myhuaweicloud.com/huawei-hyper-rl/sandboxfusion-python:v2-arm64`.

```bash
docker pull swr.cn-east-3.myhuaweicloud.com/huawei-hyper-rl/sandboxfusion-python:v2-arm64
```

| Item | Value |
| --- | --- |
| Platform | `linux/arm64`, Python 3.12.13 / Debian bookworm slim |
| SWR manifest digest | `sha256:edcb45e18b4b7d4f608df13ee9436a504087fb7d7213cabdac42b26654086069` |
| Image ID | `sha256:5f5c291ba3d15d9ec20bc3b5695f87f107ee26d39c86817d92283fbd79a0f856` |
| Unpacked size | Approximately 192 MB |
| Base image ARM64 digest | `sha256:3f9c7f75b916e8279e24136d7a57769aba9e193715be52570417698c52d6eed0` |
| SandboxFusion revision | `469de0845cb7d665bc68044d541aa3aa28c5b30a` |

Download the published image directly; no build in this repository is required. Verify its identity after pulling:

```bash
sandbox_image=swr.cn-east-3.myhuaweicloud.com/huawei-hyper-rl/sandboxfusion-python:v2-arm64
docker image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}} {{json .RepoDigests}}' "$sandbox_image"
```

The image contains only Python HTTP service and executor dependencies.
The service uses `/opt/sandbox-server`; candidates use `/opt/candidate`, containing only the standard library and no pip.
Runtime system tools are bash, coreutils, util-linux, mount, sudo, iproute2, cgroup-tools, procps, and tini for reaping child processes.
Compilers are used only at build time and excluded from the final image. The image contains no Torch, vLLM, CANN, Conda, or other language runtimes.

Candidates run as non-root, with no bridge network, a 1 MiB limit on combined raw stdout/stderr,
and cleanup of timed-out processes. The service accepts only Python requests, loads no dataset/database backend, and imports no training code.
`agentic.code.runtime_version` uses the Image ID above, not the registry manifest or base-image digest.
When replacing the image explicitly, update the actual Image ID and revalidate isolation and execution contracts.
The complete system package list is stored at `/opt/sandboxfusion/system-packages.lock` in the image.

See the [code example](../examples/code/README.md#sandboxfusion-deployment) for startup, cgroups, and isolation requirements.
Real ST covers correct/incorrect answers, exceptions, timeouts, output limits, candidate permissions/dependencies/network, and cross-request file isolation.
Ordinary CPU UT does not start the service. Sandbox image replacements can validate this execution contract without rerunning NPU training.

## Repository Code Agent and the Qwen3.5 Family

Use the A2 controller image for 9B and 27B jobs. Keep each SWE-Smith repository’s candidate and grader environments separate.
Check tool versions, model mounts and the per-task image manifest before launch.

Nonprivileged NPU controllers map required `davinci`, `davinci_manager`, `devmm_svm`, and `hisi_hdc` devices
and mount drivers read-only. Users need device/socket group permissions, a matching UID entry, and writable home/cache directories.
Check read access to CANN and operator directories as well. `ASCEND_RT_VISIBLE_DEVICES` uses in-container enumeration:
if only four physical devices are mapped, container IDs are 0–3. Validate a small operator and actual device occupancy under the same user before launch.
Before model loading, ensure `torch.npu.device_count()` matches the planned count to prevent accidental CPU mesh construction after device discovery failure.

Candidates and graders use `pids_limit=1024`, leaving room for CLI and pytest threads.
CPU-only controllers receive no NPU and set `TORCH_DEVICE_BACKEND_AUTOLOAD=0`.
SWE preparation, training/resume commands, graph configuration, and acceptance boundaries are maintained in the
[Code Agent example](../examples/swe_smith/README.md).

## 构建 V4 补丁 wheel

发布的 A2 运行镜像已内置 V4。需要自行编译时，请确认本机已缓存构建脚本指定的基底 `f139fa4776cf`，再从仓库根目录执行。

```bash
bash docker/build_v4_wheel.sh ../wheels/v4-build
```

[构建脚本](build_v4_wheel.sh)在固定一致性镜像的临时容器中下载源码、应用补丁、编译并导出产物，
不挂载 NPU；输出目录须为空。固定 FlashAttention NPU 提交
`2e5320494cb474365bacaf42c94abf0c7de0affc`（0.5.0）及 CATLASS 提交
`769cd40a8716b28650b6bebb08db4834eea4462f`，只编译 Ascend 910 的 V4，版本标记为 `0.5.0+hpbi1`。
构建使用镜像内的 CANN/Torch 工具链，强制从源码编译，不下载上游预编译 wheel。
输出包括 wheel、`SHA256SUMS`、`build.json`、依赖清单和构建日志；临时源码与编译缓存随容器删除。

已有完整 Git 源码和 CATLASS 子模块时，可离线构建；脚本导出固定提交，不使用工作区改动：

```bash
SOURCE_DIR=/path/to/flash-attention-npu \
  bash docker/build_v4_wheel.sh ../wheels/v4-build
```

将产物与 `SHA256SUMS` 对照后，把 wheel 放入 `.artifacts/runtime/` 再构建 A2 运行镜像。
