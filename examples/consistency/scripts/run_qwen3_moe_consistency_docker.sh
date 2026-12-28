#!/usr/bin/env bash
# Copyright 2026 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "${script_dir}/../../.." && pwd)
workspace_root=$(dirname -- "${repo_root}")
image=${IMAGE:-hyper-rl:0.30.0-a2}
model_root=${MODEL_ROOT:-${workspace_root}/models/Qwen3-30B-A3B}
data_root=${DATA_ROOT:-${workspace_root}/data/gsm8k}
result_root=${RESULT_ROOT:-/tmp/hyper-rl-consistency}
config=${CONFIG:-${script_dir}/../configs/qwen3_moe_4l_rl.yaml}
devices=${DEVICES:-0,1,2,3}
[[ "${devices}" =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*)){3}$ ]] || { printf 'DEVICES must list four NPU IDs\n' >&2; exit 1; }
IFS=',' read -r -a device_list <<<"${devices}"
[[ $(printf '%s\n' "${device_list[@]}" | sort -u | wc -l) -eq 4 ]] || {
    printf 'DEVICES must contain four different NPU IDs\n' >&2; exit 1;
}
for path in "${model_root}/config.json" "${data_root}/train.parquet" "${data_root}/test.parquet" "${config}"; do
    [[ -f "${path}" ]] || { printf 'Missing input: %s\n' "${path}" >&2; exit 1; }
done
image_id=$(docker image inspect "${image}" --format '{{.Id}}')
npu_info=$(npu-smi info)
for device in "${device_list[@]}"; do
    [[ "${npu_info}" == *"No running processes found in NPU ${device} "* ]] || {
        printf 'NPU %s is not idle; select idle cards with DEVICES\n' "${device}" >&2; exit 1;
    }
done
mkdir -p "${result_root}"
result_root=$(cd -- "${result_root}" && pwd)
if [[ ! -d "${result_root}/Qwen3-MoE-4L" ]] && (( $(df -Pk "${result_root}" | awk 'NR==2 {print $4}') < 10 * 1024 * 1024 )); then
    printf 'RESULT_ROOT needs at least 10 GiB free for the cropped checkpoint and run\n' >&2; exit 1
fi
config=$(realpath "${config}")
container="hyper-rl-consistency-$$"
printf 'Local 4-NPU RL: devices=%s results=%s config=%s image=%s\n' "${devices}" "${result_root}" "${config}" "${image_id}"
docker run --rm --name "${container}" --privileged --network=host --shm-size=64g \
    -e "ASCEND_RT_VISIBLE_DEVICES=${devices}" -e PYTHONDONTWRITEBYTECODE=1 \
    -e HCCL_BUFFSIZE \
    -e HCCL_DETERMINISTIC=true -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
    -e "OMP_NUM_THREADS=${OMP_NUM_THREADS:-auto}" -e "MKL_NUM_THREADS=${MKL_NUM_THREADS:-auto}" \
    -e "HYPER_RL_CPU_RESERVE=${HYPER_RL_CPU_RESERVE:-auto}" \
    -e "HYPER_RL_VLLM_CPU_THREADS=${HYPER_RL_VLLM_CPU_THREADS:-1}" \
    -e VLLM_HOST_IP=127.0.0.1 -e GLOO_SOCKET_IFNAME=lo \
    -e "HCCL_SOCKET_IFNAME=${HCCL_SOCKET_IFNAME:-lo}" \
    -e "HCCL_IF_BASE_PORT=${HCCL_IF_BASE_PORT:-62400}" \
    -e "HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-62400-62550}" \
    -e "RESULT_UID=$(id -u)" -e "RESULT_GID=$(id -g)" \
    -v /usr/local/dcmi:/usr/local/dcmi:ro \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
    -v "${repo_root}:/workspace:ro" -v "${model_root}:/models/Qwen3-30B-A3B:ro" \
    -v "${data_root}:/data/gsm8k:ro" -v "${result_root}:/results" \
    -v "${config}:/run-config.yaml:ro" \
    -w /workspace "${image}" /bin/bash -c '
        set -eo pipefail
        source /usr/local/Ascend/cann/set_env.sh
        set -u
        trap "chown -R ${RESULT_UID}:${RESULT_GID} /results" EXIT
        mkdir -p /results/run
        rm -f /results/run/consistency.json
        cp /opt/hyper-rl/v4-wheel.sha256 /results/run/
        unset VLLM_PLUGINS
        export PYTHONPATH=/workspace:${PYTHONPATH:-}
        # Resolve inside the container, before Torch import or torchrun defaults.
        # Apply the same YAML overrides that the training entrypoint will read.
        cpu_threads=$(python -m hyper_rl.utils.cpu_threads --config /run-config.yaml \
            --local-world-size 4 --report /results/run/cpu-threads.json "$@")
        export OMP_NUM_THREADS="$cpu_threads" MKL_NUM_THREADS="$cpu_threads"
        bash docker/install_runtime.sh
        python -m pip freeze > /results/run/environment.txt
        python examples/consistency/scripts/prepare_checkpoint.py \
                --source /models/Qwen3-30B-A3B --output /results/Qwen3-MoE-4L --layers 4 --reuse
        timeout --signal=TERM --kill-after=60s 7200s \
            python -m torch.distributed.run --standalone --local-addr=127.0.0.1 --nproc_per_node=4 \
            examples/consistency/scripts/run_consistency.py /run-config.yaml \
            --report /results/run/consistency.json "$@" 2>&1 | tee /results/run/train.log
    ' hyper-rl-consistency "$@"
