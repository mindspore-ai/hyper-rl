# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

# A2 includes the Agent runtimes. For Ascend 950 supply the matching A5 base and wheels.
ARG BASE_IMAGE=swr.cn-east-3.myhuaweicloud.com/huawei-hyper-rl/hyper-rl@sha256:ee0e756bd5905e762039b0bac5339e28756d350da356251ff9f1c71b634c8f7d
FROM ${BASE_IMAGE}
ARG DEVICE=a2
ARG OP_WHEEL_SHA256
SHELL ["/bin/bash", "-eo", "pipefail", "-c"]
WORKDIR /opt/hyper-rl
COPY .artifacts/runtime/ /wheels/
COPY .artifacts/*.whl .artifacts/manifest.json .artifacts/
COPY requirements.txt pyproject.toml MANIFEST.in ./
COPY docker/install_runtime.sh docker/
ENV HYPER_PARALLEL_PLATFORM=torch HYPER_RL_DEVICE=${DEVICE}
RUN export PIP_NO_INDEX=1 PIP_FIND_LINKS="/wheels /opt/hyper-rl/.artifacts" TORCH_DEVICE_BACKEND_AUTOLOAD=0 && \
    python -m pip install --no-cache-dir -r requirements.txt peft==0.21.2 accelerate==1.12.0 && \
    python -c 'from importlib.metadata import version; assert all(version(p).split("+")[0] == "0.30.0" for p in ("vllm", "vllm-ascend"))' && \
    python -m pip show "flash-linear-attention-npu-${DEVICE}" >/dev/null && \
    case "$DEVICE" in \
      a2) hash=${OP_WHEEL_SHA256:-5ef04a872b1be2c812bb0c36c17ba4776a4b5f9b9eabb24eab0a56a139a497c9} && \
          echo "$hash  /wheels/flash_attn_npu-0.5.0+hpbi1-cp312-cp312-linux_aarch64.whl" | sha256sum -c && \
          python -m pip install --no-cache-dir 'flash-attn-npu==0.5.0+hpbi1' && \
          echo "$hash" > v4-wheel.sha256 && \
          test "$(codex --version)" = "codex-cli 0.152.1" && \
          python -c 'from importlib.metadata import version; import deepseek_harness; assert version("deepseek-harness-sdk") == "0.1.1rc1"' ;; \
      a5) hash=${OP_WHEEL_SHA256:-c055f74ba1ef4e3ecda31cd1fd40e99351cfe906735364830fc465df7f14afe3} && \
          echo "$hash  /wheels/hyper_multicore-0.1.0.dev0-cp312-cp312-linux_aarch64.whl" | sha256sum -c && \
          python -m pip install --no-cache-dir hyper-multicore==0.1.0.dev0 expecttest==0.3.0 \
          fastapi==0.136.0 starlette==1.10.0 opencv-python-headless==4.11.0.86 \
          plotly==6.3.0 matplotlib==3.10.6 colorlog==6.9.0 msguard==0.0.8 ;; \
      *) exit 2 ;; \
    esac
COPY hyper_rl/ hyper_rl/
RUN export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PIP_NO_INDEX=1 && \
    bash docker/install_runtime.sh && \
    patch_file=$(python -m hyper_rl.unified_execution.patches vllm-shutdown) && \
    src=/vllm-workspace/vllm && \
    (git -C "$src" apply --reverse --check "$patch_file" 2>/dev/null || git -C "$src" apply "$patch_file") && \
    git -C "$src" apply --reverse --check "$patch_file" && \
    if [[ "$DEVICE" == a5 ]]; then \
      source "$(command -v hyper_multicore_set_env.bash)" && \
      LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$ASCEND_HOME_PATH/aarch64-linux/devlib" python -m hyper_rl.unified_execution.patches.build_indexer_950 /opt/hyper-rl/opp; \
    fi
WORKDIR /workspace
ENTRYPOINT ["/bin/bash", "-ec", "source /usr/local/Ascend/ascend-toolkit/set_env.sh; source /usr/local/Ascend/cann-9.2.1/share/info/ascendnpu-ir/bin/set_env.sh; source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=${ATB_CXX_ABI:-1}; if [[ -d /opt/hyper-rl/opp ]]; then source \"$(command -v hyper_multicore_set_env.bash)\"; export ASCEND_OPP_PATH=/opt/hyper-rl/opp; fi; exec \"$@\"", "--"]
CMD ["/bin/bash"]
