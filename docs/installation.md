# Standalone HyperRL setup

[Pull the A2 or A5 runtime from Huawei Cloud SWR](../docker/README.md#pull-from-huawei-cloud). Both include the vLLM plugin and the same HyperParallel build.
Run the [two-device example](../docker/README.md#run-a-two-device-check) with the matching checkout, model and data.
The remaining steps apply to updating a checkout or rebuilding an image.
[UPSTREAM.json](../UPSTREAM.json) distinguishes the original RL extraction from the HP source revision.
The [manifest](../.artifacts/manifest.json) pins HP `55584f6d` for CPython 3.12 on Linux aarch64, OmegaConf and its ANTLR runtime.
These wheels are inputs to `uv.lock` and the offline installer. The [CI guide](../.jenkins/README.md) lists extra NPU test artifacts.

When you change the installed package or plugin registration, run these commands inside the container from the mounted repository root.

```bash
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
bash docker/install_runtime.sh
python scripts/train_rl.py --help
```

The installer builds the plugin package in temporary storage, checks the installed dependencies and verifies `vllm.general_plugins`.
Choose a complete recipe from the [execution guide](../hyper_rl/unified_execution/README.md).
For a new HP revision, update the wheel, manifest, `UPSTREAM.json`, `.gitignore`, `requirements.txt`, `pyproject.toml` and `uv.lock` together.

## Ascend 950 wheels

The pinned 950 base supplies Torch, torch-npu, CANN and both vLLM packages. Prepare the [patched HMC wheel](../hyper_rl/unified_execution/models/deepseek_v41/README.md#950-megagate) from revision `716051ac` separately.
The version string `0.1.0.dev0` alone cannot identify a patched build. Record the digest of the verified wheel.
On an ARM64 Python 3.12 build host, stage the additional public packages with the following command.
The base already supplies the other transitive dependencies.

```bash
python -m pip download --only-binary :all: --no-deps -d .artifacts/runtime \
  peft==0.21.2 accelerate==1.12.0 torchdata==0.11.0 datasets==5.2.0 \
  pyarrow==24.0.0 multiprocess==0.70.19 xxhash==4.1.0 expecttest==0.3.0 \
  fastapi==0.136.0 starlette==1.10.0 opencv-python-headless==4.11.0.86 \
  plotly==6.3.0 matplotlib==3.10.6 colorlog==6.9.0 msguard==0.0.8 \
  contourpy==1.3.3 cycler==0.12.1 fonttools==4.60.0 kiwisolver==1.4.9 \
  pyparsing==3.2.5 narwhals==2.5.0
```

The A5 base declares incompatible FastAPI requirements across vLLM and vLLM-Ascend. Its vLLM metadata also requests OpenCV 4.13 or newer, whose NumPy requirement conflicts with this environment.
The [repository overrides](../pyproject.toml) pin FastAPI 0.136.0 and OpenCV 4.11.0.86. On A5 the installer reports these two exact `pip check` conflicts and fails on any additional conflict. A2 requires a clean check.
