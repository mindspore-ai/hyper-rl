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
"""Prepare an isolated metadata directory for a local model and dataset."""
import json
import pathlib
import shutil
import struct
import sys
import tempfile


def main():
    """Copy small inputs and collect tensor offsets without reading model payloads."""
    if len(sys.argv) != 4:
        raise SystemExit("Usage: ds41_metadata.py MODEL DATA ENGRAM_ASSET")
    model, data, asset = map(pathlib.Path, sys.argv[1:])
    index = json.loads((model / "model.safetensors.index.json").read_bytes())["weight_map"]
    headers = {}
    for name in sorted(set(index.values())):
        with (model / name).open("rb") as stream:
            size, = struct.unpack("<Q", stream.read(8))
            if not 0 < size <= 100_000_000:
                raise ValueError(name)
            header = json.loads(stream.read(size))
        headers.update({k: v for k, v in header.items() if index.get(k) == name})
    if headers.keys() != index.keys():
        raise ValueError("Index and shard headers disagree")
    pathlib.Path("results").mkdir(exist_ok=True)
    out = pathlib.Path(tempfile.mkdtemp(prefix="metadata-", dir="results"))
    for file in ("config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(model / file, out / file)
    shutil.copyfile(data / "train.parquet", out / "train.parquet")
    shutil.copyfile(asset, out / "engram_released.json")
    (out / "headers.json").write_text(json.dumps(headers))
    print(out)


if __name__ == "__main__":
    main()
