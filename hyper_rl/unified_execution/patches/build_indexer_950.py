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
"""Build a private CANN 9.2.1 OPP tree with the Ascend 950 BF16 Lightning Indexer V2 patch."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from . import SERIES


_TBE = Path("built-in/op_impl/ai_core/tbe")
_KERNEL = _TBE / "kernel/ascend950/ops_transformer/lightning_indexer_v2"
_OP = "lightning_indexer_v2"


def _compile(toolkit: Path, work: Path) -> str:
    """Use the installed operator signature and keep all compiler writes outside CANN."""
    opp = toolkit / "opp"
    impl = opp / _TBE / "impl/ops_transformer"
    source = work / "attention" / _OP
    shutil.copytree(impl / "ascendc" / _OP, source)
    (work / "ascendc").symlink_to("attention")
    (work / "attention/common").symlink_to(impl / "ascendc/common")
    (work / "dynamic").mkdir()
    wrapper = shutil.copy(impl / f"dynamic/{_OP}.py", work / "dynamic")
    # Avoid git silently skipping paths if the output is inside a checkout.
    env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(work.parent), ASCEND_CACHE_MODE="disable",
               TILINGKEY_PAR_COMPILE="0", BIN_FILENAME_HASHED="1", TORCH_DEVICE_BACKEND_AUTOLOAD="0",
               BISHENG_REAL_PATH=str(toolkit / "tools/bisheng_compiler/bin/bisheng"))
    env["PATH"] = f"{toolkit}/tools/bisheng_compiler/bin:{env['PATH']}"
    subprocess.run(["git", "-c", "core.whitespace=cr-at-eol", "apply", *SERIES["indexer-950"].paths()],
                   cwd=work, env=env, check=True)
    definitions = (json.loads(path.read_text()) for path in (opp / _KERNEL).glob("LightningIndexerV2_*.json"))
    matches = [item for item in definitions if item["supportInfo"]["inputs"][0]["dtype"] == "bfloat16"]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one BF16 Lightning Indexer definition under {opp / _KERNEL}, got {len(matches)}")
    definition = matches[0]
    name = definition["binFileName"]
    if Path(name).name != name or not name.startswith("LightningIndexerV2_"):
        raise ValueError(f"Invalid Lightning Indexer binary name {name!r}")
    params = {key: definition["supportInfo"][key] for key in ("inputs", "outputs", "attrs")}
    params["bin_filename"] = name
    signature = work / "params.json"
    signature.write_text(json.dumps({"op_type": "LightningIndexerV2", "op_list": [params]}))
    (work / "bin").mkdir()
    subprocess.run([
        toolkit / "bin/asc_opc", wrapper, f"--main_func={_OP}", f"--input_param={signature}",
        "--soc_version=Ascend950DT_9582", f"--output={work / 'bin'}", "--impl_mode=high_performance,optional",
        "--simplified_key_mode=0", "--op_mode=dynamic",
    ], cwd=work, env=env, check=True)
    return name


def _link_opp(opp: Path, target: Path, binaries: Path, name: str) -> None:
    """Copy only the new BF16 object and its metadata. Link siblings to the original installation."""
    target.mkdir()
    for part in _KERNEL.parts:
        for entry in opp.iterdir():
            if entry.name != part:
                (target / entry.name).symlink_to(entry)
        opp, target = opp / part, target / part
        target.mkdir()
    for suffix in (".json", ".o"):
        shutil.copyfile(binaries / (name + suffix), target / (name + suffix))
    for entry in opp.iterdir():
        if not (target / entry.name).exists():
            (target / entry.name).symlink_to(entry)


def main() -> None:
    """Create a new ASCEND_OPP_PATH without modifying the toolkit or selecting an NPU."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New OPP directory outside the CANN installation")
    args = parser.parse_args()
    if not os.environ.get("ASCEND_HOME_PATH"):
        parser.error("Load the CANN environment to set ASCEND_HOME_PATH before building")
    toolkit = Path(os.environ["ASCEND_HOME_PATH"]).resolve()
    output = args.output.resolve()
    if output.exists() or output.is_relative_to(toolkit):
        parser.error("Choose a new OPP directory outside the CANN installation")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        work = Path(directory)
        name = _compile(toolkit, work)
        _link_opp(toolkit / "opp", work / "opp", work / "bin", name)
        (work / "opp").rename(output)
    print(f"Built {name} under {output}")


if __name__ == "__main__":
    main()
