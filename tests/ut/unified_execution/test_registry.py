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
"""Discovery, runtime isolation and compatibility for the shared model registry."""

from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import hyper_rl
from hyper_rl.unified_execution import patches
from hyper_rl.unified_execution.models import get_model_family, model_families
from hyper_rl.unified_execution.models.registry import _index
from hyper_rl.unified_execution.patches import SERIES, build_indexer_950
from hyper_rl.unified_execution.vllm import entrypoints


class TestRegistry(unittest.TestCase):
    """The model catalog may be read before Torch, HP or vLLM is installed."""

    def test_only_registration_modules(self) -> None:
        """A clean interpreter with no site packages can discover all built-in families."""
        program = """
import sys
from hyper_rl.unified_execution.models import model_families
names = {x.model_type for x in model_families()}
assert {"qwen3", "qwen3_moe", "deepseek_v41"} <= names
assert not {"torch", "hyper_parallel", "vllm", "torch_npu"}.intersection(sys.modules)
assert "hyper_rl.unified_execution.models.qwen3.moe" not in sys.modules
assert "hyper_rl.unified_execution.models.deepseek_v41.schedule" not in sys.modules
"""
        # Expose only the active package, even when CI installs the wheel apart from the tests.
        with tempfile.TemporaryDirectory() as root:
            Path(root, "hyper_rl").symlink_to(Path(hyper_rl.__file__).resolve().parent, target_is_directory=True)
            subprocess.run([sys.executable, "-E", "-S", "-c", program], cwd=root, check=True)

    def test_collisions(self) -> None:
        """Registration order cannot choose between duplicate model types or worker names."""
        family = get_model_family("qwen3")
        with self.assertRaisesRegex(ValueError, "model type"):
            _index((family, replace(family, vllm_architecture="Other")))
        with self.assertRaisesRegex(ValueError, "architecture"):
            _index((family, replace(family, model_type="other")))

    def test_distributed_entrypoints(self) -> None:
        """The plugin resolves only the requested distributed worker."""
        with patch.object(entrypoints, "resolve_runtime_symbol") as resolve:
            with self.assertRaises(AttributeError):
                getattr(entrypoints, "UnknownArchitecture")
            resolve.assert_not_called()
            for family in model_families():
                self.assertIs(getattr(entrypoints, family.vllm_architecture), resolve.return_value)
                resolve.assert_called_once_with(family.rollout_target)
                resolve.reset_mock()

    def test_patch_series(self) -> None:
        """All packaged patches must have a declared upstream and a build target."""
        folder = Path(patches.__file__).resolve().parent
        indexed = {p.resolve() for series in SERIES.values() for p in series.paths()}
        self.assertEqual(indexed, {p.resolve() for p in folder.rglob("*.patch")})
        self.assertEqual(set(SERIES), {"indexer-950", "mega-gate-950", "vllm-shutdown"})

    def test_private_indexer_build(self) -> None:
        """Publishing the compiled BF16 pair must preserve sibling kernels and the entire original OPP."""
        name = "LightningIndexerV2_bf16"

        def compile_pair(_, work):
            (work / "bin").mkdir()
            for suffix in (".o", ".json"):
                (work / "bin" / (name + suffix)).write_bytes(b"ordered")
            return name

        with tempfile.TemporaryDirectory() as directory:
            toolkit = Path(directory) / "cann"
            output = Path(directory) / "private"
            kernel = Path("built-in/op_impl/ai_core/tbe/kernel/ascend950/ops_transformer/lightning_indexer_v2")
            original = toolkit / "opp" / kernel
            original.mkdir(parents=True)
            for filename in (name + ".o", name + ".json", "LightningIndexerV2_fp16.o"):
                (original / filename).write_bytes(b"original")
            (toolkit / "opp/vendors").mkdir()
            with patch.dict(os.environ, ASCEND_HOME_PATH=str(toolkit)), \
                    patch.object(sys, "argv", ["build_indexer_950", str(output)]), \
                    patch.object(build_indexer_950, "_compile", side_effect=compile_pair):
                build_indexer_950.main()
                with self.assertRaises(SystemExit):
                    build_indexer_950.main()
            for suffix in (".o", ".json"):
                self.assertEqual((original / (name + suffix)).read_bytes(), b"original")
                self.assertEqual((output / kernel / (name + suffix)).read_bytes(), b"ordered")
            for relative in (Path("vendors"), kernel / "LightningIndexerV2_fp16.o"):
                self.assertTrue((output / relative).samefile(toolkit / "opp" / relative))

    def test_direct_target(self) -> None:
        """The direct-engine class can be resolved separately from the vLLM plugin."""
        from hyper_rl.unified_execution.models import resolve_runtime_symbol
        from hyper_rl.unified_execution.models.deepseek_v41.rollout import HyperParallelDeepseekV41ForCausalLM

        family = get_model_family("deepseek_v41")
        self.assertIs(resolve_runtime_symbol(family.rollout_target), HyperParallelDeepseekV41ForCausalLM)
