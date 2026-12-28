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
"""Training failure propagation."""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hyper_rl.trainer.sync import SyncTrainer
from hyper_rl.trainer.lifecycle import RunLifecycle
from hyper_rl.utils.failure_reporting import report_failure


class TestFailureReporting(unittest.TestCase):
    """Exercise failure reporting."""

    def test_original_failure_is_published_before_cleanup(self) -> None:
        """Cleanup errors must neither overwrite rank evidence nor replace the original exception."""
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"HYPER_RL_FAILURE_DIR": directory, "RANK": "3"},
        ):
            target = Path(directory) / "failure-rank-3.json"
            trainer = object.__new__(SyncTrainer)
            trainer.reward_scorer = None
            trainer.residency = SimpleNamespace(move=lambda **kw: None, release=lambda: None, offload_manager=None, metrics={})
            trainer.state = SimpleNamespace(global_step=0)
            original = RuntimeError("actor OOM")
            trainer._train_and_checkpoint = Mock(side_effect=original)

            def cleanup() -> None:
                """Check publication ordering and inject a secondary failure."""
                self.assertTrue(target.exists())
                report_failure(ValueError("cleanup failed"), stage="cleanup")
                raise ValueError("cleanup failed")

            trainer.lifecycle = RunLifecycle(state=trainer.state)
            trainer.lifecycle.close = cleanup
            with patch("hyper_rl.trainer.sync.dist.barrier") as barrier, self.assertRaises(RuntimeError) as caught:
                trainer.train()
            self.assertIs(caught.exception, original)
            barrier.assert_not_called()
            record = json.loads(target.read_text())
            self.assertEqual((record["stage"], record["step"]), ("training", 0))
            self.assertIn("actor OOM", record["traceback"])
            self.assertNotIn("cleanup failed", record["traceback"])
