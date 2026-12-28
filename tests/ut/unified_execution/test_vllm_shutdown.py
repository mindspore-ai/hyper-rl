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
"""Exercise the packaged vLLM shutdown patch without importing an accelerator runtime."""

import asyncio
from pathlib import Path
import runpy
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call

from hyper_rl.unified_execution.patches import SERIES


# Keep the upstream hunk context so this test executes the shipped patch, not a second implementation.
_UPSTREAM = """
class AsyncLLM:
    def shutdown(self, timeout=None):
        if renderer := getattr(self, "renderer", None):
            renderer.shutdown()

        if engine_core := getattr(self, "engine_core", None):
            engine_core.shutdown(timeout=timeout)

        handler = getattr(self, "output_handler", None)
        if handler is not None:
            cancel_task_threadsafe(handler)

    def get_num_unfinished_requests(self) -> int:
        return self.pending
"""

_LAUNCHER = """
def on_signal(shutdown_event, engine_client, watchdog_task, server_task, server, logger):
    ssl_cert_refresher = None

    async def handle_shutdown() -> None:
        await shutdown_event.wait()

        if engine_client is not None:
            timeout = engine_client.vllm_config.shutdown_timeout
            mode = "abort" if timeout == 0 else "drain"
            engine_client.shutdown(timeout=timeout)

        server.should_exit = True
        logger.info_once("[shutdown] API server: signalling HTTP server shutdown")
        server_task.cancel()
        if watchdog_task is not None:
            watchdog_task.cancel()
        if ssl_cert_refresher:
            ssl_cert_refresher.stop()

    return handle_shutdown()
"""


class TestVllmShutdown(unittest.TestCase):
    """Idle consumers must stop first for both single and multiple API servers."""

    @classmethod
    def setUpClass(cls) -> None:
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "vllm/v1/engine/async_llm.py"
            source.parent.mkdir(parents=True)
            source.write_text(_UPSTREAM, encoding="utf-8")
            launcher = Path(folder) / "vllm/entrypoints/launchers/launcher.py"
            launcher.parent.mkdir(parents=True)
            launcher.write_text(_LAUNCHER, encoding="utf-8")
            subprocess.run(["git", "apply", *SERIES["vllm-shutdown"].paths()], cwd=folder, check=True)
            helpers = {"cancel_task_threadsafe": lambda task: task.cancel()}
            cls.async_llm = runpy.run_path(str(source), init_globals=helpers)["AsyncLLM"]
            cls.on_signal = staticmethod(runpy.run_path(str(launcher))["on_signal"])

    def setUp(self) -> None:
        self.events = Mock()
        self.api = self.async_llm()
        self.api.output_handler = self.events.handler
        self.api.pending = 0
        self.api.engine_core = SimpleNamespace(
            resources=SimpleNamespace(engine_manager=object(), engine_dead=False),
            shutdown=self.events.shutdown,
        )

    def test_idle_owner_and_child_cancel_before_closing_queue(self) -> None:
        for manager in (object(), None):
            with self.subTest(manager=manager):
                self.events.reset_mock()
                self.api.engine_core.resources.engine_manager = manager
                self.api.shutdown(timeout=7)
                self.assertEqual(self.events.mock_calls, [call.handler.cancel(), call.shutdown(timeout=7)])

    def test_drain_and_failure_keep_original_order(self) -> None:
        for pending, dead in ((1, False), (0, True)):
            with self.subTest(pending=pending, dead=dead):
                self.events.reset_mock()
                self.api.pending = pending
                self.api.engine_core.resources.engine_dead = dead
                self.api.shutdown(timeout=9)
                self.assertEqual(self.events.mock_calls, [call.shutdown(timeout=9), call.handler.cancel()])

    def test_engine_failure_propagates(self) -> None:
        self.events.shutdown.side_effect = RuntimeError("engine teardown failed")
        with self.assertRaisesRegex(RuntimeError, "engine teardown failed"):
            self.api.shutdown()

    def test_watchdog_stays_active_until_shutdown_requested(self) -> None:
        """An idle consumer stopping must not make the watchdog close HTTP ahead of the engine."""
        self.api.vllm_config = SimpleNamespace(shutdown_timeout=7)
        server = SimpleNamespace(should_exit=False)

        async def run() -> None:
            signal = asyncio.Event()
            task = asyncio.create_task(self.on_signal(
                signal, self.api, self.events.watchdog, self.events.http, server, Mock(),
            ))
            await asyncio.sleep(0)
            self.assertEqual(self.events.mock_calls, [])
            self.assertFalse(server.should_exit)
            signal.set()
            await task

        asyncio.run(run())
        self.assertTrue(server.should_exit)
        self.assertEqual(self.events.mock_calls, [
            call.watchdog.cancel(), call.handler.cancel(), call.shutdown(timeout=7), call.http.cancel(),
        ])

    def test_partial_initialization(self) -> None:
        self.api.output_handler = None
        self.api.shutdown()
        self.assertEqual(self.events.mock_calls, [call.shutdown(timeout=None)])
