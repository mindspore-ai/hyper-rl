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
"""HCCL routes from Trainer producers to rollout workers."""

__all__ = ["HCCLWeightTransport", "close_weight_group"]


import logging
import socket
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Mapping, Optional

import torch
import torch.distributed as dist

from hyper_rl.weight_sync.packed_weight import PackedWeightAck
from hyper_rl.weight_sync.sync import coordinator_call, synchronize_error, synchronized_call
from hyper_rl.weight_sync.vllm_client import VLLMWeightSyncClientMixin, shared_endpoint

logger = logging.getLogger(__name__)


def _open_port() -> int:
    """Return an unused loopback port for one stateless HCCL group."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def _rpc_with_collective(
    client: VLLMWeightSyncClientMixin, endpoint: str, method: str,
    kwargs: Mapping[str, Any], local_action: Callable[[], Any], *, timeout: int,
) -> tuple[Any, Any]:
    """Run worker RPC concurrently with Trainer collectives, then synchronize errors."""
    rank = dist.get_rank()
    executor = None
    request = None
    results = None
    local_result = None
    error = None
    try:
        if rank == 0:
            executor = ThreadPoolExecutor(max_workers=1)
            request = executor.submit(client.collective_rpc, method, kwargs, endpoint, timeout=timeout)
        local_result = local_action()
        if request is not None:
            results = request.result(timeout=timeout)
    # Every local failure must be exchanged before peers enter the next collective.
    except Exception as caught:  # pylint: disable=broad-exception-caught
        error = caught
    finally:
        if executor is not None:
            # A failed collective must not wait indefinitely for its peer RPC.
            executor.shutdown(wait=False)
    synchronize_error(error, f"{method} group={kwargs['group_id']}")
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, results if rank == 0 else None)
    return local_result, gathered[0]


def close_weight_group(group: Any) -> None:
    """Use PyHCCL's synchronized native destroy while the device is still live."""
    group.close()
    if group.available:
        raise RuntimeError("Packed HCCL communicator is still available after close")


class HCCLWeightTransport:
    """Own the stateless producer and receiver group for full-gather publication."""
    name = "hccl"

    def __init__(
        self,
        *,
        data_parallel_size: int = 1,
        tensor_parallel_size: int = 1,
    ) -> None:
        """Defer stateless route creation until both layouts are available."""
        if data_parallel_size <= 0:
            raise ValueError("HCCL data_parallel_size must be positive")
        if tensor_parallel_size <= 0:
            raise ValueError("HCCL tensor_parallel_size must be positive")
        self._data_parallel_size = int(data_parallel_size)
        self._tensor_parallel_size = int(tensor_parallel_size)
        self._packed_group: Optional[Any] = None
        self._packed_group_id: Optional[str] = None
        self._ready = False
        self._endpoint: Optional[str] = None
        self._failed_buffers: list[Any] = []

    @staticmethod
    def _trainer_init(init_info: Mapping[str, Any]) -> Any:
        """Create rank 0 of one stateless weight-transfer group."""
        from vllm_ascend.distributed.weight_transfer.hccl_engine import (  # pylint: disable=C0415
            HCCLWeightTransferEngine,
        )

        device = int(torch.get_device_module().current_device())
        return HCCLWeightTransferEngine._stateless_init_process_group(  # pylint: disable=W0212
            init_info["master_address"],
            int(init_info["master_port"]),
            0,
            int(init_info["world_size"]),
            device=device,
        )

    def _resolve_endpoint(self, client: VLLMWeightSyncClientMixin) -> str:
        """Bind the publication group to one immutable shared endpoint."""
        endpoint = shared_endpoint(client)
        if self._endpoint is not None and endpoint != self._endpoint:
            raise RuntimeError(f"Weight-sync rollout endpoint changed: {self._endpoint} -> {endpoint}")
        self._endpoint = endpoint
        return endpoint

    def prepare_packed(self, client: VLLMWeightSyncClientMixin) -> str:
        """Create one rank-zero producer group containing every rollout worker."""
        endpoint = self._resolve_endpoint(client)
        if self._packed_group_id is not None:
            if not self._ready:
                raise RuntimeError("Packed HCCL initialization did not complete")
            return endpoint
        rank = dist.get_rank()
        master_port = coordinator_call("HCCL rendezvous port", _open_port)
        group_id = f"hyper-packed-d{self._data_parallel_size}-t{self._tensor_parallel_size}-p{master_port}"
        init_info = {
            "master_address": "127.0.0.1",
            "master_port": master_port,
            "world_size": 1 + self._data_parallel_size * self._tensor_parallel_size,
        }

        def join() -> None:
            """Only Trainer rank zero joins the full-gather producer group."""
            if rank == 0:
                self._packed_group = self._trainer_init(init_info)

        # Retain ownership even if a worker joins but its reply is lost.
        self._packed_group_id = group_id
        _, worker_results = _rpc_with_collective(
            client, endpoint, "init_packed_weight_group",
            {"group_id": group_id, **init_info,
             "expected_data_parallel_size": self._data_parallel_size,
             "expected_tensor_parallel_size": self._tensor_parallel_size},
            join, timeout=180,
        )
        if not isinstance(worker_results, list) or len(worker_results) != init_info["world_size"] - 1:
            raise RuntimeError(
                f"Packed full-gather returned invalid workers: {worker_results}"
            )
        coordinates = set()
        for result in worker_results:
            if not isinstance(result, Mapping) or result.get("joined") is not True:
                raise RuntimeError(
                    f"Packed full-gather returned an invalid group ACK: {result}"
                )
            coordinate = (int(result["dp_rank"]), int(result["tp_rank"]))
            expected_rank = 1 + coordinate[0] * self._tensor_parallel_size + coordinate[1]
            valid_coordinate = (
                0 <= coordinate[0] < self._data_parallel_size
                and 0 <= coordinate[1] < self._tensor_parallel_size
            )
            if coordinate in coordinates or not valid_coordinate or int(result["group_rank"]) != expected_rank:
                raise RuntimeError(
                    f"Packed full-gather returned an invalid worker rank: {result}"
                )
            coordinates.add(coordinate)
        self._ready = True
        return endpoint

    def send_packed_bucket(
        self,
        client: VLLMWeightSyncClientMixin,
        context: str,
        bucket_index: int,
        metadata: list[Mapping[str, Any]],
        total_bytes: int,
        packed: Optional[Any],
        policy_version: int,
    ) -> PackedWeightAck:
        """Broadcast one complete-parameter bucket to every rollout worker."""
        if context != self._endpoint or not self._ready or self._packed_group_id is None:
            raise RuntimeError("Packed full-gather HCCL group is not initialized")
        rank = dist.get_rank()

        def validate_buffer() -> None:
            """Reject invalid local buffers before starting a worker receive RPC."""
            nonlocal packed
            if rank != 0:
                if packed is not None:
                    raise ValueError("Only Trainer rank 0 may own a packed HCCL buffer")
                return
            if packed is None or int(packed.numel()) != total_bytes:
                raise ValueError("Packed HCCL producer buffer differs from its metadata")
            if self._packed_group is None:
                raise RuntimeError("Packed HCCL producer group is missing")
            # CPU-offloaded weights must be staged before peers enter HCCL.
            packed = packed.to(self._packed_group.device)

        def broadcast() -> None:
            """Only rank zero broadcasts the complete-parameter buffer."""
            if rank != 0:
                return
            torch.get_device_module().current_stream().synchronize()
            self._packed_group.broadcast(packed, src=0)
            torch.get_device_module().current_stream().synchronize()

        try:
            synchronized_call("Packed HCCL buffer validation", validate_buffer)
            _, results = _rpc_with_collective(
                client, context, "receive_packed_weights",
                {"group_id": self._packed_group_id, "metadata": list(metadata),
                 "total_bytes": int(total_bytes), "policy_version": int(policy_version)},
                broadcast, timeout=600,
            )
            self._validate_bucket_replies(results, total_bytes)
        except Exception:
            if rank == 0 and packed is not None:
                self._failed_buffers.append(packed)
            raise
        return PackedWeightAck(bucket_index, total_bytes, len(results))

    def _validate_bucket_replies(self, results: Any, total_bytes: int) -> None:
        """Require a distinct receipt for every worker before releasing the buffer."""
        if not isinstance(results, list) or len(results) != self._data_parallel_size * self._tensor_parallel_size:
            raise RuntimeError(f"Packed HCCL returned invalid ACKs: {results}")
        coordinates = set()
        for result in results:
            if (
                not isinstance(result, Mapping)
                or result.get("received") is not True
                or int(result.get("bytes", -1)) != total_bytes
            ):
                raise RuntimeError(f"Packed HCCL returned an invalid ACK: {result}")
            coordinate = (int(result["dp_rank"]), int(result["tp_rank"]))
            if (
                coordinate in coordinates
                or not 0 <= coordinate[0] < self._data_parallel_size
                or not 0 <= coordinate[1] < self._tensor_parallel_size
            ):
                raise RuntimeError(
                    f"Packed HCCL returned an invalid worker coordinate: {result}"
                )
            coordinates.add(coordinate)

    def release_before_server_stop(self, client: VLLMWeightSyncClientMixin) -> None:
        """Close the sender and all receivers concurrently while worker RPC is available."""
        group_id = self._packed_group_id
        if group_id is None:
            return
        endpoint = self._resolve_endpoint(client)
        # A timed-out RPC can already have destroyed the native handle. Never reuse it.
        self._packed_group_id = None
        self._ready = False

        def release_sender() -> None:
            if dist.get_rank() == 0:
                if self._packed_group is None:
                    raise RuntimeError("Packed HCCL producer did not join the group")
                close_weight_group(self._packed_group)

        _, replies = _rpc_with_collective(
            client, endpoint, "close_packed_weight_group", {"group_id": group_id}, release_sender, timeout=90,
        )
        workers = self._data_parallel_size * self._tensor_parallel_size
        missing = set(range(1, workers + 1))
        if not isinstance(replies, list):
            raise RuntimeError(f"Invalid HCCL close replies for {group_id}: {replies}")
        for reply in replies:
            if (not isinstance(reply, Mapping) or reply.get("group_id") != group_id
                    or reply.get("closed") is not True or type(reply.get("group_rank")) is not int
                    or reply["group_rank"] not in missing):
                raise RuntimeError(f"Invalid HCCL close acknowledgement for {group_id}: {reply}")
            missing.remove(reply["group_rank"])
        if missing:
            raise RuntimeError(f"Missing HCCL close acknowledgements for {group_id} from ranks {sorted(missing)}")
        if dist.get_rank() == 0:
            logger.info("Closed packed HCCL group %s: producer=0 receivers=%d", group_id, workers)

    def close(self) -> None:
        """Drop references and failed buffers only after worker shutdown."""
        self._failed_buffers.clear()
        self._ready = False
        self._packed_group = None
        self._packed_group_id = None
        self._endpoint = None
