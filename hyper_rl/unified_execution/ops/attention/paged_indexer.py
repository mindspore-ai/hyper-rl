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
"""BF16 CANN Lightning Indexer on the original vLLM Index K pages."""

import torch

from hyper_parallel.components.ops.impl.dsa._lightning_indexer import (
    _load_indexer_metadata_op,
    _load_indexer_op,
    lightning_indexer,
    sort_key_indices,
)
from hyper_rl.unified_execution.ops.attention.paged_sparse_mla import KVPages


# Four unused BF16 scale entries keep shared C1 pages aligned for PA writes.
INDEX_SCALE_DIM = 4


class PagedIndexer:
    """Keep one ratio's TND boundaries for a scheduler step, including shared-key reindex layers."""

    def __init__(self, offsets: torch.Tensor, lengths: torch.Tensor, ratio: int, maximum: int) -> None:
        if (ratio not in (1, 2) or not lengths.numel() or offsets.numel() != lengths.numel() + 1
                or offsets.dtype != torch.int32 or lengths.dtype != torch.int32):
            raise ValueError("Invalid paged indexer geometry")
        self._metadata: dict[tuple[int, int], torch.Tensor] = {}
        self.offsets = offsets
        self.ratio = ratio
        self.maximum = maximum // ratio
        self.used = lengths if ratio == 1 else lengths // 2
        self.residual = lengths % 2 if ratio == 2 else None

    @torch.no_grad()
    def select(self, query: torch.Tensor, weights: torch.Tensor, bank: KVPages, topk: int) -> torch.Tensor:
        """Score scheduled queries directly against strided PA_BBND keys and return logical IDs."""
        if (query.ndim != 4 or query.size(0) != 1 or weights.shape != query.shape[:3] or topk != 512
                or query.size(2) not in (8, 32) or query.size(3) != 128
                or query.dtype != torch.bfloat16 or bank.data.dtype != query.dtype
                or bank.data.shape[1:] != (128 // self.ratio, 1, 128)
                or bank.table.ndim != 2 or bank.table.size(0) != self.used.numel()
                or bank.table.dtype != torch.int32 or bank.table.size(1) * bank.data.size(1) < self.maximum):
            raise ValueError("Expected BF16 Index K pages and one block table row per request")
        op = _load_indexer_op()
        options = dict(cu_seqlens_q=self.offsets, seqused_k=self.used, cmp_residual_k=self.residual,
                       layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=self.ratio)
        shape = (query.size(1), query.size(2))
        if shape not in self._metadata:
            self._metadata[shape] = _load_indexer_metadata_op()(
                query.size(2), 1, 128, topk, max_seqlen_q=query.size(1), max_seqlen_k=self.maximum,
                batch_size=self.used.numel(), **options,
            )
        options["metadata"] = self._metadata[shape]
        with torch.autocast(device_type=query.device.type, enabled=False):
            indices, _ = op(
                query[0].contiguous(), bank.data, weights[0].float().contiguous(), topk,
                block_table=bank.table, **options,
            )
        # Match HP's contiguous Lightning Indexer, including right padding before SparseFlashMLA.
        ids = indices[:, 0]
        ordered = sort_key_indices(ids.masked_fill(ids < 0, self.maximum), self.maximum)
        return ordered.masked_fill(ordered == self.maximum, -1).int().unsqueeze(0)


@torch.no_grad()
def verify_indexer_order(device: torch.device, heads: int) -> None:
    """Check page addressing, head accumulation and tied TopK selection before graph capture."""
    keys, topk = 642, 512
    expected = torch.arange(topk, device="cpu", dtype=torch.int32)
    # At key 512, ordered FP32 accumulation gives (1 + 2^-24) - 1 = 0. Separate even/odd
    # sums leave 2^-24 and displace key 511. All other keys score zero in both cases.
    dense_key = torch.zeros(1, keys, 128, dtype=torch.bfloat16, device=device)
    dense_key[0, topk, 0] = 1
    for ratio in (1, 2):
        page = 128 // ratio
        count = (keys + page - 1) // page
        # Match vLLM's long KV offset and C1 scale plane or C2 SWA padding. A compact
        # read through any gap scores higher than the zero keys and changes the winners.
        pitch = 512 + 128 + INDEX_SCALE_DIM if ratio == 1 else 1024
        storage = torch.ones(count, page * pitch, device=device, dtype=torch.bfloat16)
        data = storage[:, page * 512:page * 640].view(count, page, 1, 128)
        data.zero_()
        table = torch.arange(count, dtype=torch.int32, device=device).flip(0)[None]
        data[count - 1 - topk // page, topk % page, 0, 0] = 1
        length = keys * ratio
        for size in (1, 17):
            query = torch.ones(1, size, heads, 128, dtype=torch.bfloat16, device=device)
            query[:, :, 3:, 0] = 0
            weights = query.new_ones(1, size, heads)
            weights[..., 1] = 2 ** -24
            weights[..., 2] = -1
            offsets = torch.tensor([0, size], dtype=torch.int32, device=device)
            plan = PagedIndexer(offsets, offsets.new_full((1,), length), ratio, length)
            paged = plan.select(query, weights, KVPages(data, table), topk)
            dense = lightning_indexer(query, dense_key, weights, ratio, topk,
                                      ((0, size, 0, keys, 0),))
            for layout, ids in (("continuous", dense), ("paged", paged)):
                if not torch.equal(ids[0].cpu(), expected.expand(size, topk)):
                    raise RuntimeError(
                        f"Lightning Indexer C{ratio} {layout} Q={size} failed page, head reduction or tie check. "
                        "Expected ordered sums and smaller IDs. Verify the indexer-950 build and ASCEND_OPP_PATH."
                    )
