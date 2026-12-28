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
"""Single-document DS4.1 page layout and causal position tests without Ascend dependencies."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hyper_rl.unified_execution.ops.attention.paged_sparse_mla import KVPages, PagedSparseMLA


class TestKVPages(unittest.TestCase):
    """Keep training bank data and logical positions distinct from physical padding."""

    def test_aligned_bank_shares_storage(self):
        """Full original and compressed pages require no scatter or copy."""
        for block in (64, 128):
            with self.subTest(block=block):
                bank = torch.randn(256, 512, dtype=torch.bfloat16)
                pages = KVPages.from_bank(bank, block)
                pages.validate(256, block, bank.device)
                self.assertEqual(pages.data.data_ptr(), bank.data_ptr())
                self.assertEqual(pages.data.shape, (256 // block, block, 1, 512))
                self.assertEqual(pages.table.tolist(), [list(range(256 // block))])

    def test_tail_padding(self):
        """Unaligned noncontiguous banks preserve all real positions and zero the unused suffix."""
        bank = torch.randn(258, 512, dtype=torch.bfloat16)[::2]
        pages = KVPages.from_bank(bank, 128)
        flattened = pages.data.view(-1, 512)
        self.assertTrue(torch.equal(flattened[:129], bank))
        self.assertEqual(flattened[129:].count_nonzero().item(), 0)
        self.assertEqual(pages.table.tolist(), [[0, 1]])
        with self.assertRaisesRegex(ValueError, "block table"):
            pages.validate(257, 128, bank.device)

    def test_invalid_banks(self):
        """Do not pass unsupported page geometry or dtypes to the device kernel."""
        for shape in ((0, 512), (128, 64), (1, 128, 512)):
            with self.assertRaisesRegex(ValueError, "bank"):
                KVPages.from_bank(torch.empty(shape), 128)
        pages = KVPages.from_bank(torch.zeros(8, 512), 64)
        with self.assertRaisesRegex(ValueError, "BF16"):
            pages.validate(8, 64, torch.device("cpu"))


class TestSparseWindow(unittest.TestCase):
    """The same token must select the same ordered KV positions in every scheduled suffix."""

    def test_alignment_guard(self):
        """Both decode and a multi-tile suffix must match the complete result without consuming policy RNG."""
        core = Mock(spec=PagedSparseMLA)
        core._heads = 16
        state = torch.get_rng_state()
        core.forward.side_effect = lambda q, *args, **kwargs: q
        PagedSparseMLA._check_alignment(core, torch.device("cpu"))
        self.assertEqual([c.args[0].shape[0] for c in core.forward.call_args_list], [266, 1, 17])
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for size in (1, 17):
            with self.subTest(size=size):
                core.forward.side_effect = lambda q, *args, **kwargs: -q if len(q) == size else q
                with self.assertRaisesRegex(RuntimeError, "SWA suffix differs"):
                    PagedSparseMLA._check_alignment(core, torch.device("cpu"))

    def test_950_implicit_windows(self):
        """SWA uses the implicit window and a positive CANN ratio even without compressed KV."""
        core = Mock(spec=PagedSparseMLA)
        core._heads = 16
        core._metadata = Mock()
        offsets = torch.tensor([0, 1, 4], dtype=torch.int32)
        lengths = torch.tensor([132, 255], dtype=torch.int32)
        for ratio in (0, 1, 2):
            with self.subTest(ratio=ratio):
                plan = PagedSparseMLA.batch_plan(core, offsets, lengths, ratio, 4, 3, 255)
                metadata = core._metadata.call_args.kwargs
                self.assertEqual(metadata["ori_topk"], 0)
                self.assertEqual(metadata["cmp_topk"], 512 if ratio else 0)
                self.assertEqual(metadata["has_cmp_kv"], bool(ratio))
                self.assertEqual(plan.ratio, ratio)
                for options in (plan.options, metadata):
                    self.assertEqual(options["cmp_ratio"], ratio or 1)
                    self.assertEqual(options["ori_mask_mode"], 4)
                    self.assertEqual((options["ori_win_left"], options["ori_win_right"]), (127, 0))
                    self.assertIsNone(options["ori_topk_length"])
                    self.assertEqual(options["cmp_mask_mode"], 3 if ratio else 0)
                    self.assertIs(options["cu_seqlens_q"], offsets)
                    self.assertIs(options["seqused_ori_kv"], lengths)
                    if ratio == 2:
                        self.assertEqual(options["cmp_residual_kv"].tolist(), [0, 1])
                        self.assertEqual(options["seqused_cmp_kv"].tolist(), [66, 127])

    def test_reversed_page_guard(self):
        """The startup check changes only physical storage and keeps the global RNG intact."""
        core = Mock(spec=PagedSparseMLA)
        core._heads = 2
        output = torch.zeros((1, 2, 512), dtype=torch.bfloat16)
        core.forward.return_value = output
        state = torch.get_rng_state()
        PagedSparseMLA.verify_page_order(core, torch.device("cpu"))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        first, second = core.forward.call_args_list
        self.assertEqual(first.kwargs["length"], 255)
        self.assertEqual(first.kwargs["ratio"], 0)
        self.assertIs(first.args[0], second.args[0])
        bank, reverse = first.args[1], second.args[1]
        self.assertEqual(reverse.table.tolist(), [[1, 0]])
        self.assertTrue(torch.equal(bank.data, reverse.data.index_select(0, reverse.table[0].long())))

        changed = output.clone()
        changed[0, 0, 43] = 1
        core.forward.side_effect = [output, changed]
        with self.assertRaisesRegex(RuntimeError, "reversed pages"):
            PagedSparseMLA.verify_page_order(core, torch.device("cpu"))

    def test_reject_unverified_npu_before_loading_cann(self):
        """Prevent a paged worker from loading an alternative device backend."""
        device = SimpleNamespace(type="npu", index=0)
        with patch.object(torch, "npu", SimpleNamespace(get_device_name=lambda _: "Ascend910B4"), create=True):
            with self.assertRaisesRegex(RuntimeError, "Ascend 950"):
                PagedSparseMLA(device, 16, (0, 1, 2))

    def test_reject_invalid_device(self):
        """Paged execution must require Ascend 950 before loading hardware operators."""
        with self.assertRaisesRegex(RuntimeError, "Ascend 950"):
            PagedSparseMLA(torch.device("cpu"), 16, (0, 1, 2))
