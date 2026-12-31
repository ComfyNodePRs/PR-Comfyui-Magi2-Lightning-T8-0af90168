"""CPU regressions for the optional MAGI-2 sparse block planner."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import t8_sparse_select as selector
from backend.t8_sparse_select import centroids, select_blocks


def inputs(n, hq=6, hk=2, d=7):
    generator = torch.Generator(device="cpu").manual_seed(1234)
    q = torch.randn((n, hq, d), generator=generator)
    k = torch.randn((n, hk, d), generator=generator)
    return q, k


class SparseSelector(unittest.TestCase):
    def check(self, ids, n, heads, candidates, keep):
        blocks = (n + 63) // 64
        self.assertEqual(ids.device.type, "cpu")
        self.assertEqual(ids.dtype, torch.int32)
        self.assertEqual(tuple(ids.shape), (heads, blocks, keep + blocks - candidates))
        self.assertTrue(ids.is_contiguous())
        self.assertTrue(((ids >= 0) & (ids < blocks)).all())
        ordered = ids.sort(dim=-1).values
        self.assertTrue((ordered[..., 1:] > ordered[..., :-1]).all())
        self.assertTrue((ids[..., keep:] == torch.arange(candidates, blocks)).all())
        self.assertTrue((ids == torch.arange(blocks)[None, :, None]).any(-1).all())

    def test_protected_mixed_boundary_and_final_tiles(self):
        # (N, video_tokens, sparsity, eligible, kept)
        for n, v, s, c, keep in (
            (0, 0, 0.8, 0, 0), (1, 1, 0.8, 0, 0),
            (63, 0, 0.8, 0, 0), (64, 64, 1.0, 0, 0), (65, 64, 1.0, 1, 1),
            (512, 512, 0.8, 7, 2), (513, 513, 0.8, 8, 2),
            (513, 320, 0.8, 5, 1), (513, 329, 0.8, 5, 1),
            (514, 319, 0.8, 4, 1), (514, 256, 1.0, 4, 1),
            (514, 0, 1.0, 0, 0), (514, 440, 0.0, 6, 6),
        ):
            with self.subTest(n=n, video=v, sparsity=s):
                q, k = inputs(n)
                selected = select_blocks(q, k, v, s)
                self.check(selected, n, 2, c, keep)
                if keep == c:
                    self.assertTrue((selected == torch.arange((n + 63) // 64)).all())

    def test_chunked_gqa_matches_independent_pooled_ranking(self):
        q, k = inputs(64 * 13 + 3)
        # Non-contiguous slices with distinct head and token strides.
        q = q.transpose(0, 1).contiguous().transpose(0, 1).requires_grad_()
        k = k.transpose(1, 2).contiguous().transpose(1, 2).requires_grad_()
        q0, k0 = q.detach().clone(), k.detach().clone()
        with (patch.object(selector, "_SCORE_ELEMENTS", 2 * 11 * 3),
              patch.object(selector, "_POOL_ELEMENTS", 64 * 6 * 7 * 2)):
            ids = select_blocks(q, k, 64 * 11 + 5, 0.65)
        self.check(ids, len(q), 2, 11, 4)
        self.assertTrue(torch.equal(q, q0) and torch.equal(k, k0))
        for head in range(2):
            keys = torch.stack([part[:, head].double().mean(0) for part in k0[:11 * 64].split(64)])
            for row, part in enumerate(q0.split(64)):
                query = part[:, 3 * head:3 * (head + 1)].double().mean((0, 1))
                scores = keys @ query
                if row < 11:
                    scores[row] = float("inf")
                expected = torch.argsort(scores, descending=True)[:4].sort().values
                self.assertTrue(torch.equal(ids[head, row, :4].sort().values, expected))

    def test_per_head_one_block_and_partial_query(self):
        q = torch.ones((6 * 64 + 1, 4, 1), dtype=torch.bfloat16)
        k = torch.zeros((len(q), 2, 1), dtype=q.dtype)
        k[1 * 64:2 * 64, 0] = 5
        k[2 * 64:3 * 64, 1] = 3
        k[3 * 64:4 * 64, 0] = -4
        k[4 * 64:5 * 64, 1] = -7
        k[5 * 64:] = 100  # The protected suffix never competes with video blocks.
        q[-1] = -1
        ids = select_blocks(q, k, 5 * 64, 1.0)
        self.check(ids, len(q), 2, 5, 1)
        self.assertEqual(ids[:, 5:, 0].tolist(), [[1, 3], [2, 4]])

    def test_equal_scores_and_degenerate_inputs_still_keep_valid_ids(self):
        q = torch.zeros((640, 4, 4), dtype=torch.float16)
        k = torch.ones((640, 1, 4), dtype=q.dtype)
        self.check(select_blocks(q, k, 541, 0.5), len(q), 1, 8, 4)
        q[4] = float("nan")
        self.check(select_blocks(q, k, 541, 0.5), len(q), 1, 8, 4)

    def test_protected_prefix_rounding_budget_and_centroid_mask(self):
        # Actual 640 x 352, 2 s, 12.5 fps latent grid. The first frame
        # touches 14 blocks and the last video block also contains audio.
        first_frame = 40 * 22
        video_tokens = 7 * first_frame
        q, k = inputs(video_tokens + 273, hq=4, hk=2, d=3)
        for tokens, prefix, keep in ((1, 1, 19), (64, 1, 19), (65, 2, 19),
                                     (first_frame, 14, 17), (video_tokens, 96, 0)):
            with self.subTest(tokens=tokens):
                ids = select_blocks(q, k, video_tokens, 0.8, protected_prefix=tokens)
                self.check(ids, len(q), 2, 96, prefix + keep)
                self.assertTrue((ids[..., :prefix] == torch.arange(prefix)).all())
                _, _, omit = centroids(k, k, ids, video_tokens)
                self.assertFalse(omit[..., :prefix].any())
                self.assertTrue((omit.sum(-1) == 96 - prefix - keep).all())
                self.assertTrue(torch.equal(omit, (ids[..., None] != torch.arange(96)).all(dim=2)))

    def test_first_frame_query_and_suffix_choose_from_remaining_tiles(self):
        q = torch.ones(9 * 64 + 7, 2, 1)
        k = torch.arange(10, dtype=torch.float32).repeat_interleave(64)[:len(q), None, None]
        k[:128] = 1e4  # A large score for a protected key must not reduce the top-k budget.
        q[-7:] = -1
        video_tokens = 8 * 64 + 4
        # Force a query chunk to straddle the protected-prefix boundary.
        with patch.object(selector, "_SCORE_ELEMENTS", 3 * 6):
            ids = select_blocks(q, k, video_tokens, 0.5, protected_prefix=65)
        self.check(ids, len(q), 1, 8, 5)
        optional = ids[0, :, 2:5].sort(-1).values
        self.assertEqual(optional[0].tolist(), [5, 6, 7])
        self.assertEqual(optional[2].tolist(), [2, 6, 7])
        self.assertEqual(optional[3].tolist(), [3, 6, 7])
        self.assertEqual(optional[-1].tolist(), [2, 3, 4])
        # With a single optional block, only the prefix and suffix need
        # scoring. Every optional video query uses its own block directly.
        ids = select_blocks(q, k, video_tokens, 1.0, protected_prefix=65)
        self.check(ids, len(q), 1, 8, 3)
        self.assertEqual(ids[0, :, 2].tolist(), [7, 7, 2, 3, 4, 5, 6, 7, 7, 2])

    def test_first_frame_overlaps_protected_suffix_without_duplicates(self):
        for n, video in ((64, 64), (512, 512), (513, 513), (716, 421)):
            q, k = inputs(n)
            ids = select_blocks(q, k, video, 0.95, protected_prefix=video)
            self.assertTrue((ids == torch.arange((n + 63) // 64)).all())
            self.assertFalse(centroids(k, k, ids, video)[2].any())

    def test_long_sequence_has_bounded_score_tiles(self):
        n = 170_003
        q, k = inputs(n, hq=2, hk=1, d=1)
        sizes = []
        original = torch.bmm

        def checked(a, b):
            sizes.append(a.shape[0] * a.shape[1] * b.shape[-1])
            self.assertLessEqual(sizes[-1], selector._SCORE_ELEMENTS)
            return original(a, b)

        with patch.object(torch, "bmm", checked):
            ids = select_blocks(q, k, 169_640, 0.99)
        self.assertGreater(len(sizes), 1)
        self.check(ids, n, 1, 2650, 27)

    def test_reject_bad_shapes_or_non_host_budgets(self):
        q, k = inputs(130)
        for bad_q, bad_k in ((q[:, :-1], k), (q, k[:1]), (q, k[..., :-1]),
                             (q[:, :0], k), (q, k[:, :0]), (q[:, 0], k), (q, k.int())):
            with self.assertRaises(ValueError):
                select_blocks(bad_q, bad_k, 65, 0.5)
        for v in (-1, 131, False, 64.5, torch.tensor(65)):
            with self.assertRaises(ValueError):
                select_blocks(q, k, v, 0.5)
        for s in (-1, float("nan"), float("inf"), True, 1.1, torch.tensor(0.5)):
            with self.assertRaises(ValueError):
                select_blocks(q, k, 65, s)
        for prefix in (-1, 66, True, 63.1, torch.tensor(64)):
            with self.assertRaises(ValueError):
                select_blocks(q, k, 65, 0.8, protected_prefix=prefix)


class SparseCentroids(unittest.TestCase):
    def test_means_and_omissions_match_per_head_membership(self):
        q, k = inputs(64 * 11 + 9)
        v = (k * -1.5 + 4.0).transpose(0, 1).contiguous().transpose(0, 1)
        video_tokens = 64 * 8 + 33
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                keys, values = k.to(dtype), v.to(dtype)
                ids = select_blocks(q.to(dtype), keys, video_tokens, 0.75)
                original = ids.clone()
                with patch.object(selector, "_POOL_ELEMENTS", 64 * 2 * 7 * 3):
                    km, vm, omit = centroids(keys, values, ids, video_tokens)
                self.assertTrue(torch.equal(ids, original))
                for actual, src in ((km, keys), (vm, values)):
                    expected = torch.stack([part.float().mean(0) for part in src[:512].split(64)], dim=1)
                    self.assertEqual(actual.shape, (2, 8, 7))
                    self.assertTrue(actual.is_contiguous())
                    self.assertEqual(actual.dtype, torch.bfloat16)
                    self.assertTrue(torch.equal(actual, expected.bfloat16()))
                self.assertEqual(omit.shape, (2, 12, 8))
                self.assertTrue(omit.is_contiguous())
                self.assertEqual(omit.dtype, torch.bool)
                expected = (ids[..., None] != torch.arange(8)).all(dim=2)
                self.assertTrue(torch.equal(omit, expected))
                self.assertTrue((omit.sum(-1) == 6).all())

    def test_protected_tail_has_no_centroid_or_mask_entry(self):
        for n, video, c in ((321, 319, 4), (320, 320, 4), (320, 256, 4), (257, 257, 4)):
            with self.subTest(n=n, video=video):
                q, k = inputs(n, hq=2, hk=1, d=3)
                k[c * 64:] = float("nan")
                ids = select_blocks(q, k, video, 1.0)
                km, vm, omit = centroids(k, -k, ids, video)
                self.assertEqual(km.shape, (1, c, 3))
                self.assertTrue(torch.isfinite(km).all())
                self.assertTrue(torch.equal(vm, -km))
                self.assertTrue((omit.sum(-1) == c - 1).all())
                self.assertFalse(omit[0, :c].diagonal().any())

    def test_dense_and_fully_protected_sequences(self):
        for n, video, c in ((0, 0, 0), (1, 1, 0), (64, 64, 0), (300, 63, 0), (257, 0, 0), (257, 252, 3)):
            with self.subTest(n=n, video=video):
                q, k = inputs(n)
                ids = select_blocks(q, k, video, 0.0 if c else 0.8)
                km, vm, omit = centroids(k, k, ids, video)
                self.assertEqual(km.shape, (2, c, 7))
                self.assertEqual(vm.shape, (2, c, 7))
                self.assertEqual(omit.shape, (2, (n + 63) // 64, c))
                self.assertTrue(all(t.is_contiguous() for t in (km, vm, omit)))
                self.assertFalse(omit.any())

    def test_legacy_scatter_uses_bounded_int64_chunks(self):
        q, k = inputs(512)
        indices = select_blocks(q, k, 384, 0.5)
        original = torch.Tensor.scatter_
        calls = []

        def legacy_scatter(tensor, dim, index, value):
            if index.dtype != torch.int64:
                raise RuntimeError("scatter(): Expected dtype int64 for index")
            calls.append(index.numel())
            return original(tensor, dim, index, value)

        with (patch.object(torch.Tensor, "scatter_", legacy_scatter),
              patch.object(selector, "_SCORE_ELEMENTS", 12)):
            _, _, omit = centroids(k, k, indices, 384)
        self.assertEqual(calls, [12] * 4)
        self.assertTrue(torch.equal(omit, (indices[..., None] != torch.arange(6)).all(dim=2)))

    def test_reject_inconsistent_selector_metadata(self):
        q, k = inputs(512)
        indices = select_blocks(q, k, 260, 0.5)
        for keys, values, ids, video in (
            (k, k[:-1], indices, 260), (k, k.int(), indices, 260), (k, k, indices, 513),
            (k, k, indices[:, 0], 260), (k, k, indices.float(), 260),
            (k, k, indices[..., :2], 260), (k, k, indices[:1], 260),
        ):
            with self.assertRaises(ValueError):
                centroids(keys, values, ids, video)


if __name__ == "__main__":
    unittest.main()
