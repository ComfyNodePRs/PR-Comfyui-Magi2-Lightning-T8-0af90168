"""Opt-in parallel sources, isolation and bounded staging lifetime."""
import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
from backend import t8_bank_io as io, weights


class BankIOTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, MAGI2_T8_MIXED_READ="1",
                         MAGI2_T8_STRIPE_DIR="", MAGI2_T8_PACK_DIR="", MAGI2_T8_MIRROR_INDEX="",
                         MAGI2_T8_MAX_GBPS="", MAGI2_T8_PRIMARY_GBPS="")
        env.start()
        self.addCleanup(env.stop)
        room = patch.object(io.weights, "_host_headroom", return_value=3 * io.G)
        self.available = room.start()
        self.addCleanup(room.stop)
        self.options = NS(io_profile="windows_nvme", prefetch=True,
                          experts_per_batch=32, io_window="wide128")
        self.banks = [
            [NS(_source_stat=NS(st_dev=volume), _file_parts=[(volume, 0)], fmt=fmt)
             for _ in range(2)]
            for volume, fmt in enumerate(["convrot_w4a4", "fitq2"])
        ]
        self.stage = weights.PinnedStaging("windows_nvme")
        self.addCleanup(self.stage.clear)

    def eligible(self, dev="cuda", room=7 * io.G):
        return io.allow(self.options, self.banks, dev, io.G, self.stage, room)

    def test_opt_in_and_budget(self):
        self.assertTrue(self.eligible())
        self.assertFalse(self.eligible("cpu"))
        self.assertFalse(self.eligible(room=6 * io.G - 1))
        for env in [dict(MAGI2_T8_MIXED_READ="0"), dict(MAGI2_T8_STRIPE_DIR="set"),
                    dict(MAGI2_T8_PACK_DIR="set"), dict(MAGI2_T8_MIRROR_INDEX="x")]:
            with patch.dict(os.environ, env):
                self.assertFalse(self.eligible())
        with patch.object(self.stage, "primary_budget", object()):
            self.assertFalse(self.eligible())
        with patch.object(self.stage, "read_limit_gbps", 2.):
            self.assertFalse(self.eligible())
        with patch.object(self.options, "prefetch", False):
            self.assertFalse(self.eligible())
        with patch.object(self.options, "io_profile", "system"):
            self.assertFalse(self.eligible())
        self.available.return_value = 2 * io.G - 1
        self.assertFalse(self.eligible())

    def test_require_complete_independent_sources(self):
        for attr, invalid in [("_source_stat",None),("_file_parts",None),("fmt","fp8")]:
            with patch.object(self.banks[0][1], attr, invalid):
                self.assertFalse(self.eligible())
        self.banks[0][1]._source_stat.st_dev = 1
        self.assertFalse(self.eligible())
        self.banks[0][0]._source_stat.st_dev = 1
        self.assertFalse(self.eligible())
        self.banks.pop()
        self.assertFalse(self.eligible())

    def test_head_order_and_windows(self):
        parts=[(0,0), (3,0), (3,1), (15,0)]
        self.assertEqual([v for head in io.split(parts) for v in head],parts)
        for bad in [[(16,1)], [(-1,1)], [(2,0),(1,1)]]:
            with self.assertRaises(ValueError):
                io.split(bad)
        for kind, n in (("auto",256), ("wide256",256), ("wide128",128),
                         ("standard",32), ("exact",32)):
            self.options.io_window = kind
            self.assertEqual(io.window(self.options), n)

    def test_independent_workers_and_owner_cleanup(self):
        peer = io.secondary(self.stage)
        self.assertIsNot(peer, self.stage)
        first = self.stage._get_pool()
        other = peer._get_pool()
        self.assertIsNot(first, other)
        self.stage.last_scan = True
        self.assertIs(io.secondary(self.stage),peer)
        self.assertTrue(peer.last_scan)
        peer.clear = Mock(wraps=peer.clear)
        self.stage.clear()
        self.stage.clear()
        self.assertIsNone(self.stage._t8_mixed_peer)
        peer.clear.assert_called_once()
        for pool in [first,other]:
            with self.assertRaises(RuntimeError):
                pool.submit(lambda: None)


if __name__ == "__main__":
    unittest.main()
