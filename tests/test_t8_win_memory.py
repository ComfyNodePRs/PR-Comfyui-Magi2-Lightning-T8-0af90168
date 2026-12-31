"""Host-wide pressure and per-request process counters must not be combined."""
import json
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch, Mock

from backend import t8_win_memory as wm
from backend.t8_perf import describe

G = wm.GIB


def counters(private, working, peak, max_working):
    return NS(private=private*G, rss=working*G,
              peak_pagefile=peak*G, peak_wset=max_working*G)


class MemoryReportTests(unittest.TestCase):
    def test_old_process_highs_cannot_be_claimed_by_a_new_run(self):
        read = Mock(side_effect=[counters(9, 8, 72, 40), counters(18, 16, 72, 40),
                                 counters(12, 9, 72, 40)])
        samples = [NS(ullAvailPhys=r*G, ullAvailPageFile=c*G) for r, c in [(28, 40),(12, 33),(20, 31)]]
        stats = {"cache_gib": (8.25, 5.125)}
        with patch.object(wm, "_status", side_effect=samples):
            tracker = wm.SampledMemory(read)
            tracker.observe()
            tracker.finish(stats)
        info = stats["windows_memory_bytes"]
        self.assertEqual(info["start_private"], 9*G)
        self.assertEqual(info["end_private"], 12*G)
        self.assertEqual(info["max_sampled_private"], 18*G)
        self.assertEqual(info["max_sampled_working_set"], 16*G)
        self.assertEqual(info["min_available_ram"], 12*G)
        self.assertEqual(info["min_available_commit"], 31*G)
        self.assertNotIn("new_peak_private", info)
        self.assertNotIn("new_peak_working_set", info)
        msg = describe(json.loads(json.dumps(stats)))
        self.assertIn("私有提交量观测最高 18.00", msg)
        self.assertIn("工作集观测最高 16.00", msg)
        self.assertIn("内存 8.25", msg)
        self.assertIn("可用提交额度最低 31.00", msg)
        self.assertNotIn("峰值", msg)

    def test_new_peak_can_happen_between_callbacks(self):
        read = Mock(side_effect=[counters(4, 3, 12, 10), counters(9, 8, 21, 10)])
        stats = {}
        with patch.object(wm, "_status", return_value=None):
            wm.SampledMemory(read).finish(stats)
        self.assertEqual(stats["windows_memory_bytes"]["new_peak_private"], 21*G)
        self.assertIn("提交量峰值 21.00", describe(stats))
        self.assertIn("工作集观测最高 8.00", describe(stats))
        self.assertNotIn("可用提交额度", describe(stats))

    def test_missing_or_denied_counters_do_not_break_sampling(self):
        stats = {}
        with patch.object(wm, "sys", NS(platform="linux")):
            self.assertIsNone(wm.start_report(stats))
        with patch.object(wm, "sys", NS(platform="win32")):
            import psutil
            with patch.object(psutil, "Process", side_effect=psutil.AccessDenied()):
                self.assertIsNone(wm.start_report(stats))
                self.assertIsNone(wm.start_report(None))
            with patch.object(psutil, "Process") as process:
                process.return_value.memory_info.side_effect = psutil.AccessDenied()
                wm.start_report(stats).finish(stats)
        self.assertEqual(stats, {})

    def test_zero_or_only_rss_available(self):
        stats = {}
        with patch.object(wm, "_status", return_value=None):
            wm.SampledMemory(lambda: NS(rss=0)).finish(stats)
        self.assertNotIn("私有提交", describe(stats))
        self.assertIn("工作集观测最高 0.00", describe(stats))
