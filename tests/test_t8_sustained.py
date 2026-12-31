"""Rate and I/O accounting tests with an injected monotonic clock."""
import os
import unittest
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from backend import t8_sustained as sustain
from backend.weights import PinnedStaging
from backend.t8_perf import describe

class SustainedTests(unittest.TestCase):
    def setUp(self):
        env=patch.dict(os.environ,{'MAGI2_T8_PRIMARY_GBPS':'2','MAGI2_T8_BURST_GB':'0.4',
                                   'MAGI2_T8_MAX_GBPS':'0'})
        slot=patch.object(sustain,'_shared',None)
        for p in (env,slot):
            p.start()
            self.addCleanup(p.stop)

    def test_bursts_idle_credit_and_reuse(self):
        p=sustain.configured()
        self.assertIs(p,sustain.configured())
        self.assertAlmostEqual(p.reserve(200_000_000,5.),4.9)
        self.assertAlmostEqual(p.reserve(400_000_000,5.01),5.1)
        self.assertAlmostEqual(p.reserve(400_000_000,11.),11.)
        self.assertAlmostEqual(p.reserve(0,11.),11.)
        self.assertAlmostEqual(p.reserve(200_000_000,11.01),11.1)
        os.environ['MAGI2_T8_PRIMARY_GBPS']='2.5'
        self.assertIsNot(sustain.configured(),p)
        with self.assertRaises(ValueError):
            sustain.Budget(0.,0.)

    def test_invalid_and_unrequested(self):
        for k in ('-1','0','nan','inf','.01','foo','121'):
            with patch.dict(os.environ,MAGI2_T8_PRIMARY_GBPS=k):
                self.assertIsNone(sustain.configured())
        for k in ('-1','nan','foo','513'):
            with patch.dict(os.environ,MAGI2_T8_BURST_GB=k):
                self.assertIsNone(sustain.configured())
        st=PinnedStaging('buffered')
        self.addCleanup(st.clear)
        self.assertIsNone(st.primary_budget)
        self.assertFalse(st.read_limit_gbps)

    def test_dual_drive_primary_only_across_jobs(self):
        a=PinnedStaging('windows_nvme')
        b=PinnedStaging('windows_nvme')
        self.addCleanup(a.clear)
        self.addCleanup(b.clear)
        self.assertIs(a.primary_budget,b.primary_budget)
        with patch('backend.weights.time.perf_counter',side_effect=[8.005,8.01,8.03,8.1]), \
             patch('backend.weights.time.sleep')as sleep:
            a.pace_read(600_000_000,8.,200_000_000)
            b.pace_read(500_000_000,8.005,500_000_000)
            sleep.assert_not_called()
            b.pace_read(300_000_000,8.01,100_000_000)
            sleep.assert_called_once()
            self.assertAlmostEqual(sleep.call_args.args[0],.07)
            self.assertAlmostEqual(a.pace_seconds,0.)
            self.assertAlmostEqual(b.pace_seconds,.07)
            self.assertEqual(b.slow_batches,0)
            self.assertEqual(b.read_seconds,0.)

    def test_no_double_wait(self):
        with patch.dict(os.environ,MAGI2_T8_MAX_GBPS='2.5',MAGI2_T8_BURST_GB='0'):
            st=PinnedStaging('windows_nvme')
        self.addCleanup(st.clear)
        with patch('backend.weights.time.perf_counter',side_effect=[4.01,4.05,5.2]), \
             patch('backend.weights.time.sleep')as sleep:
            st.pace_read(100_000_000,4.)
            st.pace_read(100_000_000,5.)
            sleep.assert_called_once()
            self.assertAlmostEqual(sleep.call_args.args[0],.04)
            self.assertAlmostEqual(st.pace_seconds,.04)
        txt=describe(dict(read_limit_gbps=2.5,primary_limit_gbps=2.,primary_burst_gb=90.,
                          pacing_seconds=.04,staged_reads=[dict(bytes=100_000_000,seconds=.2)]))
        self.assertIn('主盘持续读速',txt)
        self.assertIn('90.0 GB',txt)
        self.assertEqual(txt.count('额外等待'),1)

    def test_concurrent_callers(self):
        r=sustain.Budget(1.,.08)
        with ThreadPoolExecutor(max_workers=4) as pool:
            slots=sorted(pool.map(lambda _:r.reserve(10_000_000,1.),range(40)))
        for i,deadline in enumerate(slots,1):
            self.assertAlmostEqual(deadline,1.+i*.01-.08)
