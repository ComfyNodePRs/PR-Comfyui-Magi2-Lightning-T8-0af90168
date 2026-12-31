import os
from pathlib import Path
import unittest
from unittest.mock import patch

from backend import weights
from backend.t8_hot_rows import frequencies, choose, GATE, DOWN, STRIDE


class RotationOption(unittest.TestCase):
    def setUp(self):
        env = {key: val for key,val in os.environ.items() if not key.startswith('MAGI2_T8_')}
        cm = patch.dict(os.environ,env,clear=True)
        cm.start()
        self.addCleanup(cm.stop)

    def test_only_for_opted_in_profile(self):
        for profile, policy, enabled in [
                ('windows_nvme','hot_rows',False), ('windows_nvme','standard',False),
                ('windows_nvme','rotating_rows',True), ('buffered','rotating_rows',False),
                ('system','rotating_rows',False)]:
            st = weights.PinnedStaging(profile,ram_policy=policy)
            self.assertEqual(st.pending_fills is not None,enabled)
            self.assertEqual(st.prepared is not None,enabled)
            self.assertFalse(st._partial_h2d)
        self.assertFalse(any(k.startswith('MAGI2_T8_') for k in os.environ))

    def plan(self, policy='rotating_rows', profile='windows_nvme'):
        cache = weights.HostCache(1)
        cache.vram_remaining = 1024
        offsets = {}
        for component,nbytes in [('gate_up',GATE),('down',DOWN)]:
            base = 'layer.3.moe_mlp.W_'+component
            offsets[base+'.comfy_quant']=(0,2)
            offsets[base+'.weight']=(2,2+4096*nbytes)
            offsets[base+'.weight_scale']=(0,512)
        with patch('backend.t8_cache_io.windows_overlapped',return_value=True), \
             patch.object(weights,'_tensor_offsets',return_value=offsets):
            cache.plan_int4([Path(__file__)],profile,ram_policy=policy)
        return cache

    def test_one_extra_slot_and_immutable_defaults(self):
        rotate = self.plan()
        self.assertTrue(rotate.rotate_rows)
        self.assertIsNotNone(rotate.bulk)
        self.assertEqual(rotate.row_limit,2**30//(STRIDE*2))
        self.assertFalse(rotate.ram_codec)
        fixed = self.plan('hot_rows')
        self.assertEqual(fixed.row_limit,2**30//STRIDE)
        self.assertFalse(fixed.rotate_rows)
        self.assertIsNone(fixed.bulk)
        self.assertEqual(self.plan('standard').row_limit,0)
        self.assertEqual(self.plan(profile='system').row_limit,0)
        self.assertFalse(any(k.startswith('MAGI2_T8_') for k in os.environ))

    def test_opt_outs(self):
        names = ('ASYNC_FILL','LAYER_CACHE','BULK_CACHE','RING_ROWS')
        with patch.dict(os.environ,{'MAGI2_T8_'+n:'0' for n in names}):
            stage = weights.PinnedStaging('windows_nvme',ram_policy='rotating_rows')
            self.assertIsNone(stage.pending_fills)
            self.assertIsNone(stage.prepared)
            opt = self.plan()
            self.assertFalse(opt.rotate_rows)
            self.assertIsNone(opt.bulk)
            self.assertEqual(opt.row_limit,2**30//STRIDE)
        with patch.dict(os.environ,{'MAGI2_T8_HOT_ROWS':'0'}):
            self.assertEqual(self.plan().row_limit,0)
        with patch.dict(os.environ,{'MAGI2_T8_PACK_DIR':'some-file'}):
            self.assertEqual(self.plan().row_limit,0)

    def test_schedule_gaps_and_malformed_ranges(self):
        old=[(0,1,4,[1,0,15],0,16),(1,4094,4096,[4,8],16,28)]
        active=[(0,1,4,[9,10,1],0,20),(1,4094,4096,[4,5],20,29)]
        freq=frequencies(old)
        self.assertEqual(len(freq),4096)
        self.assertEqual(sum(freq),28)
        self.assertEqual(freq[:5],[0,1,0,15,0])
        self.assertEqual(choose(active,2,priority=freq),[3,4095])
        self.assertEqual(choose(active,2,exclude={3},priority=freq),[4094,4095])
        for lo,hi in [(-1,0),(0,2),(4096,4097),(3,2)]:
            with self.assertRaises(ValueError):
                frequencies([(0,lo,hi,[1],0,1)])
