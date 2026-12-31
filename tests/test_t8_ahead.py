"""Exact slicing, producer ownership and early cancellation without CUDA."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import os

import torch

from backend import t8_ahead as ahead
from backend.weights import BankReader, _GIB


class AheadTests(TestCase):
    def test_only_complete_fixed_rows_may_be_primed(self):
        from backend.t8_hot_rows import GATE, DOWN, FillQueue
        stat = SimpleNamespace(st_dev=1,st_ino=2,st_size=3,st_mtime_ns=4)
        rows = SimpleNamespace(table={5:0,9:1}, saved={GATE:{5,9},DOWN:{5,9}},
                               rotation=None,device_rows=None,identity=(1,2,3,4),
                               offsets={GATE:4096,DOWN:8192})
        owner = SimpleNamespace(row_limit=2,row_layers={"source":rows},rotate_rows=False,frozen=True)
        staging = SimpleNamespace(pending_fills=FillQueue())
        def bank(width):
            return SimpleNamespace(_file_parts=[("source",rows.offsets[width],width)],
                                   _source_stat=stat,row_owner=owner,shape=(4096,8))
        gate,down = bank(GATE),bank(DOWN)
        def eligible(size=14448,profile="windows_nvme"):
            return ahead.frozen_rows(gate,down,size,profile,staging)
        with patch.dict(os.environ, MAGI2_T8_EARLY_HOT="1",MAGI2_T8_GATHER="1",MAGI2_T8_PACK_DIR=""):
            self.assertIs(eligible(),rows)
            self.assertIsNone(eligible(4096))
            self.assertIsNone(eligible(profile="buffered"))
            for obj,field,value in ((owner,"rotate_rows",True),(owner,"frozen",False),
                        (owner,"row_limit",0),(stat,"st_size",40),(rows,"rotation",object()),
                        (down,"row_owner",None),(rows,"device_rows",object()),
                        (gate,"_file_parts",[("source",0,GATE)]),(gate,"_source_stat",None)):
                with patch.object(obj,field,value):
                    self.assertIsNone(eligible())
            for env,value in (("MAGI2_T8_EARLY_HOT","0"),("MAGI2_T8_GATHER","0"),
                              ("MAGI2_T8_PACK_DIR","cache")):
                with patch.dict(os.environ,{env:value}):
                    self.assertIsNone(eligible())
            rows.saved[GATE].remove(9)
            self.assertIsNone(eligible())
            rows.saved[GATE].add(9)
            staging.pending_fills.pending[0].append(object())
            self.assertIsNone(eligible())

    def test_explicit_profile_is_per_clip(self):
        from backend.t8_io import windows_overlapped
        from backend.weights import Swap, PinnedStaging
        with (patch.dict(os.environ,MAGI2_T8_WIN_OVERLAPPED="0",MAGI2_T8_AHEAD_MIB="10"),
              patch("backend.t8_io.windows_readinto",return_value=True),
              patch.object(ahead,"_cuda_headroom",return_value=12*_GIB)):
            pref=Swap(io_profile="windows_nvme")
            staging=PinnedStaging(pref.io_profile)
            self.assertTrue(windows_overlapped(staging.io_profile))
            self.assertEqual(ahead.allowance("cuda",14500,pref.io_profile),1152*1024**2)
            self.assertEqual(ahead.allowance("cuda",14500,"buffered"),0)
            self.assertEqual(ahead.allowance("cuda",14500),10*1024**2)
            self.assertFalse(windows_overlapped())
            self.assertFalse(windows_overlapped("buffered"))
            self.assertEqual(os.environ["MAGI2_T8_WIN_OVERLAPPED"],"0")
            self.assertRaises(ValueError,Swap,io_profile="invalid")
            staging.clear()
    def test_direct_read_ram_only_when_enabled(self):
        from backend.memory import fit_limits, requested_limits
        auto=requested_limits()
        with (patch.dict(os.environ,MAGI2_T8_WIN_STREAM_CACHE="1"),
              patch("backend.memory.os.name","nt"),
              patch("backend.t8_io.windows_overlapped",return_value=True) as enabled):
            self.assertEqual(fit_limits(auto,14000,44.25,24).ram_cache_gb,29.25)
            self.assertEqual(fit_limits(auto,14000,44.25,24,retain=True).ram_cache_gb,22.125)
            self.assertEqual(fit_limits(requested_limits(ram=16),14000,44.25,24).ram_cache_gb,16)
            self.assertEqual(fit_limits(auto,14000,10,24).ram_cache_gb,0)
            enabled.return_value=False
            self.assertEqual(fit_limits(auto,14000,44.25,24).ram_cache_gb,22.125)
    def test_guard(self):
        with patch.dict(os.environ, MAGI2_T8_AHEAD_MIB="1536"), patch.object(
                ahead, "_cuda_headroom", return_value=10*_GIB):
            self.assertEqual(ahead.allowance("cuda",1234),0)
            self.assertEqual(ahead.allowance("cuda",14000),(3*_GIB-14000*6144*2)//2)
            self.assertEqual(ahead.allowance("cuda",60000),0)
            os.environ["MAGI2_T8_AHEAD_MIB"]="bad"
            self.assertEqual(ahead.allowance("cuda",14000),0)

    def test_sliced_views_reuse_transfers(self):
        gate=SimpleNamespace(shape=(32,16,8), parts=[torch.arange(32),torch.ones(32,8)])
        down=SimpleNamespace(shape=(32,8,8), parts=[torch.arange(32)+10])
        def load(span):
            a,b=span
            return tuple([t[a:b] for t in bank.parts] for bank in (gate,down)),span
        with (ThreadPoolExecutor(1) as pool, patch.object(BankReader,"_stage",side_effect=load) as read,
              ahead.AheadReader(gate,down,"cpu",False) as reader):
            reader.pool=pool
            reader._fds["fake"]=None
            self.assertTrue(reader.prime(8, 26000))
            reader._fds.clear()
            self.assertEqual(list(reader._early),[0,8])
            for span,event in [((2,5),(0,8)),((6,7),(0,8)),((8,16),(8,16)),((19,21),(19,21))]:
                (gs,ds),ready=reader._submit(span).result()
                self.assertEqual(ready,event)
                self.assertTrue(torch.equal(gs[0],torch.arange(*span)))
                self.assertTrue(torch.equal(ds[0],torch.arange(*span)+10))
            self.assertEqual(read.call_count,3)
        self.assertFalse(reader._early)

    def test_stop_before_routing(self):
        bank=SimpleNamespace(shape=(64,1,1),parts=[torch.ones(64,1)])
        with ThreadPoolExecutor(1) as pool, patch.object(BankReader, "_stage",return_value=()):
            with ahead.AheadReader(bank,bank,"cpu",False) as reader:
                reader.pool=pool
                reader._fds["fake"]=None
                self.assertTrue(reader.prime(4,2**25))
                reader._fds.clear()
                early=list(reader._early.values())
            self.assertTrue(all(item.done() for item in early))

    def test_first_span_does_not_wait_for_second(self):
        bank=SimpleNamespace(shape=(64,1,1),parts=[torch.ones(64,1)])
        release=Event()
        def stage(span):
            if span[0]:
                self.assertTrue(release.wait(3))
            return ([bank.parts[0][:4]],),span
        with ThreadPoolExecutor(1) as pool, patch.object(BankReader,"_stage",side_effect=stage):
            with ahead.AheadReader(bank,bank,"cpu",False) as reader:
                reader.pool=pool
                reader._fds["fake"]=None
                reader.prime(4,2**25)
                reader._fds.clear()
                try:
                    self.assertEqual(reader._submit((2,3)).result()[1],(0,4))
                    self.assertFalse(reader._early[4].done())
                finally:
                    release.set()

    def test_unselected_failure_propagates(self):
        bank=SimpleNamespace(shape=(64,1,1),parts=[torch.ones(64,1)])
        with ThreadPoolExecutor(1) as pool, patch.object(BankReader,"_stage",side_effect=OSError("broken")) as stage:
            with self.assertRaisesRegex(OSError,"broken"), ahead.AheadReader(bank,bank,"cpu",False) as reader:
                reader.pool=pool
                reader._fds["fake"]=None
                reader.prime(4,2**25)
                reader._fds.clear()
                reader._early[0].exception(timeout=3)
            self.assertEqual(stage.call_count,1)
