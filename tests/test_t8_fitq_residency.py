# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import patch
from unittest import TestCase
import os
import nodes
import torch
from backend import t8_fitq_residency as r, t8_fitq as ft
from backend.weights import Swap

def store(gb):
    return NS(device=torch.device("cuda"),direct_cache=True,frozen=False,row_layers={},
              remaining=gb*r.GIB,ram_used=0)

def opts(mode="heads"):
    return Swap(io_profile="windows_nvme",ram_policy="fitq_stream",fitq_residency=mode,
                ram_cache_gb=24,projection_policy="per_clip",io_window="wide256")

class Resident(TestCase):
    def setUp(self):
        ctx=patch.dict(os.environ,{"MAGI2_T8_HOT_ROWS":"1","MAGI2_T8_GATHER":"1","MAGI2_T8_PACK_DIR":""})
        ctx.start()
        self.addCleanup(ctx.stop)

    def test_controls_keep_defaults(self):
        ui=nodes.NODE_CLASS_MAPPINGS["T8MAGI2ExpertPolicy"]()
        base=Swap(io_profile="windows_nvme")
        for choice,mode in [("fitq_resident","heads"),("fitq_frequent","frequency"),("fitq_stream","off")]:
            result,=ui.settings(base,ram_policy=choice)
            self.assertEqual(result,replace(base,ram_policy="fitq_stream",fitq_residency=mode))
        self.assertEqual(base.fitq_residency,"off")
        with self.assertRaises(ValueError):replace(base,fitq_residency="heads")
        with self.assertRaises(ValueError):replace(opts(),fitq_residency="other")
        with self.assertRaises(ValueError):ui.settings(Swap(),ram_policy="fitq_resident")

    def test_budget_core_and_scales(self):
        c=store(24)
        with r.core_budget(c,opts()):
            self.assertEqual(c.remaining,4*r.GIB)
            c.remaining-=4*r.GIB
        self.assertEqual(c.remaining,20*r.GIB)
        scales=36*16*256*4608*4
        ft.plan_rows(c,scales,opts())
        self.assertEqual(c.fitq_row_bytes,(20*r.GIB-scales)//36)
        self.assertLessEqual(c.fitq_row_bytes*36+scales+4*r.GIB,24*r.GIB)

    def test_late_core_reads_cannot_spend_the_expert_reservation(self):
        from backend.weights import HostCache
        c=HostCache(24)
        c.fitq_resident_policy="heads"
        ft.plan_rows(c,36*16*256*4608*4,opts())
        self.assertTrue(c.fitq_core_sealed)
        large=torch.zeros((512,1024),dtype=torch.int32)
        handle=NS(get_tensor=lambda key:large)
        key="block.layers.17.attention.q_proj.weight"
        with patch('backend.weights._host_headroom',return_value=18*r.GIB):
            self.assertIs(c.get(handle,key),large)
            self.assertNotIn(key,c.tensors)
            self.assertEqual(c.remaining,24*r.GIB)
            k="block.layers.17.mlp.heads.0.w13.s_row"
            cached=c.get(handle,k)
            self.assertIsNot(cached,large)
            self.assertIs(c.tensors[k],cached)
            self.assertEqual(c.remaining,24*r.GIB-large.nbytes)
            c.tensors[key]=cached
            self.assertIs(c.get(handle,key),cached)
            stock=HostCache(24)
            ft.plan_rows(stock,0,opts("off"))
            self.assertFalse(getattr(stock,"fitq_core_sealed",False))
            self.assertIsNot(stock.get(handle,key),large)

    def test_budget_recovers_on_error(self):
        c=store(18)
        with self.assertRaisesRegex(RuntimeError,"interrupt"):
            with r.core_budget(c,opts()):
                c.remaining-=111
                raise RuntimeError("interrupt")
        self.assertEqual(c.remaining,18*r.GIB-111)

    def test_skip_low_ram_mixed_device_and_flags(self):
        for gb,mode,alter in [(4,"heads",{}),(6,"frequency",{}),(24,"off",{}),
                            (24,"heads",{"direct_cache":False}),(24,"heads",{"frozen":True}),
                            (24,"heads",{"device":torch.device("cpu")}),(24,"heads",{"row_layers":{1:2}})]:
            c=store(gb);c.__dict__.update(alter)
            with r.core_budget(c,opts(mode)):self.assertEqual(c.remaining,gb*r.GIB)
            self.assertEqual(r.report(c)["fitq_residency_active"],"off")
        for flag,val in (("MAGI2_T8_HOT_ROWS","0"),("MAGI2_T8_GATHER","0"),("MAGI2_T8_PACK_DIR","test")):
            with patch.dict(os.environ,{flag:val}):
                self.assertFalse(r.supported(store(24),opts()))

    def test_heads_and_exclusions(self):
        schedule=[(0,1,4,[0,8,2],0,10),(1,256,259,[1,1,2],0,4)]
        self.assertEqual(r.front_rows(schedule,1),[2])
        self.assertEqual(r.front_rows(schedule,1,{2}),[3])
        self.assertEqual(r.front_rows(schedule,257),list(range(257)))
        self.assertEqual(r.complete_prefix([0,1,2,5]),3)
        for c in [1,255,256,257,512,4096]:
            out=r.front_rows(schedule,c,{0,1,256})
            self.assertEqual(out,sorted(set(out)-{0,1,256}))
            self.assertLessEqual(len(out),c)
        with self.assertRaises(ValueError):r.front_rows(schedule,-1)
        with self.assertRaises(ValueError):r.front_rows(schedule[::-1],256)

    def test_row_data_survives_gaps(self):
        g,d=8192,12288
        heads=tuple(i*100_000_000 for i in range(16))
        offsets=(heads,tuple(k+50_000_000 for k in heads))
        row=ft.HeadRows([0,1,2],offsets,(1,2,3,4),strides=(g,d))
        c=store(8);c.fitq_resident_policy="heads";c.row_layers={"x":row}
        self.assertEqual(r.report(c)["fitq_row_ready"],0)
        for name,size in enumerate((g,d)):
            seq=bytearray(os.urandom(size*3))
            first=row.plan(row.identity,offsets[name][0],0,3,size,None)
            first.complete(memoryview(seq))
            self.assertEqual(len(row.saved[size]),3)
            nxt=row.plan(row.identity,offsets[name][0],0,3,size,None)
            self.assertFalse(nxt.missing)
            other=bytearray(size*3)
            nxt.complete(memoryview(other))
            self.assertEqual(seq,other)
            self.assertIsNone(row.plan((5,6,7,8),offsets[name][0],0,3,size,None))
            self.assertIsNone(row.plan(row.identity,offsets[name][0]+8,0,3,size,None))
        m=r.report(c)
        self.assertEqual(m["fitq_row_ready"],3)
        self.assertEqual(m["fitq_row_ready_bytes"],3*(g+d))
