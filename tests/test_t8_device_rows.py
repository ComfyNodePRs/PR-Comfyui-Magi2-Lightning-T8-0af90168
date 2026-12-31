"""Exact reconstruction across the file, host and device row tiers."""
import os
import unittest
from unittest.mock import patch
from dataclasses import replace
from types import SimpleNamespace

import torch
from backend import t8_device_rows as device_rows
from backend import t8_hot_rows as ram
from backend import memory

class DeviceRowsTests(unittest.TestCase):
    def test_fixed_banks_and_budget_are_required(self):
        entries=[(2,"layer.%d.W_gate_up.weight"%i,4096*ram.GATE)for i in range(36)]
        self.assertEqual(device_rows.count(entries,3*2**30,3.),0)
        entries += [(2,"layer.%d.W_down.weight"%i,4096*ram.DOWN)for i in range(36)]
        self.assertEqual(device_rows.count(entries,3*2**30,3.),56)
        self.assertEqual(device_rows.count(entries,ram.STRIDE*36*8,.5),8)
        self.assertEqual(device_rows.count(entries,3*2**30,0.),0)
        for value in ("-0.5","nan","7","typo","inf","0"):
            with patch.dict(os.environ,MAGI2_T8_DEVICE_ROWS_GIB=value):
                self.assertEqual(device_rows.requested("rotating_rows"),0.)
        for value in ("-1","10.25","nan","0","16","bad"):
            with patch.dict(os.environ,MAGI2_T8_ROW_RESERVE_GIB=value):
                self.assertEqual(device_rows.reserve_gib("rotating_rows",15.),15.)

    def test_graph_limits_still_apply(self):
        options=replace(memory.requested_limits(),ram_policy="rotating_rows",io_profile="windows_nvme")
        with patch.dict(os.environ,MAGI2_T8_DEVICE_ROWS_GIB="3",MAGI2_T8_ROW_RESERVE_GIB="11"), \
             patch("backend.memory.os.name","nt"), \
             patch("backend.t8_io.windows_overlapped",return_value=True), \
             patch("backend.t8_unmap.enabled",return_value=True), \
             patch("backend.t8_cache_io.supported",return_value=True):
            plan=memory.fit_limits(options,3330,40,23)
            self.assertEqual((plan.ram_cache_gb,plan.vram_cache_gb),(29,14.5))
            self.assertLessEqual(plan.vram_cache_gb,23-memory.activation_reserve(3330))
            low=memory.fit_limits(replace(options,ram_cache_gb=6,vram_cache_gb=7),3330,40,23)
            self.assertEqual((low.ram_cache_gb,low.vram_cache_gb),(6,7))
            for x in (replace(options,ram_policy="standard"),replace(options,ram_policy="hot_rows")):
                plan=memory.fit_limits(x,3330,40,23)
                self.assertEqual((plan.ram_cache_gb,plan.vram_cache_gb),(25,11.5))
            with patch("backend.t8_unmap.enabled",return_value=False):
                plan=memory.fit_limits(options,3330,40,23)
                self.assertEqual((plan.ram_cache_gb,plan.vram_cache_gb),(25,11.5))
            self.assertLessEqual(memory.fit_limits(options,8192,40,19).vram_cache_gb,9.5)
            self.assertLessEqual(memory.fit_limits(options,33000,40,23).vram_cache_gb,11.5)
            self.assertLessEqual(memory.fit_limits(options,3330,40,23,retain=True).vram_cache_gb,11.)

    def check_mixed(self,device):
        dims=(1024,512)
        positions=(48,524336)
        dev=torch.device(device)
        cpu=ram.Rows([0,1,4],positions,("a",),strides=dims)
        wall=cpu.device_rows=device_rows.Resident([2,3,5],dims,dev)
        bank=[torch.arange(8*size).view(8,size).add_(torch.arange(8)[:,None]*37).to(torch.uint8)
              for size in dims]
        results=[]
        for phase in (0,1,2):
            if phase==0:
                a,n,ranges=0,6,((0,1),(2,4),(5,6))
            elif phase==1:
                a,n,ranges=1,7,((0,7),)
            else:
                a,n,ranges=0,6,((0,6),)
            for size,offset,truth in zip(dims,positions,bank):
                p=cpu.plan(("a",),offset+a*size,a,n,size,(n,ranges))
                src=torch.full((n,size),199,dtype=torch.uint8)
                reads=((0,n),) if p.missing is None else (p.missing[1] if p.missing else ())
                for i,j in reads:
                    src[i:j].copy_(truth[a+i:a+j])
                p.complete(memoryview(src.numpy().reshape(-1)))
                if phase==0:self.assertEqual(len(p.device_new),3)
                if phase==2:
                    self.assertFalse(p.missing)
                    self.assertEqual(len(p.device_hit),3)
                    self.assertEqual(len(p.hit),3)
                stream=torch.cuda.Stream(device=dev) if dev.type=="cuda" else None
                from contextlib import nullcontext
                with torch.cuda.stream(stream) if stream else nullcontext():
                    dst=src.view(-1).to(dev)
                    wall.update(dst,stream,a,size,p.device_new,p.device_hit)
                    results.append((dst.view(n,size),stream,ranges,truth[a:a+n]))
        for dst,stream,ranges,truth in results:
            if stream:stream.synchronize()
            for lo,hi in ranges:torch.testing.assert_close(dst[lo:hi].cpu(),truth[lo:hi],rtol=0.,atol=0.)
        self.assertIsNone(cpu.plan(("changed",),48,0,6,dims[0],None))
        self.assertIsNone(cpu.plan(("a",),49,0,6,dims[0],None))

    def test_mixed(self):
        self.check_mixed('cpu')

    def test_device_report(self):
        from backend.t8_perf import describe
        msg=describe(dict(staged_reads=[dict(bytes=100,seconds=1.)],
            device_row_fill_bytes=1100000000,device_row_hit_bytes=3700000000))
        self.assertIn("显存常驻专家权重 1.10 GB",msg)
        self.assertIn("累计命中 3.70 GB",msg)

    @unittest.skipUnless(os.getenv("T8_MAGI2_TEST_CUDA")=="1","requires explicit CUDA test")
    def test_mixed_cuda(self):
        self.check_mixed('cuda:0')

    def test_unpublished_rows_are_misses(self):
        cpu=ram.Rows([0],(0,256),"file",strides=(32,16))
        wall=cpu.device_rows=device_rows.Resident([1],(32,16),"cpu")
        for _ in range(2):
            p=cpu.plan("file",32,1,1,32,None)
            self.assertIsNone(p.missing)  # full read, no cached hit yet
            self.assertFalse(p.device_hit)
            self.assertEqual(p.device_new,[(0,0)])
        with self.assertRaises(ValueError):
            wall.update(torch.empty(1,32,dtype=torch.uint8),None,1,32,p.device_new,p.device_hit)
        self.assertFalse(wall.saved[32])

    def test_randomized_active_sets_and_slab_offsets(self):
        import random
        from backend.t8_gather import runs
        rng=random.Random(293)
        width=(64,32)
        pool=list(range(64))
        rng.shuffle(pool)
        rows=ram.Rows(pool[:20],(200,9000),7,strides=width)
        resident=rows.device_rows=device_rows.Resident(pool[20:44],width,'cpu')
        banks=[torch.randint(0,256,(64,s),dtype=torch.uint8)for s in width]
        for k in range(150):
            first=rng.randrange(48)
            n=rng.randrange(1,65-first)
            active=[rng.choice([0,1,3])for _ in range(n)]
            active[rng.randrange(n)]=1
            for w,offset,source in zip(width,(200,9000),banks):
                p=rows.plan(7,offset+first*w,first,n,w,runs(active))
                if p is None:continue
                backing=torch.zeros(w*n+21,dtype=torch.uint8)
                data=backing[9:9+n*w].view(n,w)
                block=source[first:first+n]
                spans=((0,n),) if p.missing is None else (p.missing[1] if p.missing else ())
                for l,r in spans:data[l:r].copy_(block[l:r])
                p.complete(memoryview(data.numpy().reshape(-1)))
                resident.update(data.flatten(),None,first,w,p.device_new,p.device_hit)
                select=torch.tensor(active)>0
                self.assertTrue(torch.equal(data[select],block[select]))
                self.assertEqual(int(backing[:9].sum()+backing[-12:].sum()),0)

    def test_host_and_resident_reservations_do_not_overlap(self):
        def fake(owner,ii,dims):
            return device_rows.Resident(ii,dims,"cpu")
        holder=SimpleNamespace(device_row_limit=2,row_limit=2,row_layers={},row_pool=None,
                               remaining=12*ram.STRIDE,ram_used=0,rotate_rows=True,frozen=False)
        stat=SimpleNamespace(st_dev=1,st_ino=2,st_size=1024,st_mtime_ns=5)
        def spec(offset,stride):
            return SimpleNamespace(row_owner=holder,_file_parts=[("a",offset,stride,False)],
                                   _source_stat=stat,shape=[4096])
        args=(spec(0,ram.GATE),spec(4096*ram.GATE,ram.DOWN),[(0,0,8,[1]*8,0,8)],lambda:holder.remaining)
        votes=[20,90,80,7,6,5,4,3]+[0]*4088
        with patch.object(device_rows,"allocate",side_effect=fake):
            rows=ram.attach(*args,exclude=(1,),priority=votes)
            self.assertEqual(set(rows.device_rows.table),{0,2})
            self.assertEqual(set(rows.table),{3,4})
            self.assertTrue(set(rows.table).isdisjoint(rows.device_rows.table))
            self.assertIs(rows,ram.attach(*args,exclude=(1,),priority=votes))
            self.assertTrue(set(rows.table).isdisjoint(rows.device_rows.table))
