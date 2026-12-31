"""I/O-only expert replicas, partial pages, stale indexes and simultaneous RAM hits."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from io import BytesIO
import hashlib
import json
import random
import unittest

from backend import t8_row_lane as lane
from backend.t8_hot_rows import choose, Rows, overlap, disjoint
from tools.stripe_experts import _read_slices, verify

P = lane.PAGE

class Reader:
    def __init__(self,data,fail=False):
        self.data,self.fail = data,fail

    def read_many(self,view,windows):
        for d,n,p in windows:
            view[d:d+n] = self.data[p:p+n]
            if self.fail:
                view[d:d+n] = bytes(n)
                raise OSError("replica temporarily missing")


class RowLaneTests(unittest.TestCase):
    def test_fitq_asymmetric_lexical_spans(self):
        for gate in (262144,327680,393216,524288,655360):
            widths = (131072,163840,196608) if gate < 524288 else (262144,327680)
            for down in widths:
                offsets={}
                cursor=37*P+48
                def name(h,kind):
                    return f"block.layers.6.mlp.heads.{h}.{kind}.streams"
                for h in sorted(range(16),key=str):
                    for kind,width in (("w13",gate),("w2",down)):
                        offsets[name(h,kind)]=(cursor,cursor+width*256)
                        cursor+=width*256+9*P
                rows=[255,256,511,512,10*256+15,4095]
                expected=[]
                for i in rows:
                    h,e=divmod(i,256)
                    for kind,width in (("w13",gate),("w2",down)):
                        a=offsets[name(h,kind)][0]+width*e
                        expected.append((a-48,a-48+width+P))
                self.assertEqual(lane.extents(offsets,rows,cursor),sorted(expected))
                # A run of two neighboring experts touches one common sector per plane.
                runs=lane.extents(offsets,[4,5],cursor)
                self.assertEqual(sum(b-a for a,b in runs),2*(gate+down)+2*P)
                bad=dict(offsets)
                key=name(14,"w13")
                bad[key]=(0,gate*256-1)
                with self.assertRaises(ValueError):lane.extents(bad,rows,cursor)
                del bad[key]
                with self.assertRaises(ValueError):lane.extents(bad,rows,cursor)

    def test_rounding(self):
        a = 9*P+64
        gate,down = lane.BANKS
        b = a+gate[1]*4096+P
        size = b+down[1]*4096
        offsets = {gate[0]:(a,b-P),down[0]:(b,size)}
        spans = lane.extents(offsets,[0,1,3,4095],size)
        # The gap between banks is one page. Outward rounding makes the
        # last gate and first down interval contiguous, so they merge.
        self.assertEqual(len(spans),5)
        self.assertEqual(spans[2],(9*P+4095*gate[1],b-64+2*down[1]+P))
        separate = dict(offsets)
        separate[down[0]] = (b+P,size+P)
        self.assertEqual(len(lane.extents(separate,[0,1,3,4095],size+P)),6)
        self.assertEqual(spans[0],(9*P,10*P+2*gate[1]))
        self.assertEqual(spans[-1][1],size//P*P)
        for bad in [[],[True],[-1],[2,2],[3,1],[4096]]:
            with self.assertRaises(ValueError):
                lane.extents(offsets,bad,size)
        with self.assertRaises(ValueError):
            lane.extents({gate[0]:(0,5)},[1,2],size)

    def test_reconstruction(self):
        rng = random.Random(2026)
        data = rng.randbytes(133*P)
        spans = [(2*P,5*P),(6*P,10*P),(15*P,54*P),(56*P,58*P),(100*P,116*P)]
        side = b"".join(data[a:b] for a,b in spans)
        replica = lane.Replica(Reader(side),spans,[1,2])
        for _ in range(53):
            wishes=[]
            d=0
            for __ in range(9):
                n = rng.randint(1,32)
                start = rng.randint(0,133-n)
                wishes.append((d,n*P,start*P))
                d += (n+1)*P
            gold,got = bytearray(d),bytearray(d)
            Reader(data).read_many(gold,wishes)
            main,other = replica.partition(wishes)
            self.assertEqual(sum(v[1] for v in main+other),sum(v[1] for v in wishes))
            Reader(data).read_many(got,main)
            Reader(side).read_many(got,other)
            self.assertEqual(got,gold)
        for bad in [[(0,P,0),(1,P,P)],[(0,-P,P)],[(0,P,2)]]:
            with self.assertRaises(ValueError):
                replica.partition(bad)
        buffer = bytearray(len(data))
        with ThreadPoolExecutor(max_workers=1) as pool:
            self.assertEqual(replica.read(Reader(data),buffer,[(0,len(data),0)],pool),len(side))
            self.assertEqual(buffer,data)
            replica.second.fail = True
            self.assertEqual(replica.read(Reader(data),buffer,[(0,len(data),0)],pool),0)
            self.assertTrue(replica.failed)
            self.assertEqual(buffer,data)

    def test_capture_and_ram_exclusion(self):
        with TemporaryDirectory() as tmp:
            schedule=[(0,0,4,[2,0,3,10],0,15),(1,43,47,[0,1,6,2],0,9)]
            lane.record(tmp,'test.safetensors',schedule)
            lane.record(tmp,'test.safetensors',schedule)
            self.assertEqual(lane.frequent(tmp,'test.safetensors',3),[2,3,45])
            self.assertEqual(choose(schedule,2,exclude={2,3,45}),[0,46])
            self.assertEqual(len(lane.frequent(tmp,'test.safetensors',90)),6)
            with self.assertRaises(ValueError):
                lane.frequent(tmp,'unknown',2)

    def test_overlapped_memory_and_disk_edges(self):
        stride = P*16
        items = Rows([1,2,4],(0,700*P),'test',strides=(stride,stride*2))
        job = items.plan('test',0,0,6,stride,None)
        gold = random.Random(832).randbytes(stride*6)
        job.complete(memoryview(gold))
        job = items.plan('test',0,0,6,stride,None)
        transfers = [(job,0,len(gold))]
        windows = [(0,stride+P,0),(3*stride-P,stride+2*P,0),(5*stride-P,stride+P,0)]
        self.assertTrue(disjoint(transfers,windows))
        self.assertFalse(disjoint(transfers,[(0,2*stride,0)]))
        view = memoryview(bytearray(len(gold)))
        with ThreadPoolExecutor(max_workers=2) as pool:
            with overlap(pool,view,transfers,windows) as mid:
                self.assertTrue(mid)
                for a,n,_ in windows:
                    view[a:a+n] = gold[a:a+n]
            # The aligned device I/O can overwrite the outer 4K of each cached run.
            for a,b in [(1,3),(4,5)]:
                view[a*stride:a*stride+P] = bytes(P)
                view[b*stride-P:b*stride] = bytes(P)
            self.assertEqual(job.complete(view,middle=mid),(0,3*stride))
            self.assertEqual(view,gold)
            with overlap(pool,view,transfers,[(0,len(gold),0)]) as mid:
                self.assertFalse(mid)
            with self.assertRaises(OSError),overlap(pool,view,transfers,windows):
                raise OSError("primary failed")
            view[:] = gold
        self.assertEqual(view,gold)

    def test_index_mismatch_and_source_changes(self):
        with TemporaryDirectory() as folder:
            source = Path(folder)/"weights"
            source.write_bytes(random.Random(3).randbytes(37*P))
            side,manifest = lane.paths(folder,source)
            spans = [(P,3*P),(7*P,8*P),(14*P,25*P)]
            data = source.read_bytes()
            want = b''.join(data[a:b] for a,b in spans)
            # Exercise both streaming builders on buffered hosts as well.
            for ranges,expected in ((spans,want),(None,b''.join(data[i:i+P] for i in range(0,len(data),4*P)))):
                handle = BytesIO()
                h=_read_slices(source,handle,4*P,P,lambda:None,ranges)
                self.assertEqual(handle.getvalue(),expected)
                self.assertEqual(h,hashlib.sha256(expected).hexdigest())
            side.write_bytes(want)
            info = dict(version=lane.FORMAT,source=lane.identity(source),replica=lane.identity(side),
                        rows=[1,4,5],sha256=hashlib.sha256(want).hexdigest())
            info["index"] = lane.index_check(info)
            manifest.write_text(json.dumps(info))
            with patch.object(lane,"plan",return_value=spans):
                self.assertEqual(verify(source,folder,rows=True),len(want))
                manifest.write_text(json.dumps(dict(info,rows=[1,4,6])))
                with self.assertRaises(ValueError):
                    lane.descriptor(folder,source)
                manifest.write_text(json.dumps(info))
                source.write_bytes(data+bytes(P))
                with self.assertRaises(ValueError):
                    lane.descriptor(folder,source)
