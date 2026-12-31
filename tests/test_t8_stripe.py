import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import random
import unittest

from backend import t8_stripe as lane
from tools import stripe_experts

P = lane.PAGE


class Reader:
    def __init__(self, data, failure=False):
        self.data = data
        self.failure = failure

    def read_many(self, view, windows):
        for d,n,p in windows:
            view[d:d+n] = self.data[p:p+n]
            if self.failure:
                view[d:d+n] = bytes(n)
                raise OSError("partial")


class StripeTests(unittest.TestCase):
    def test_both_service_times_are_scoped_to_current_request(self):
        data = os.urandom(P*12)
        replica = lane.Lane(Reader(data[0:P]+data[4*P:5*P]+data[8*P:9*P]),4*P,P)
        first = Reader(data)
        result = bytearray(len(data))
        with ThreadPoolExecutor(max_workers=1) as pool:
            self.assertEqual(replica.read(first,result,[(0,len(data),0)],pool),3*P)
            self.assertEqual(result,data)
            self.assertTrue(all(t >= 0 for t in replica.service_times))
            self.assertEqual(replica.read(first,result,[(P,P,P)],pool),0)
            self.assertEqual(replica.service_times,(0.,0.))

    def test_random_scatter(self):
        rng = random.Random(1820)
        for period, width in [(8*P, P),(12*P,4*P),(8*P,4*P),(16*P,3*P)]:
            for size in [35*P+89,100*P,201*P]:
                source = rng.randbytes(size)
                side = b"".join(source[i:i+width] for i in range(0,size,period))
                self.assertEqual(lane.capacity(size,period,width), len(side)//P*P)
                for _ in range(9):
                    spans = []
                    d = 0
                    for j in range(4):
                        n = rng.randint(1,18)*P
                        offset = rng.randint(0,(size-n)//P)*P
                        spans.append((d,n,offset))
                        d += n + P
                    result = bytearray(d)
                    want = bytearray(d)
                    Reader(source).read_many(want,spans)
                    a,b = lane.partition(spans, period, width)
                    Reader(source).read_many(result,a)
                    Reader(side).read_many(result,b)
                    self.assertEqual(want,result)
                    self.assertEqual(sum(w[1] for w in a+b),sum(w[1] for w in spans))

    def test_secondary_failure_retries_complete_read(self):
        data = os.urandom(P*20)
        replica = lane.Lane(Reader(data,True),4*P,P)
        first = Reader(data)
        result = bytearray(len(data))
        with ThreadPoolExecutor(max_workers=1) as pool:
            moved = replica.read(first,result,[(0,len(data),0)],pool)
        self.assertEqual(moved,0)
        self.assertTrue(replica.failed)
        self.assertEqual(replica.service_times,(0.,0.))
        self.assertEqual(result,data)

    def test_reject_bad_dimensions_and_alignment(self):
        for a,b in [(0,0),(P,P),(2*P,1),('x',P),(-1,-4)]:
            with self.assertRaises(ValueError):
                lane.capacity(10*P,a,b)
        for bad in [[(1,P,P)],[(0,P,0),(P//2,P,0)],[(0,0,0)],[(0,P,-P)]]:
            with self.assertRaises(ValueError):
                lane.partition(bad,2*P,P)

    def test_manifest_and_digest(self):
        with TemporaryDirectory() as folder:
            source = Path(folder)/"weights"
            source.write_bytes(b'0'*P*5)
            output, manifest = lane.paths(folder,source)
            output.write_bytes(b'0'*P*2)
            info = dict(version=lane.FORMAT, source=lane.identity(source),replica=lane.identity(output),
                        period=P*3,width=P,sha256=hashlib.sha256(output.read_bytes()).hexdigest())
            manifest.write_text(json.dumps(info))
            self.assertEqual(stripe_experts.verify(source,folder),2*P)
            info["sha256"] = "0"*64
            manifest.write_text(json.dumps(info))
            with self.assertRaises(ValueError):
                stripe_experts.verify(source,folder)
            source.write_bytes(b'1')
            with self.assertRaises(ValueError):
                lane.descriptor(folder,source)
