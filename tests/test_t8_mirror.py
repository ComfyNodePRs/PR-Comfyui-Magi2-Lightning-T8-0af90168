"""Optional relief for repeated, verified FITQ reads. No CUDA or large models."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS
import hashlib
import json
import random
import tempfile
import time
import unittest
from unittest.mock import patch

from backend import t8_mirror as m
from tools import verify_fitq_mirror as tool


def fixture(root):
    return dict(version=m.VERSION, primary=str(root/'fast'), replica=str(root/'slow'), files={
        "shard":dict(primary=[7,8,240,30], replica=[8,12,240,30], digest='f'*64)})


class Copies(unittest.TestCase):
    def test_release(self):
        self.assertEqual(set(m.specs()), {f"moe_layer_{n:02d}.safetensors" for n in range(2,38)})

    def test_exact_identity_is_required(self):
        root=Path.cwd()
        data=fixture(root)
        expected={"shard":(240,'f'*64)}
        out=m.parse(data,expected)
        self.assertEqual(out[root/'fast/shard'],(root/'slow/shard',(7,8,240,30),(8,12,240,30)))
        bad=[]
        for field,value in [("digest",'0'*64),("replica",[7,8,240,30]),("primary",[1,2,2,2]),
                            ("primary",[7,8,240,None]),("primary",[7,8,240])]:
            d=deepcopy(data)
            d['files']['shard'][field]=value
            bad.append(d)
        bad.extend([dict(data,files={}),dict(data,primary=data["replica"]),dict(data,primary="relative"),
                    dict(data,version="new"),dict(data,replica="//untrusted/share")])
        for doc in bad:
            with self.subTest(doc=doc),self.assertRaises(ValueError):
                m.parse(doc,expected)

    def test_unavailable_index_is_optional(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/"index.json"
            for text in [None,"{","{}"," "*131073]:
                if text is not None:f.write_text(text,encoding="utf-8")
                ctx=NS(io_profile="windows_nvme")
                with self.assertLogs(m.log,level="WARNING"):
                    m.attach(ctx,[],str(f))
                self.assertIsNone(ctx._t8_fitq_mirror)

    def test_soft_pause_probe_and_failure_separation(self):
        s=m.State(30,True)
        n=192*m.M
        with patch.object(m.time,"perf_counter",return_value=5.)as clock:
            for bad,delay in enumerate([8,45,120,600,600],1):
                count=40*m.M if bad==1 else 8*m.M
                start=clock.return_value
                s.note(n,count,(.025,.21))
                self.assertEqual(s.cool,start+delay)
                clock.return_value=start+delay-.01
                self.assertEqual(s.goal(n),0)
                clock.return_value+=1
                self.assertEqual(s.goal(n),8*m.M)
            s.note(n,8*m.M,(.032,.003))
            self.assertGreater(s.goal(n),8*m.M)
            for _ in range(127):
                s.note(n,40*m.M,(.032,.01))
            self.assertEqual(s.slow_streak,0)
            self.assertEqual(s.stats()["recovered"],1)
            self.assertEqual(s.stats()["slow"],5)
            self.assertEqual(s.stats()["skipped"],5)
            s.note(n,0,(0.,0.))
            self.assertEqual(s.cool,clock.return_value+600)
            self.assertEqual(s.stats()["failures"],1)

    def test_adaptation_and_cooldown(self):
        s=m.State(30,True)
        s.note(96*m.M,32*m.M,(.1,.01))
        self.assertGreater(s.share,.30)
        s.note(96*m.M,32*m.M,(.016,.53))
        self.assertEqual(s.goal(60*m.M),0)
        self.assertEqual(s.skips,1)
        s.cool=time.perf_counter()-1
        self.assertEqual(s.goal(60*m.M),8*m.M)
        s.note(60*m.M,8*m.M,(.02,.004))
        self.assertEqual(s.cool,0)
        self.assertEqual(s.goal(64*1024),0)
        self.assertLessEqual(s.goal(960*m.M),64*m.M)
        for size in [4,51,True,30.0]:
            with self.assertRaises(ValueError):
                m.State(size,True)

    def test_partition(self):
        rng=random.Random(1981)
        for _ in range(100):
            d=0
            spans=[]
            for i in range(rng.randrange(1,20)):
                n=m.PAGE*rng.randint(1,33)
                spans.append((d,n,m.PAGE*rng.randint(0,900)))
                d+=n+rng.randint(0,1)*m.PAGE
            goal=m.PAGE*rng.randrange(0,2+d//m.PAGE)
            main,side=m.partition(spans,goal)
            def cells(data):
                return [(p+i,s+i)for p,l,s in data for i in range(0,l,m.PAGE)]
            self.assertEqual(cells(spans),cells(side+main))
            self.assertEqual(sum(q[1]for q in side),min(goal,sum(q[1]for q in spans)))
        for bad in [[(0,0,0)],[(4,4096,0)],[(4096,8192,0),(8192,12288,0)],[(0,4096,-4096)]]:
            with self.assertRaises(ValueError):
                m.partition(bad,4096)

    def test_failing_replica_cannot_poison_a_primary_read(self):
        class Reader:
            def __init__(self,fail=False):
                self.fail=fail
            def read_many(self,buf,spans):
                for d,n,pos in spans:
                    buf[d:d+n]=bytes([78 if self.fail else 86])*n
                    if self.fail:raise OSError('injected read failure')
        with ThreadPoolExecutor(1)as pool:
            buf=bytearray(18*m.M)
            reads=[(0,9*m.M,4096),(9*m.M,9*m.M,8192)]
            for issue in [False,True]:
                s=m.State(30)
                a=m.Mirror(Reader(issue),s)
                total=a.read(Reader(),buf,reads,pool)
                self.assertEqual(total==0,issue)
                self.assertEqual(bool(s.cool),issue)
                self.assertEqual(buf,bytes([86])*len(buf))

    def test_cli_does_not_overwrite_existing_files(self):
        with tempfile.TemporaryDirectory()as tmp:
            root=Path(tmp)
            f=root/'index.json'
            doc=fixture(root)
            tool.save(f,doc)
            with self.assertRaises(FileExistsError):
                tool.save(f,{})
            self.assertEqual(json.loads(f.read_bytes()),doc)
            self.assertEqual(tool.sha256(f),hashlib.sha256(f.read_bytes()).hexdigest())
            with self.assertRaises(ValueError):
                tool.compare(root,root,{})


if __name__=="__main__":
    unittest.main()
