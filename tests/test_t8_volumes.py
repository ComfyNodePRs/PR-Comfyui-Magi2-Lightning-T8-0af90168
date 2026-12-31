"""Selection follows actual layer formats without sharing process state."""
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from backend import t8_bank_io, t8_mirror, t8_stripe, t8_volumes as v, weights


class TestVolumes(unittest.TestCase):
    def setUp(self):
        self.keys = {k: str(Path.cwd()/p) for k,p in [
            ("native_rows","native cache"), ("fitq_index","模型/fitq.json")]}
        self.env = {v.ENV: json.dumps(self.keys,ensure_ascii=False)}
        self.params = NS(prefetch=True, io_profile="windows_nvme")
        clean = {"MAGI2_T8_"+k:"" for k in v.MANUAL}
        clean[v.ENV] = ""
        env = patch.dict(os.environ,clean)
        env.start()
        self.addCleanup(env.stop)

    def choice(self, fitq=False, banks=False, priority="off", env=None):
        opts = NS(**vars(self.params),int4_priority=priority)
        return v.choose(opts,fitq=fitq,banks=banks,environ=self.env if env is None else env)

    def test_own_lifetime(self):
        before = os.environ.copy()
        a,b,c,d = self.choice(),self.choice(True),self.choice(banks=True),self.choice(banks=True,priority="av_640")
        self.assertEqual([x.mode for x in (a,b,c,d)],["native","fitq","by_layer","mixed"])
        self.env.clear()
        self.assertIsNone(self.choice())
        for plan in (b,d,a,c,b,c):
            self.assertEqual(plan.sources("convrot_w4a4"),
                             (self.keys["native_rows"] if plan in (a,c) else None,None))
            self.assertEqual(plan.sources("fitq2"),
                             (None,self.keys["fitq_index"] if plan in (b,c) else None))
            self.assertEqual(plan.sources("fp8"),(None,None))
        self.assertEqual(os.environ.copy(),before)

    def test_optional(self):
        self.assertIsNone(self.choice(env={}))
        self.params.prefetch=False
        self.assertIsNone(self.choice())
        self.params.prefetch=True
        self.params.io_profile="system"
        self.assertIsNone(self.choice())

    def test_incompatible_or_invalid(self):
        for k in v.MANUAL:
            with self.subTest(k=k),self.assertRaises(ValueError):
                self.choice(env={**self.env,"MAGI2_T8_"+k:"1"})
        for raw in [" ", "{", "[]" , "null", json.dumps({"native_rows":"x"}), "0"*33000,
                    json.dumps(dict(self.keys,extra=2)),json.dumps(dict(self.keys,native_rows=self.keys["fitq_index"]))]:
            with self.subTest(raw=raw[:20]),self.assertRaises(ValueError):
                self.choice(env={v.ENV:raw})
        for key in self.keys:
            for bad in ("x","",None,2,"//host/share/dir",r"\\server\share\other",str(Path.cwd()/".."/"local"),"name\0.json"):
                with self.subTest(key=key,bad=bad),self.assertRaises(ValueError):
                    self.choice(env={v.ENV:json.dumps({**self.keys,key:bad})})

    def test_manual_reader(self):
        with patch.dict(os.environ,MAGI2_T8_STRIPE_DIR="manual"):
            self.assertEqual(v.reader_sources(None,None),("manual",""))
        with patch.dict(os.environ,MAGI2_T8_MIRROR_INDEX="path.json"):
            self.assertEqual(v.reader_sources(NS(),None),("","path.json"))

    def test_auto_reader_invokes_only_the_expected_source(self):
        def enter(plan,fmt):
            reader = object.__new__(weights.BankReader)
            reader._staging = NS(_t8_volumes=plan)
            reader.gate = NS(fmt=fmt)
            reader.pool,reader.stream,reader._packed=object(),None,None
            shard=Mock(spec=weights.WindowsShard)
            reader._fds={"source":shard}
            with patch.object(t8_stripe,"attach")as rows,patch.object(t8_mirror,"attach")as mirror:
                self.assertIs(reader.__enter__(),reader)
                if rows.called:
                    rows.assert_called_once_with(shard,self.keys["native_rows"])
                if mirror.called:
                    args=mirror.call_args.args
                    self.assertIs(args[0],reader._staging)
                    self.assertEqual(list(args[1]),[shard])
                    self.assertEqual(args[2],self.keys["fitq_index"])
                return rows.called,mirror.called
        for plan,rows,mirror in [
                (self.choice(),True,False),(self.choice(True),False,True),
                (self.choice(banks=True),True,True),(self.choice(banks=True,priority="av_640"),False,False)]:
            with self.subTest(plan=plan.mode):
                self.assertEqual(enter(plan,"convrot_w4a4"),(rows,False))
                self.assertEqual(enter(plan,"fitq2"),(False,mirror))
                self.assertEqual(enter(plan,"fp8"),(False,False))

    def test_parallel_reader_keeps_headroom_and_volume_guards(self):
        g=t8_bank_io.G
        banks=[[NS(_file_parts=[1],fmt=fmt,_source_stat=NS(st_dev=d)) for _ in range(2)]
               for d,fmt in enumerate(("convrot_w4a4","fitq2"))]
        opts=NS(iso=1)
        def allow(room=8*g):
            return t8_bank_io.allow(self.params,banks,"cuda",g,opts,room)
        with patch.object(weights,"_host_headroom",return_value=3*g)as ram:
            for plan in [self.choice(),self.choice(True),self.choice(banks=True)]:
                opts._t8_volumes=plan
                self.assertFalse(allow())
            opts._t8_volumes=self.choice(banks=True,priority="av_640")
            self.assertTrue(allow())
            self.assertFalse(allow(6*g-1))
            ram.return_value=2*g-1
            self.assertFalse(allow())
            ram.return_value=3*g
            for bank in banks[0]:bank._source_stat.st_dev=1
            self.assertFalse(allow())
            for bank in banks[0]:bank._source_stat.st_dev=0
            banks[1][0]._file_parts=None
            self.assertFalse(allow())
