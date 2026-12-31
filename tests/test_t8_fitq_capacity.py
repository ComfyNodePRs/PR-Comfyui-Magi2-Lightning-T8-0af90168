# SPDX-License-Identifier: Apache-2.0
from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from random import Random
import json

from backend import t8_fitq_capacity as cap, t8_fitq as ft, t8_fitq_residency as res
from backend.weights import Swap
import torch


class CapacityTests(TestCase):
    def test_realistic_sizes_and_complete_coverage(self):
        g=cap.GIB
        banks={str(i):n*g//8 for i,n in enumerate([15]*31+[13]*3+[14,16])}
        self.assertEqual(sum(banks.values()),66.75*g)
        self.assertEqual(cap.apportion(sum(banks.values()),banks),banks)
        self.assertEqual(cap.apportion(85*g,banks),banks)
        self.assertEqual(sum(cap.apportion(65*g,banks).values()),65*g)
        self.assertEqual(cap.apportion(0,banks),dict.fromkeys(banks,0))

    def test_apportion_rejects_bad_data_and_never_exceeds_total(self):
        for pair in ((-1,{"k":1}),(5,{"k":0}),(3,{})):
            with self.assertRaises(ValueError):cap.apportion(*pair)
        rng=Random(913)
        for _ in range(200):
            banks={str(i):rng.randrange(1,1<<33) for i in range(rng.randrange(1,37))}
            total=rng.randrange(0,2*sum(banks.values()))
            plan=cap.apportion(total,banks)
            self.assertEqual(len(plan),len(banks))
            self.assertTrue(all(0<=v<=banks[k]for k,v in plan.items()))
            self.assertEqual(sum(plan.values()),min(total,sum(banks.values())))

    def test_fallback_missing_or_partial_bank_layout(self):
        with TemporaryDirectory()as name:
            root=Path(name)
            self.assertIsNone(cap.bank_sizes(root/"core.safetensors"))
            file=root/'moe_layer_02.safetensors'
            data=json.dumps({"k":{"data_offsets":[0,1]}}).encode()
            file.write_bytes(len(data).to_bytes(8,"little")+data+b"0")
            self.assertIsNone(cap.bank_sizes(root/"core.safetensors"))
        self.assertIsNone(cap.bank_sizes(None))
        with patch.object(cap,"bank_sizes",side_effect=AssertionError):
            self.assertEqual(cap.cap_holdback(None,"n/a",16*cap.GIB),16*cap.GIB)

    def test_surplus_goes_to_core_with_independent_vram_for_scales(self):
        g=cap.GIB
        sizes={str(i):n*g//8 for i,n in enumerate([15]*31+[13]*3+[14,16])}
        opts=Swap(io_profile="windows_nvme",ram_policy="fitq_stream",fitq_residency="heads")
        with patch.dict("os.environ",{"MAGI2_T8_HOT_ROWS":"1","MAGI2_T8_GATHER":"1","MAGI2_T8_PACK_DIR":""}):
            for vram,scales in ((0,cap.SCALES),(3*g,0)):
                c=SimpleNamespace(device=torch.device("cuda"),remaining=96*g,direct_cache=True,
                                  row_layers={},frozen=False,vram_remaining=vram)
                with patch.object(cap,"bank_sizes",return_value=sizes):
                    with res.core_budget(c,opts,"core.safetensors"):
                        self.assertEqual(c.remaining,96*g-sum(sizes.values())-scales)
                        c.remaining=0
                self.assertEqual(c.remaining,sum(sizes.values())+scales)
                ft.plan_rows(c,scales,opts)
                self.assertTrue(c.fitq_core_sealed)
                self.assertEqual(c.fitq_row_plan,sizes)
                self.assertLessEqual(sum(c.fitq_row_plan.values())+scales,c.remaining)
