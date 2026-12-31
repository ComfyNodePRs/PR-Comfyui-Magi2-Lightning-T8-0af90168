# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
import torch
import nodes
from backend import memory, t8_fitq_auto as auto, t8_fitq_residency as res
from backend.weights import Swap

G=auto.GIB

def options():
    return replace(memory.requested_limits(ram=-1,vram=0),ram_policy="fitq_stream",
                   io_profile="windows_nvme",fitq_residency="auto",projection_policy="per_clip")

def cache(gib):
    return NS(remaining=int(gib*G),frozen=False,device=torch.device("cuda"),
              row_layers={},direct_cache=True,ram_used=0)

class AutomaticFITQ(TestCase):
    def setUp(self):
        p=patch.dict("os.environ",{"MAGI2_T8_HOT_ROWS":"1","MAGI2_T8_GATHER":"1","MAGI2_T8_PACK_DIR":""})
        p.start()
        self.addCleanup(p.stop)

    def test_policy_is_explicit(self):
        policy=nodes.NODE_CLASS_MAPPINGS["T8MAGI2ExpertPolicy"]()
        self.assertIn("fitq_auto",policy.INPUT_TYPES()["required"]["ram_policy"][0])
        for value in (0,4,16,24,512):
            base=Swap(io_profile="windows_nvme",ram_cache_gb=value,vram_cache_gb=0)
            result,=policy.settings(base,ram_policy="fitq_auto")
            self.assertEqual(result,replace(base,ram_policy="fitq_stream",fitq_residency="auto"))
            self.assertEqual(policy.settings(base)[0],base)
        self.assertEqual(options().ram_cache_gb,512)
        with self.assertRaisesRegex(ValueError,"windows_nvme"):
            policy.settings(Swap(prefetch=False),ram_policy="fitq_auto")

    def test_host_budget_scales_with_live_ram_and_respects_positive_caps(self):
        opts=options()
        for free,expected in [(6,0),(16,4),(18,6),(22,10),(32,17),(38,23),(64,49),(96,81),(112,95.125)]:
            with patch.object(memory.os,"name","nt"),patch("backend.t8_io.windows_overlapped",return_value=True):
                safe=memory.fit_limits(opts,41693,free,10.5)
                self.assertEqual(safe.ram_cache_gb,expected,free)
                self.assertEqual(safe.vram_cache_gb,0)
                for cap in (0,4,16,24):
                    choice=memory.fit_limits(replace(opts,ram_cache_gb=cap),81658,free,10.5)
                    self.assertEqual(choice.ram_cache_gb,min(cap,expected))
            self.assertEqual(auto.budget(int(expected*G),free*G),int(expected*G))

    def test_second_snapshot_lowers_budget_when_another_task_starts(self):
        c=cache(28)
        with patch("backend.weights._available_ram",return_value=18*G):
            with res.core_budget(c,options()):
                self.assertEqual(c.remaining,6*G)
        data=res.report(c)
        self.assertEqual(data['fitq_residency_active'],'off')
        self.assertEqual(data['fitq_auto_planned_bytes'],28*G)
        self.assertEqual(data['fitq_auto_limit_bytes'],6*G)
        self.assertEqual(c.remaining,6*G)
        self.assertEqual(auto.budget(0,120*G),0)
        self.assertEqual(auto.budget(8*G,2*G),0)

    def test_seven_gib_boundary_and_primary_split(self):
        for g in (7,8,16,24,48):
            c=cache(g)
            with patch("backend.weights._available_ram",return_value=70*G):
                with res.core_budget(c,options()):
                    self.assertEqual(c.remaining,4*G)
            self.assertEqual(c.remaining,g*G)
            self.assertEqual(c.fitq_row_holdback,(g-4)*G)
            self.assertEqual(c.fitq_resident_policy,"heads")

    def test_frozen_host_only_sheds_enough_rows_under_pressure(self):
        c=cache(24)
        with patch("backend.weights._available_ram",return_value=45*G):
            auto.admit(c)
        c.ram_used=18*G
        c.row_layers={i:NS(size=G,rotation=None,device_rows=None)for i in range(12)}
        with patch("backend.weights._available_ram",return_value=7*G):
            self.assertEqual(auto.trim(c,None),0)
            c.frozen=True
            self.assertEqual(auto.trim(c,NS(pending_fills=NS(pending=[[1],[]]))),0)
            self.assertEqual(auto.trim(c,None),3*G)
            self.assertEqual(list(c.row_layers),list(range(9)))
            self.assertEqual(c.ram_used,15*G)
            self.assertEqual(c.fitq_auto_info['fitq_auto_released_layers'],3)
            self.assertEqual(c.fitq_auto_info['fitq_auto_released_bytes'],3*G)
        with patch("backend.weights._available_ram",return_value=8*G):
            self.assertEqual(auto.trim(c,None),0)
        c.row_layers[8].rotation=object()
        c.row_layers[7].device_rows=object()
        with patch("backend.weights._available_ram",return_value=6*G):
            self.assertEqual(auto.trim(c,None),4*G)
        self.assertEqual(list(c.row_layers),[0,1,2,7,8])

    def test_existing_manual_policies_and_unsupported_cache_are_untouched(self):
        with patch("backend.weights._available_ram",side_effect=AssertionError):
            self.assertEqual(auto.trim(None,None),0)
            for mode in ("heads","frequency","off"):
                c=cache(24)
                with res.core_budget(c,replace(options(),fitq_residency=mode)):
                    self.assertFalse(hasattr(c,"fitq_auto_info"))
            c=cache(24)
            c.direct_cache=False
            with res.core_budget(c,options()):
                self.assertEqual(c.remaining,24*G)
