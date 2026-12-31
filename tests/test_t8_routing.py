import unittest
from unittest.mock import patch
from dataclasses import replace
import os
from types import SimpleNamespace
import torch
from backend.t8_routing import ExpertBudget, BUDGETS, routing, active, profile
from backend.weights import Swap
from backend.t8_gather import window


class TestRouting(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(15)
        self.ids = torch.rand(185, 128).topk(8,dim=1).indices
        self.w = torch.rand(185,8).square()
        self.w = self.w/self.w.sum(1,keepdim=True)
        self.ctx = SimpleNamespace(perm=torch.arange(len(self.ids)))

    def test_defaults_are_exact(self):
        self.assertEqual(Swap().expert_policy, "full")
        self.assertIsNone(active())
        with profile("full",1,{}) as p:
            self.assertIsNone(p)
            self.assertIsNone(active())
        with self.assertRaises(ValueError):
            Swap(expert_policy="typo")
        for field in ["ram_policy","io_window"]:
            with self.assertRaises(ValueError):
                Swap(**{field:"typo"})
        with self.assertRaises(InterruptedError):
            with routing(self):
                self.assertIs(active(),self)
                raise InterruptedError
        self.assertIsNone(active())

    def test_windows_read_window(self):
        with patch.dict(os.environ,{},clear=True):
            original=Swap(io_profile="windows_nvme")
            self.assertEqual(window(original),"0")
            self.assertEqual(window(original,True),"exact")
            opt=replace(original,io_window="exact")
            self.assertEqual(window(opt),"exact")
            self.assertEqual(window(opt,True),"exact")
            self.assertEqual(window(replace(opt,io_window="wide128")),"128")
            self.assertEqual(window(replace(opt,io_window="wide256")),"256")
            self.assertEqual(window(replace(opt,io_profile="system")),"0")
            self.assertEqual(window(replace(opt,prefetch=False)),"0")
            os.environ["MAGI2_T8_GATHER"]="0"
            self.assertEqual(window(opt),"0")

    def test_policy_preserves_user_swap(self):
        from nodes import MAGI2ExpertPolicy
        node=MAGI2ExpertPolicy()
        target=Swap(io_profile="windows_nvme",ram_cache_gb=5)
        updated,=node.settings(target,"routing_medium","exact","hot_rows")
        self.assertEqual(target.expert_policy,"full")
        self.assertEqual(updated.ram_cache_gb,5)
        self.assertEqual(updated.io_window,"exact")
        self.assertEqual(updated.ram_policy,"hot_rows")
        self.assertEqual(updated.expert_policy,"routing_medium")
        with self.assertRaises(ValueError):
            node.settings(replace(target,prefetch=False),"full","wide128")

    def test_each_head_respects_budget(self):
        for key, (early, late, _) in BUDGETS.items():
            stats = {}
            with profile(key,1,stats) as policy:
                policy.bind(3,self.ctx)
                for i in [0,3]:
                    policy.first=i
                    out,scaled=policy.route(0,128,self.ids,self.w)
                    kept = out!=128
                    self.assertTrue(kept.any(1).all())
                    self.assertTrue(torch.equal(self.ids[kept],out[kept]))
                    self.assertFalse(scaled[~kept].any())
                    self.assertTrue(torch.isfinite(scaled).all())
                    loss = 1. - (self.w.square()*kept).sum(1)/self.w.square().sum(1)
                    self.assertLessEqual(float(loss.mean()),(early if i<2 else late)+1e-6)
            self.assertEqual(stats["expert_heads"],2)
            self.assertLess(stats["active_after"],stats["active_before"])
            self.assertIsNone(active())

    def test_unequal_prompts_do_not_influence_selection(self):
        n=53
        for independent in (False,True):
            # Input is ordered by modality, not by clip.
            lengths=[n,185-n]
            perm=torch.randperm(len(self.ids))
            ctx=SimpleNamespace(perm=perm, attention_regions=((0,n,17,0),(n,185-n,17,0)))
            policy=ExpertBudget("routing_high",2)
            policy.bind(2,ctx)
            ids=self.ids.clone()
            if independent:
                ids[n:] = ids[n:]//4
            got=policy.route(0,128,ids[perm],self.w[perm])
            back=perm.argsort()
            for j,sl in enumerate([slice(None,n),slice(n,None)]):
                one=ExpertBudget("routing_high",1)
                one.bind(2,SimpleNamespace())
                ref=one.route(0,128,ids[sl],self.w[sl])
                for a,b in zip(got,ref):
                    torch.testing.assert_close(a[back][sl],b,rtol=0,atol=0)

    def test_all_clocks_of_same_seed_share_histogram(self):
        ids=self.ids[:160]
        w=self.w[:160]
        perm=torch.randperm(160)
        ctx=SimpleNamespace(perm=perm, segment_rows=40)
        policy=ExpertBudget("routing_high",2)
        policy.bind(2,ctx)
        out=policy.route(0,128,ids[perm],w[perm])
        for j in [0,1]:
            rows=torch.arange(160).view(4,40)[j::2].flatten()
            one=ExpertBudget("routing_high",1)
            one.bind(2,SimpleNamespace())
            ref=one.route(0,128,ids[rows],w[rows])
            for a,b in zip(out,ref):
                torch.testing.assert_close(a[perm.argsort()][rows],b,rtol=0,atol=0)
