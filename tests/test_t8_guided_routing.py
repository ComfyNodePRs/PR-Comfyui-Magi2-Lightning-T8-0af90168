"""Per-clip independence and per-modality decisions for the adaptive router."""
from unittest import TestCase, mock
from types import SimpleNamespace
import torch

from backend import t8_guided_routing as guide
from backend import t8_routing as routing
from backend.weights import Swap


def context(t, sizes):
    return SimpleNamespace(perm=t.argsort(stable=True),sizes=t.bincount(minlength=3).tolist(),
                           attention_regions=[(0,n,0,0) for n in sizes])


class GuidedRouting(TestCase):
    def test_schedules_and_configuration(self):
        self.assertEqual([guide.phase(i,8) for i in range(8)], [0,1,2,2,2,3,3,3])
        self.assertEqual([guide.phase(i,16) for i in (0,1,3,4,9,10,15)], [0,1,1,2,2,3,3])
        for i in (-1,8,17):
            with self.assertRaises(ValueError):
                guide.phase(i,8)
        self.assertEqual(Swap().expert_policy,"full")
        for mode in guide.PLANS:
            self.assertEqual(Swap(expert_policy=mode).expert_policy, mode)
            with self.assertRaises(ValueError):
                guide.GuidedBudget(mode,13)
            with self.assertRaises(ValueError):
                guide.GuidedBudget(mode,1).bind(2,SimpleNamespace(sizes=[1,3],perm=torch.arange(4)))

    def test_strongest_survives_and_never_routes_to_a_new_expert(self):
        torch.manual_seed(5171)
        n=302
        t=torch.randint(0,3,(n,))
        c=context(t,[n])
        ids=torch.rand(n,256).topk(8,-1).indices
        w=torch.rand(n,8).softmax(-1)
        for mode in guide.PLANS:
            metrics = {}
            with mock.patch.dict('os.environ',{'MAGI2_T8_RING_ROWS':'1'}), routing.profile(mode,1,metrics) as obj:
                self.assertIs(routing.active(),obj)
                for step in (0,1,2,5):
                    obj.first=step
                    obj.last_scan=step==5
                    for layer in (2,8,14,20,26,32):
                        obj.bind(layer,c)
                        idx,v=obj.route(0,256,ids,w)
                        kept=idx<256
                        self.assertTrue(kept.any(1).all())
                        self.assertTrue((idx[kept]==ids[kept]).all())
                        self.assertTrue((v[~kept]==0).all())
                        self.assertTrue(torch.isfinite(v).all())
                        self.assertEqual(obj.priority() is None,step==5)
                        remaining=(kept*w.square()).sum(1)/w.square().sum(1)
                        low=remaining<obj.minimum
                        self.assertTrue(kept.gather(1,w.argmax(-1,keepdim=True))[low].all())
            self.assertIsNone(routing.active())
            self.assertEqual(metrics['expert_heads'],24)
            self.assertEqual(metrics['expert_policy'],mode)
            self.assertLess(metrics['active_after'],metrics['active_before'])

    def test_multiclock_ragged_pack_matches_single_clips_exactly(self):
        torch.manual_seed(372)
        clips = [torch.randint(0,3,(65,)),torch.zeros(88,dtype=torch.long),torch.randint(0,3,(57,))]
        lengths = list(map(len,clips))
        clocks = 3
        all_tags = torch.cat(clips).repeat(clocks)
        full = context(all_tags,lengths*clocks)
        ids = torch.rand(len(all_tags),256).topk(8,dim=-1).indices
        w = torch.rand(len(ids),8).pow(3)
        w = 5.16*w/w.sum(-1,keepdim=True)
        for mode in guide.PLANS:
            for step,layer in [(0,2),(1,14),(2,25),(5,36)]:
                def run(ctx,n,p):
                    with routing.profile(mode,n,None) as policy:
                        policy.first=step
                        policy.bind(layer,ctx)
                        idx,val=policy.route(0,256,ids[p][ctx.perm],w[p][ctx.perm])
                    inv = ctx.perm.argsort()
                    return idx[inv],val[inv]
                out=run(full,len(clips),slice(None))
                for k,t in enumerate(clips):
                    j = sum(lengths[:k])
                    pos = torch.arange(len(all_tags)).view(clocks,-1)[:,j:j+len(t)].flatten()
                    small = context(t.repeat(clocks),[len(t)]*clocks)
                    ref = run(small,1,pos)
                    for a,b in zip(out,ref):
                        self.assertTrue(torch.equal(a[pos],b))
