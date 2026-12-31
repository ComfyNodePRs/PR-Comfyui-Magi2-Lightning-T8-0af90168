"""Test independently shifted grids and shrink/expand without loading MAGI-2."""
import unittest
from unittest.mock import patch
import torch
import os
import random
from backend.t8_dispatch import offsets

from backend.t8_sequence import Shots
from backend.t8_shot_steps import StepPlan, ShotEuler, counts


class Probe:
    def __init__(self):
        self.binds=[]
        self.timings=[]

    def bind_sequence(self, group, n):
        self.binds.append(tuple(group.clips))
        self.current=group
        assert len(group.clips)==n


class Group:
    def __init__(self, clips):
        self.clips=tuple(clips)

    def forward_many(self, model, video, video_t, audio, audio_t):
        assert self is model.current
        assert len(video)==len(audio)==len(video_t)==len(audio_t)==len(self.clips)
        model.timings.append((self.clips,video_t.clone(),audio_t.clone()))
        # Smooth, nonlinear and dependent on both clocks and the prompt.
        z=torch.tensor(self.clips,dtype=torch.float32)
        return (.25*video.sin()+video_t[:,None,:,None,None]+z[:,None,None,None,None]*.05,
                .4*audio.cos()+audio_t[:,None,None]+z[:,None,None]*.13)


class MixedGridTests(unittest.TestCase):
    def test_per_prompt_spatial_overrides(self):
        from dataclasses import replace
        p,group=StepPlan.build(self.group(3),"16,8,25","compare")
        for text in ("", "  ", " - , - , - ", "256×144, -, 256x144"):
            self.assertEqual(p.spatial(text,256,144),(p,256,144))
        self.assertEqual(p.spatial("64 x 48，64X48,64×48",256,144),(p,64,48))
        r,w,h=p.spatial("208x128, -, 144×144",256,144)
        self.assertEqual((w,h),(256,144))
        self.assertEqual(r.sizes,((208,128),)*3+((256,144),)*3+((144,144),)*3)
        r.validate(group,25,9)
        for bad in (None,"128x80","-,-","80×32,,80×32","-,-,256x145","-,-,-,-",
                    "16x32,-,-","80x0,-,-","2080x32,-,-","-,-,320x500","-,-,48X48x48"):
            with self.assertRaises(ValueError):p.spatial(bad,256,144)
        for sizes in [r.sizes[1:],((32,32),)+r.sizes[1:],((64,31),)*9,('64x64',)*9]:
            with self.assertRaises(ValueError):replace(p,sizes=sizes).validate(group,25,9)

    def group(self,n):
        return Shots(tuple((torch.randn(i+3,5120),None)for i in range(n)))

    def test_parse(self):
        for v in ('8, 16, 25','8，16 25',' 8   16\n25','8 ,16，25  '):
            self.assertEqual(counts(v),(8,16,25))
        for v in ('','25','8 26','0 8','-1,8','8,','8.x 16','8,,16','8 3.1','8 '*13,2,None):
            with self.subTest(value=v),self.assertRaises(ValueError):
                counts(v)

    def test_pick_keeps_original_sources(self):
        shots=self.group(3)
        for layout in ("per_shot","compare"):
            p,group=StepPlan.build(shots,"8 16 25",layout)
            p,w,h=p.spatial("128x64, -, 64x80",64,64)
            slots=(3,1)if layout=="per_shot"else(8,1,9,4)
            q,chosen,sw,sh=p.select(group,"， ".join(map(str,slots)),w,h)
            self.assertEqual(q.seeds(2**64-1),[p.seeds(2**64-1)[i-1]for i in slots])
            self.assertEqual(q.report()["selected_outputs"],list(slots))
            self.assertEqual(q.sizes,tuple(p.sizes[i-1]for i in slots))
            self.assertEqual(q.steps,tuple(p.steps[i-1]for i in slots))
            q.validate(chosen,max(q.steps),len(slots))
            for i,item in zip(slots,chosen.items):self.assertIs(item,group.items[i-1])
            r,solo,x,y=p.select(group,str(len(p.steps)),w,h)
            r.validate(solo,25,1)
            self.assertEqual((x,y),(64,80))
            self.assertEqual((r.sizes,r.seeds(40)),((),[42]))
            self.assertEqual(r.dispatch([334],"dense").peak([334]),(334,1))
            self.assertIs(solo.items[0],shots.items[2])
            for bad in ("0","3,3","13","1 .. 2","1,","1,,2","-1",3,None):
                with self.subTest(bad=bad),self.assertRaises(ValueError):p.select(group,bad,w,h)

    def test_expansion(self):
        for n in range(1,5):
            group=self.group(n)
            p,e=StepPlan.build(group,'8 16 25','compare')
            p.validate(e,25,n*3)
            self.assertEqual(p.seeds(40),[40+j for j in range(n) for _ in range(3)])
            for j,item in enumerate(e.items):self.assertIs(item,group.items[j//3])
            self.assertEqual(p.report()['shared_first'],2*n)
            self.assertEqual(p.report()['shot_intervals'],49*n)
            self.assertEqual(p.report()['shots_computed'],[n]+[3*n]*7+[2*n]*8+[n]*9)
        for n,v,how in ((5,'8 16 25','compare'),(1,'8 16','per_shot'),(2,'8 8','compare'),
                        (3,'8 16','per_shot'),(2,'8 16','invalid')):
            with self.assertRaises(ValueError):StepPlan.build(self.group(n),v,how)

    def test_restart_and_first_lock(self):
        torch.manual_seed(82)
        for layout,n,steps in [('per_shot',3,'8, 16, 25'), ('per_shot',4,'25 1 4 12'),
                                ('compare',3,'8 16 25'),('compare',2,'16 8 25'),
                                ('per_shot',4,'8 8 8 8'),('compare',1,'1 25')]:
            for lock in (False,True):
                for stagger in (False,True):
                    with self.subTest(layout=layout,steps=steps,n=n,lock=lock,stagger=stagger):
                        self.trial(layout,n,steps,lock,stagger)

    def trial(self,layout,n,steps,lock,stagger):
        p,shots=StepPlan.build(self.group(n),steps,layout)
        if stagger:
            with patch.dict(os.environ,MAGI2_T8_STAGGER_SHOTS='1'):
                p=p.dispatch(shots.tokens(40),'dense')
        p.validate(shots,max(p.steps),len(p.steps))
        ids=list(p.sources)
        x=torch.randn(n,3,7,3,4)[ids]
        a=torch.randn(n,11,5)[ids]
        first=torch.rand(3,1,3,4)if lock else None
        v,u=x.clone(),a.clone()
        # A global anchor is a condition even while a shot waits to start.
        if lock:v[:, :, :1]=first
        model=Probe()
        with patch("backend.t8_shot_steps.ClipGroup",Group):
            runner=ShotEuler(p,Group(p.sources),7,3)
            with self.assertRaises(ValueError):runner.advance(1, model,x,a,first)
            for i in range(max(p.steps)):
                active,asked=runner.advance(i,model,x,a,first)
                self.assertEqual((active,asked),(p.report()['shots_active'][i],p.report()['shots_computed'][i]))
                for j,(s,k) in enumerate(zip(p.sources,p.steps)):
                    time=i-(p.delays[j] if p.delays else 0)
                    if layout=='compare':
                        if i==0:time=0
                        elif time<1:continue
                    if time<0 or time>=k:continue
                    q=torch.linspace(1.,0.,k+1)
                    grid=7*q/(1+6*q);sound=3*q/(1+2*q)
                    t=grid[time].repeat(7)
                    if lock:
                        t[0]=0.
                        v[j,:,:1]=first
                    dv=.25*v[j].sin()+t[None,:,None,None]+torch.tensor(float(s))*.05
                    du=.4*u[j].cos()+sound[time]+torch.tensor(float(s))*.13
                    v[j]-=dv*(grid[time]-grid[time+1])
                    u[j]-=du*(sound[time]-sound[time+1])
                    if lock:v[j,:,:1]=first
                # Includes every completed clip even after its last interval.
                torch.testing.assert_close(x,v,rtol=0,atol=0)
                torch.testing.assert_close(a,u,rtol=0,atol=0)
            self.assertEqual(len(model.timings),max(p.steps))
            self.assertEqual(sum(len(r[0])for r in model.timings),sum(p.steps)-len(ids)+n)
            with self.assertRaises(ValueError):runner.advance(max(p.steps),model,x,a,first)

    @patch.dict(os.environ,MAGI2_T8_STAGGER_SHOTS='1')
    def test_bound_and_timeline(self):
        p,_=StepPlan.build(self.group(3),'8,16,25','compare')
        tokens=sum(([k]*3 for k in (1165,1166,1154)),[])
        d=p.dispatch(tokens,'dense')
        self.assertEqual(p.peak(tokens),(10455,9))
        self.assertEqual(d.peak(tokens),(6970,6))
        self.assertEqual(d.delays,(15,0,0)*3)
        self.assertEqual(d.report()['shots_computed'],[3]+[6]*22+[3]*2)
        for attn in ['sage_av','sol_fast','sage_fine']:
            self.assertEqual(d.dispatch(tokens,attn),p)
        with patch.dict(os.environ,MAGI2_T8_STAGGER_SHOTS='0'):
            self.assertEqual(d.dispatch(tokens,'dense'),p)
        r,_=StepPlan.build(self.group(3),'8,16,25','per_shot')
        self.assertEqual(r.dispatch(tokens[::3],'dense').peak(tokens[::3]),(2320,2))

    @patch.dict(os.environ,MAGI2_T8_STAGGER_SHOTS='1')
    def test_small_exact_lane_partition(self):
        # Brute-force assignment independent of the subset recurrence.
        def best(j,groups):
            if j==len(steps):
                return sum(max(cost[k]for k in row)for row in groups),len(groups)
            values=[best(j+1,[*groups,[j]])]
            for idx,row in enumerate(groups):
                if sum(steps[k]for k in row)+steps[j]<=max(steps):
                    values.append(best(j+1,[*groups[:idx],[*row,j],*groups[idx+1:]]))
            return min(values)
        gen=random.Random(4104)
        for _ in range(120):
            n=gen.randint(2,7)
            steps=[gen.randint(1,25) for j in range(n)]
            cost=[gen.randint(15,400) for j in range(n)]
            starts=offsets(steps,cost,False)
            expected=best(0,[])
            for tick in range(max(steps)):
                running=[j for j in range(n)if starts[j]<=tick<starts[j]+steps[j]]
                self.assertTrue(running)
                self.assertLessEqual(sum(cost[j]for j in running),expected[0])
                self.assertLessEqual(len(running),expected[1])
            self.assertEqual(starts.count(0),expected[1])
            self.assertTrue(all(0<=x<=max(steps)-k for x,k in zip(starts,steps)))
        with self.assertRaises(ValueError):offsets([1,2],[1,0],False)
