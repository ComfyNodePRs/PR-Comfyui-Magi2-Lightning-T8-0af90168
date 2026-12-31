"""Solver choice, ordering and memory estimates must survive filtering and cache hits."""
import os,random,unittest
from dataclasses import replace
from itertools import combinations
from unittest.mock import patch
import torch
from backend.t8_sequence import Shots
from backend.t8_shot_steps import StepPlan
from backend.t8_shot_groups import _place,work
from backend.t8_time import plan as widths


class ShotGroupsTest(unittest.TestCase):
    def setUp(self):
        self.shots=Shots(tuple((torch.zeros(j+1,5120),None)for j in range(3)))

    def test_prefix_passes_independent_of_shot_layout(self):
        from backend.t8_hybrid import check_prefix
        for counts,layout,profiles in (
            ("8,16,25","per_shot","full, time_fidelity, time_feedback"),
            ("8,16,25","per_shot",""),
            ("8,8,8","compare","full,time_fast,time_fidelity"),
            ("16,16,16","compare","full,time_feedback,time_quality"),
            ("25,25","compare","full,time_fidelity"),
        ):
            plan,shots=StepPlan.build(self.shots,counts,layout,shot_profiles=profiles)
            tokens=[1600,719,841]
            tokens=[tokens[i]for i in plan.sources]
            old=plan.dispatch(tokens,"dense")
            for opening in (0,1,2,3,4,6,12,25):
                with self.subTest(counts=counts,profiles=profiles,opening=opening):
                    alt=plan.dispatch(tokens,"dense",opening=opening)
                    alt.validate(shots,max(alt.steps),len(tokens))
                    check_prefix(alt,opening)
                    if not opening:self.assertEqual(old,alt)
                    if not alt.modes:
                        if opening:self.assertFalse(any(alt.delays))
                        continue
                    self.assertEqual(len(old.grouped),len(alt.grouped))
                    self.assertEqual(sum(len(work(old,i)[0])for i in range(len(old.grouped))),
                                     sum(len(work(alt,i)[0])for i in range(len(alt.grouped))))
                    for j,n in enumerate(alt.steps):
                        visits=[(i,row[j])for i,row in enumerate(alt.grouped) if row[j] is not None]
                        self.assertEqual([i<opening for i,_ in visits],[i<opening for i in range(len(visits))])
                        self.assertEqual([k for _,(start,size) in visits for k in range(start,start+size)],list(range(n)))
        late=StepPlan((2,8),(0,1),delays=(2,0))
        with self.assertRaises(ValueError):check_prefix(late,1)

    def test_repeat_counts_require_distinct_effective_solvers(self):
        for numbers,solvers in [('8 8',''),('8 8','time_fidelity'),('8,8','full,full'),
                                ('16,16,16','full,time_fidelity,full'),
                                ('3,3','time_fast,time_feedback'),('5 5','full,time_fidelity')]:
            with self.assertRaises(ValueError):
                StepPlan.build(self.shots,numbers,'compare',shot_profiles=solvers)
        p,_=StepPlan.build(self.shots,'16 16 16','per_shot',shot_profiles='full')
        self.assertFalse(p.shared)

    def test_same_steps_share_exact_anchors(self):
        for n,cost in [(8,11),(16,23),(25,36)]:
            for modes in ('full time_fidelity','time_fidelity full'):
                p,s=StepPlan.build(self.shots,f'{n},{n}','compare',shot_profiles=modes)
                for attention in ('dense','sage_av'):
                    q=p.dispatch((5,5,11,11,9,9),attention)
                    q.validate(s,n,6)
                    r=q.report()
                    self.assertEqual(r['shot_unique_calls'],cost*3)
                    self.assertEqual(r['shared_after_first'],((n+1)//2)*3)
                    self.assertEqual(r['shared_first'],3)
                    self.assertEqual(len(r['shot_clocks']),n)
                    for i in range(n):
                        owners,links=work(q,i)
                        for j,(a,b)in links.items():
                            self.assertEqual(set(q.sources[k]for k in owners[a:b]),{q.sources[j]})
                            self.assertEqual(b-a,q.grouped[i][j][1])
                        for j in (0,2,4):
                            if j in links and j+1 in links:
                                self.assertEqual(links[j][0]==links[j+1][0],i<=(n+1)//2)

    def test_reordered_and_nested_pairs(self):
        p,s=StepPlan.build(self.shots,'16 16 16 8','compare',
            shot_profiles='time_fidelity full time_feedback full')
        p,_,_=p.spatial('256x144,144x256,128x128',256,144)
        sub,items,*_=p.select(s,'9 3 2 1 12 10 11',256,144)
        q=sub.dispatch([15,22,22,22,15,15,15],'dense')
        q.validate(items,16,7)
        ids=q.report()
        self.assertEqual(ids['shot_sources'],[2,0,0,0,2,2,2])
        self.assertEqual(ids['shared_first'],5)
        # Two full/fidelity pairs share calls 2..9 and two feedback
        # alternatives also share 2 and 3 before issuing distinct guesses.
        self.assertEqual(ids['shared_after_first'],20)
        self.assertEqual(ids['shot_unique_calls'],sum(q.steps)-25)

    def test_forecasts_with_same_positions_diverge_after_feedback(self):
        p,s=StepPlan.build(self.shots,'8,8','compare',shot_profiles='time_fast,time_feedback')
        q=p.dispatch((1,)*6,'dense')
        q.validate(s,8,6)
        # Two exact steps and all three proposals of group three match.
        # Its accepted positions differ; no more sharing in group four.
        self.assertEqual(q.report()['shots_computed'],[3,3,9,18])
        self.assertEqual(q.report()['shared_after_first'],12)

    def test_off_and_original_grid(self):
        p,items=StepPlan.build(self.shots,'8,16,25','compare')
        self.assertIs(p.profiles('', 'compare'),p)
        self.assertEqual(p,p.profiles('full','compare'))
        for value in (None,'unknown','full, full','full,','time_fidelity full nope'):
            with self.assertRaises(ValueError):p.profiles(value,'compare')
        p=p.profiles('full,time_fidelity，time_feedback','compare')
        q,sub,*_=p.select(items,'9,2,4',64,64)
        self.assertEqual(q.modes,('time_feedback','time_fidelity','full'))
        self.assertEqual(q.steps,(25,16,8))
        self.assertEqual(q.sources,(2,0,1))
        q=q.dispatch((17,4,11),'dense')
        q.validate(sub,25,3)
        r=q.report()
        self.assertEqual(len(q.grouped),12)
        self.assertEqual(r['shot_forecasts'],[15,4,0])
        self.assertEqual(sum(r['shots_computed']),49)
        full,*_=p.select(items,'4,1',64,64)
        self.assertFalse(full.modes)
        self.assertFalse(full.dispatch((5,4),'dense').grouped)
        short=StepPlan((1,3,4),(0,1,2)).profiles('time_quality','per_shot')
        self.assertFalse(short.dispatch((8,8,8),'dense').grouped)
        bad=list(q.grouped)
        bad[-1]=bad[0]
        with self.assertRaises(ValueError):replace(q,grouped=tuple(bad)).validate(sub,25,3)

    def test_placement_matches_brute_force(self):
        rng=random.Random(322)
        for _ in range(200):
            n=rng.randint(1,9)
            load=[rng.randrange(64)for _ in range(n)]
            demand=[rng.randint(1,30)for _ in range(rng.randrange(n+1))]
            def cost(idx):
                v=load.copy()
                for i,amount in zip(idx,demand):
                    v[i]+=amount
                return sorted(v,reverse=True),idx
            choice=min(combinations(range(n),len(demand)),key=cost)
            self.assertEqual(_place(load,demand),choice)

    @patch.dict(os.environ,MAGI2_T8_STAGGER_SHOTS="1")
    def test_order_and_accounting(self):
        rng=random.Random(3737)
        for _ in range(120):
            n=rng.randrange(2,13)
            steps=tuple(rng.randrange(1,26)for _ in range(n))
            names=tuple(rng.choices(['full','time_feedback','time_quality','time_fast','time_fidelity'],k=n))
            tokens=tuple(rng.randrange(8,1234)for _ in range(n))
            original=StepPlan(steps,tuple(range(n)),modes=names)
            p=original.dispatch(tokens,'dense')
            if not p.grouped:continue
            fixed=original.dispatch(tokens,'sage_av')
            jobs=tuple(widths(m,s,1)for m,s in zip(names,steps))
            self.assertEqual(len(p.grouped),max(map(len,jobs)))
            for j,(n,job) in enumerate(zip(steps,jobs)):
                cells=[row[j]for row in p.grouped if row[j]]
                self.assertEqual(tuple(k for _,k in cells),job)
                self.assertEqual([i for s,k in cells for i in range(s,s+k)],list(range(n)))
                self.assertEqual(cells,[r[j]for r in fixed.grouped[:len(job)]])
            all_rows=[work(p,i)[0]for i in range(len(p.grouped))]
            self.assertEqual(sum(map(len,all_rows)),sum(steps))
            self.assertEqual(p.peak(tokens),(max(sum(tokens[j]for j in ids)for ids in all_rows),max(map(len,all_rows))))
