import unittest

import torch

from backend import t8_time


class ClockBatch(unittest.TestCase):
    def test_feedback_respects_clocks_and_boundary(self):
        torch.manual_seed(381)
        for count,batch in ((1,1),(4,2),(5,2),(8,1),(8,6),(8,12),(10,3),(16,1),(31,2)):
            mode = "time_feedback"
            plan = t8_time.plan(mode,count,batch)
            if (count,batch)==(8,1):
                self.assertEqual(plan,(1,1,3,3))
            self.assertEqual(plan,t8_time.plan("time_fast",count,batch))
            state = (torch.randn(batch,48,2,2,2),torch.randn(batch,3,64))
            frame = torch.randn(48,1,2,2)
            start = tuple(x.clone() for x in state)
            grids = tuple(torch.linspace(1.,0.,count+1).pow(j) for j in (.63,1.19))
            hist = []
            i = 0
            for k in plan:
                seen = []
                class Oracle:
                    @staticmethod
                    def forward_many(_,v,vt,a,at):
                        seen.append(len(v))
                        self.assertTrue(torch.equal(v[:,:,:1],frame.expand(len(v),-1,-1,-1,-1)))
                        self.assertFalse(vt[:,0].any())
                        self.assertTrue(torch.equal(vt[:,1],grids[0][i:i+k].repeat_interleave(batch)))
                        self.assertTrue(torch.equal(at,grids[1][i:i+k].repeat_interleave(batch)))
                        return torch.ones_like(v)*.625,torch.ones_like(a)*-.25
                _,sec,corr = t8_time.MODES[mode]
                t8_time.block(Oracle(),None,state,grids,i,k,hist,frame,secant=sec,correction=corr,feedback=True)
                self.assertEqual(seen,[batch*k])
                i += k
                self.assertEqual(len(hist),min(i,2))
            self.assertEqual(i,count)
            torch.testing.assert_close(state[0][:,:,1:],start[0][:,:,1:]-.625)
            torch.testing.assert_close(state[1],start[1]+.25)
            self.assertTrue(torch.equal(state[0][:,:,:1],frame.expand(batch,-1,-1,-1,-1)))

    def test_late_group_budget(self):
        for n in range(1,81):
            for batch in range(1,13):
                plan = t8_time.plan("time_fidelity", n, batch)
                self.assertEqual(sum(plan), n)
                self.assertLessEqual(max(plan)*batch, 12)
                self.assertEqual(plan[-1], 1)
                self.assertTrue(all(x == 1 for x in plan[:(n+1)//2]))
        self.assertEqual(t8_time.plan("time_fidelity", 8, 1), (1,1,1,1,3,1))

    def test_schedule(self):
        for n in range(1, 81):
            for width in (1, 2, 3):
                groups = t8_time.schedule(n, width)
                self.assertEqual(sum(groups), n)
                self.assertEqual(groups[0], 1)
                self.assertEqual(groups[-1], 1)
                self.assertLessEqual(max(groups), width)
        self.assertEqual(t8_time.schedule(8, 3), (1, 3, 3, 1))

    def test_frame_and_velocity_isolation(self):
        torch.manual_seed(301)
        for batch in (1,3):
            for width in (1,2,3):
                start = (torch.randn(batch,48,3,2,2),torch.randn(batch,4,64))
                frame = torch.randn(48,1,2,2)
                state = tuple(x.clone() for x in start)
                grids = [torch.linspace(1.,0.,9).pow(p) for p in (1.3,.5)]
                calls = []

                class Oracle:
                    @staticmethod
                    def forward_many(_,videos,vt,audios,at):
                        calls.append((vt,at))
                        assert torch.equal(videos[:,:,:1],frame.expand(len(videos),-1,-1,-1,-1))
                        assert not vt[:,0].any()
                        assert videos.shape[0] == audios.shape[0] == at.numel() == len(vt)
                        return (torch.ones_like(videos)*vt[:,1,None,None,None,None],
                                torch.ones_like(audios)*at[:,None,None])
                hist = []
                i = 0
                for size in t8_time.schedule(8,width):
                    t8_time.block(Oracle(),None,state,grids,i,size,hist,frame,secant=(.3,.35))
                    i += size
                self.assertEqual(i,8)
                self.assertEqual(len(hist),2)
                for j in range(2):
                    dt = grids[j][:-1]-grids[j][1:]
                    expected = start[j] - (dt*grids[j][:-1]).sum()
                    if j==0:
                        expected[:,:,:1] = frame
                    torch.testing.assert_close(state[j], expected)
                self.assertTrue(torch.equal(torch.cat([x[0][:,1] for x in calls]),grids[0][:-1].repeat_interleave(batch)))
                self.assertTrue(torch.equal(torch.cat([x[1] for x in calls]),grids[1][:-1].repeat_interleave(batch)))
