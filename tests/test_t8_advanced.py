"""Offline protocol tests. Runtime host validation separately calls ComfyUI itself."""
import os
import sys
import unittest
from types import SimpleNamespace

import torch

from backend import t8_advanced as adv
from backend.sampler import _noise


class Nested:
    is_nested = True

    def __init__(self, items):
        self.tensors = list(items)

    def unbind(self):
        return tuple(self.tensors)

    def to(self, *args, **kwargs):
        obj = self._copy()
        obj.tensors = [x.to(*args,**kwargs) for x in obj.tensors]
        return obj


def euler(model,x,sigmas,disable=None):
    assert len(sigmas)==2 and disable
    y = model(x,x.new_ones(len(x))*sigmas[0])
    return x+(x-y)/sigmas[0]*(sigmas[1]-sigmas[0])


class AdvancedTests(unittest.TestCase):
    def setUp(self):
        self.layout=adv.Layout(64,48,.4,12.5)
        for key,stub in {
            "comfy.nested_tensor":SimpleNamespace(NestedTensor=Nested),
            "comfy.k_diffusion.sampling":SimpleNamespace(sample_euler=euler)}.items():
            # Keep unrelated lazy imports (especially torch's operator
            # libraries) intact when restoring these two optional host modules.
            if key in sys.modules:
                self.addCleanup(sys.modules.__setitem__,key,sys.modules[key])
            else:
                self.addCleanup(sys.modules.pop,key,None)
            sys.modules[key]=stub
        self.latent=self.layout.empty()
        self.sampler=SimpleNamespace(sampler_function=euler)
        self.noise=adv.SeparateNoise(42).generate_noise(self.latent)

    def test_variable_step_adams_bashforth(self):
        # An affine derivative has an exact trapezoid integral on any
        # interior interval if the step ratio is not clipped.
        t=torch.tensor([1.,.8,.55,.45,0.],dtype=torch.float64)
        y=t.float()*3.+.7
        for i in [1,2]:
            value=adv.ab2_velocity(y[i],y[i-1],t,i,1.5)
            torch.testing.assert_close(value,(y[i]+y[i+1])*.5)
        self.assertEqual(float(adv.ab2_velocity(y[0],None,t,0,1.)),float(y[0]))
        self.assertEqual(float(adv.ab2_velocity(y[3],None,t,3,1.)),float(y[3]))
        torch.testing.assert_close(adv.ab2_velocity(y[1],y[0],t,1,.3),y[1]+.15*(y[1]-y[0]))
        with self.assertRaises(ValueError):adv.ab2_velocity(y[1],None,t,1,1.)

    def test_bound_guider_and_schedule(self):
        g=adv.JointGuider(None,None,None,self.layout,None,None,None)
        x=torch.linspace(1.,0.,11)
        alt,s=g.reschedule(x,1.25,0.,1.2)
        self.assertIsNone(g.paired)
        self.assertIsNot(g,alt)
        torch.testing.assert_close(s,x**1.25)
        self.assertEqual(alt.paired.positions,tuple(s.tolist()))
        with self.assertRaises(ValueError):alt.reschedule(s,1.,0.,0.)
        with self.assertRaises(ValueError):
            adv.JointRun(self.layout,self.noise,self.latent['samples'],self.sampler,x,None,alt.paired)
        for params in [(float('nan'),0.,1.),(1.,-1.,0.),(1.,0.,1.55),(.1,0.,0.)]:
            with self.assertRaises(ValueError):adv.PairedSchedule.make(x,*params)
        _,sub=adv.PairedSchedule.make(x[2:],1.25)
        self.assertEqual(sub[0].item(),x[2].item())
        self.assertEqual(sub[-1].item(),0.)
        self.assertTrue((sub[:-1]>sub[1:]).all())

    def test_independent_paired_updates(self):
        for steps in (1,2,3,8,10):
            for vcap,acap in [(0.,0.),(0.,1.2),(.3,1.2)]:
                policy,x=adv.PairedSchedule.make(torch.linspace(1.,0.,steps+1),1.25,vcap,acap)
                u=adv.JointRun(self.layout,self.noise,self.latent["samples"],self.sampler,x,None,policy)
                t=tuple(k*x/(1+(k-1)*x) for k in (7.,3.))
                vals=u.begin(*t,'cpu')
                target=[x.clone()for x in vals]
                for i in range(steps):
                    velocity=[torch.full_like(z,float((m+1)*i*i+1))for m,z in enumerate(vals)]
                    u.advance(i,*vals,*velocity,*t,None)
                    for m,y in enumerate(velocity):
                        dt=t[m][i]-t[m][i+1]
                        if 0<i<steps-1:
                            h=t[m][i-1]-t[m][i]
                            slope=min(float(dt)/float(h),(vcap,acap)[m])
                            y=y+.5*slope*(m+1)*(2*i-1)
                        target[m].sub_(dt*y)
                for a,b in zip(target,vals):
                    torch.testing.assert_close(a,b,rtol=1.e-6,atol=1.e-6)
                self.assertEqual(u.previous,(None,None))

    def test_noise_streams_and_joint_shape(self):
        for seed in (0,42,2**64-1):
            v,a=self.layout.parts(adv.SeparateNoise(seed).generate_noise(self.latent))
            self.assertEqual(v.shape,(1,48,2,3,4))
            self.assertEqual(a.shape,(1,64,18))
            torch.testing.assert_close(v[0],_noise((48,2,3,4),seed,"base_video","cpu"),atol=0.,rtol=0.)
            torch.testing.assert_close(a[0].T,_noise((18,64),seed,"base_audio","cpu"),atol=0.,rtol=0.)
        for x in (-1,2**64,True,.5):
            with self.assertRaises(ValueError):adv.SeparateNoise(x)

    def test_clock_edges_and_invalid_input(self):
        sched=adv.JointClock()
        self.assertEqual(sched.percent_to_sigma(1.),0.)
        self.assertEqual(len(sched.sigmas),1000)
        for size in (2,4,9,17,101):
            t=torch.linspace(1.,0.,size)
            q=adv.clock(t)
            self.assertTrue(torch.equal(q,t) and q.data_ptr()!=t.data_ptr())
        for t in (None,[1,0],torch.ones(4,1),torch.tensor([1,0]),torch.ones(1),
                  torch.tensor([2.,0.]),torch.tensor([1.,.1]),torch.tensor([1.,1.,0.]),
                  torch.tensor([1.,float('nan'),0.]),torch.linspace(1.,0.,102)):
            with self.assertRaises(ValueError):adv.clock(t)
        with self.assertRaises(ValueError):adv.layout_of({})
        with self.assertRaises(TypeError):self.layout.parts(torch.zeros(3))
        with self.assertRaises(ValueError):self.layout.parts(Nested([torch.zeros(3)]))
        with self.assertRaises(ValueError):adv.Layout(65,64,1.,25.).empty()
        with self.assertRaises(ValueError):adv.select_euler(SimpleNamespace(sampler_function=lambda x:x))
        with self.assertRaises(ValueError):adv.select_euler(SimpleNamespace(sampler_function=euler,extra_options={"s_churn":1.}))

    def test_initial_state_and_callback(self):
        latent=self.latent["samples"]
        for x in latent.unbind():x.fill_(2.)
        cb=[]
        run=adv.JointRun(self.layout,self.noise,latent,self.sampler,torch.tensor([.75,0.]),lambda *a:cb.append(a))
        vt,at=torch.tensor([.875,0.]),torch.tensor([.5,0.])
        v,a=run.begin(vt,at,"cpu")
        x,y=self.noise.unbind()
        torch.testing.assert_close(v,.875*x+.25)
        torch.testing.assert_close(a,.5*y.transpose(1,2)+1.)
        ref=[v.clone(),a.clone()]
        frame=torch.randn_like(v[0,:,:1])
        run.advance(0,v,a,torch.ones_like(v),torch.ones_like(a),vt,at,frame)
        self.assertEqual([cb[0][0],cb[0][-1]],[0,1])
        torch.testing.assert_close(cb[0][1].unbind()[0][0,:,:1],frame)
        torch.testing.assert_close(v,ref[0]-.875)
        torch.testing.assert_close(a,ref[1]-.5)
        self.assertTrue(all(torch.all(x==2.) for x in latent.unbind()))
        with self.assertRaises(ValueError):run.begin(torch.ones(2),at,'cpu')

    def test_result_and_callback_ports(self):
        v,a=self.noise.unbind()
        pair=adv._result(v[0],a[0].T,'{"done":1}').to('cpu')
        values,report=adv.unpack(dict(self.latent,samples=pair),'stats')
        self.assertEqual(report,'{"done":1}')
        self.assertEqual(values[2:],(12.5,'stats'))
        torch.testing.assert_close(values[0],v[0])
        torch.testing.assert_close(values[1],a[0].T)
        self.assertIn("第一个",adv.unpack(self.latent,"stats")[1])

    def check_steps(self, device):
        for dtype in [torch.float32,torch.bfloat16,torch.float16]:
            velocity=torch.randn(1,48,4,8,3,device=device).to(dtype)
            for shift in [1.,3.,7.]:
                base=torch.linspace(1.,0.,9)
                q=shift*base/(1+(shift-1)*base)
                for i in range(8):
                    result=adv.increment(euler,velocity,q[i:i+2])
                    exact=velocity*(q[i+1]-q[i]).to(device)
                    torch.testing.assert_close(result,exact,rtol=0.,atol=0.)

    def test_euler_rounding_cpu(self):
        self.check_steps("cpu")

    def test_bound_long_ragged_displacements(self):
        from unittest.mock import patch
        velocity=torch.randn(1,4,19,13,11).transpose(1,2)
        sigmas=torch.tensor([.73,.45])
        calls=[]
        def limited(f,x,pair,**kw):
            calls.append(x.numel())
            return euler(f,x,pair,**kw)
        with patch.object(adv,"_EULER_ELEMENTS",137):
            result=adv.increment(limited,velocity,sigmas)
        self.assertGreater(len(calls),1)
        self.assertLessEqual(max(calls),137)
        torch.testing.assert_close(result,velocity*(sigmas[1]-sigmas[0]),rtol=0.,atol=0.)

    @unittest.skipUnless(os.getenv("T8_MAGI2_TEST_CUDA")=="1" and torch.cuda.is_available(),"opt-in GPU test")
    def test_euler_rounding_cuda(self):
        self.check_steps("cuda")
