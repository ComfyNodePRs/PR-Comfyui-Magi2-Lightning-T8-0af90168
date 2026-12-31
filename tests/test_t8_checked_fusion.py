from contextlib import ExitStack
import os
from types import SimpleNamespace
from unittest.mock import patch
import torch
from backend import t8_checked_fusion as rule


def test_no_cpu_probes_or_implicit_cuda():
    for triton in (object(), None):
        for key in ('MAGI2_T8_MHC', 'MAGI2_T8_QKV'):
            for value in ('auto','0','1','torch_rms','unsupported'):
                with patch.dict(os.environ, {key:value}), patch.object(torch.cuda,'get_device_capability',side_effect=AssertionError):
                    assert not rule.enabled(key,torch.device('cpu'),triton)
                    assert not rule.enabled(key,torch.device('cuda'),None)


def test_runtime_policy_and_explicit_controls():
    dev=torch.device('cuda',0)
    mhc='MAGI2_T8_MHC'
    qkv='MAGI2_T8_QKV'
    release=SimpleNamespace(__version__='3.7.1')
    with ExitStack()as scope:
        scope.enter_context(patch.object(rule,'os',SimpleNamespace(name='nt',getenv=os.getenv)))
        scope.enter_context(patch.object(torch,'__version__','2.13.0+cu130'))
        scope.enter_context(patch.object(torch.version,'cuda','13.0'))
        scope.enter_context(patch.object(torch.version,'hip',None))
        scope.enter_context(patch.dict(os.environ,{mhc:'auto',qkv:'auto'}))
        sm=scope.enter_context(patch.object(torch.cuda,'get_device_capability',return_value=(12,0)))
        with torch.enable_grad():
            assert not rule.enabled(mhc,dev,release)
        scope.enter_context(torch.inference_mode())
        assert rule.enabled(mhc,dev,release) and rule.enabled(qkv,dev,release)
        for key in (mhc,qkv):
            with patch.object(rule.os,'name','posix'):
                assert not rule.enabled(key,dev,release)
            assert not rule.enabled(key,dev,SimpleNamespace(__version__='3.7.2'))
            with patch.object(torch.version,'cuda','12.9'):
                assert not rule.enabled(key,dev,release)
            with patch.object(torch,'__version__','2.12.0'):
                assert not rule.enabled(key,dev,release)
        sm.return_value=(8,9)
        assert not rule.enabled(mhc,dev,release) and not rule.enabled(qkv,dev,release)
        for key in (mhc,qkv):
            for override in ['1','0','invalid','torch_rms']:
                expected=override=='1' or (override=='torch_rms' and key==qkv)
                with patch.dict(os.environ,{key:override}):
                    assert rule.enabled(key,dev,release)==expected
                    with patch.object(torch.version,'hip','7.0'):
                        assert not rule.enabled(key,dev,release)
