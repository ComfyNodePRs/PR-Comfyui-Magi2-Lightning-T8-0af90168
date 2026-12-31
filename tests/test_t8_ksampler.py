"""Guard the model-local KSampler adapter without importing ComfyUI."""
import json
from types import SimpleNamespace
import unittest
import torch
from backend import t8_ksampler as k,t8_advanced as a,t8_comfy_io as c


class KSamplerIntegration(unittest.TestCase):
    def test_condition(self):
        features=torch.randn(7,5120)
        x,meta=c.conditioning(features)[0]
        entries=dict(positive=[dict(meta,uuid=object(),cross_attn=x,model_conds={})],negative=[])
        obj=SimpleNamespace(original_conds=entries,cfg=1.)
        self.assertTrue(torch.equal(k.positive_only(obj),features))
        self.assertIn("cross_attn",entries["positive"][0])
        obj.cfg=2.
        with self.assertRaises(ValueError):k.positive_only(obj)
        obj.cfg=1.
        entries["negative"]=entries["positive"]
        with self.assertRaises(ValueError):k.positive_only(obj)
        entries["negative"]=[]
        for key,value in (("model_conds",{"foo":2}),("area",1),("hooks",object())):
            entry=entries["positive"][0]
            entry[key]=value
            with self.assertRaises(ValueError):k.positive_only(obj)
            del entry[key]

    def test_report_is_local_to_result_storage(self):
        spec=a.Layout(256,144,2.,12.5)
        other=a.Layout(128,144,2.,12.5)
        with torch.inference_mode():
            pair=torch.ones(1,1,1024)
            original=json.dumps({"elapsed":8})
            pair.untyped_storage()._t8_magi2_report=(spec,original)
            v,b=pair[:,:,:960],pair[:,:,960:]
            self.assertEqual(k.result_report(v,b,spec),original)
            self.assertIsNone(k.result_report(v,b,other))
            self.assertIsNone(k.result_report(v.clone(),b,spec))
            self.assertIsNone(k.result_report(v,b.clone(),spec))
            self.assertIsNone(k.result_report(v[:,:,:720],b,spec))
            self.assertIsNone(k.result_report(b,v,spec))
