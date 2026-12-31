import types
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from backend import text
from backend.t8_vision_cache import VisualCache,stamp,Session


class TestVisual(TestCase):
    def setUp(self):
        self.folder=TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root=Path(self.folder.name)
        self.source=self.root/"model.safetensors"
        self.source.write_bytes(b"model")
        (self.root/"config.json").write_text("{}")
        self.mapping={"visual.patch":"model.safetensors"}
        self.cfg=types.SimpleNamespace(vision_config=types.SimpleNamespace(spatial_merge_size=2),
                                      image_token_id=11,video_token_id=12)
        self.loaded=0
        self.calls=0
        self.cache=VisualCache(1)

    def load(self,folder,config,device):
        self.loaded+=1
        class Visual:
            spatial_merge_size=2
            def __call__(v,pixels,grid_thw,return_dict):
                self.calls+=1
                assert pixels.dtype==torch.bfloat16
                return types.SimpleNamespace(pooler_output=pixels.reshape(-1,4,8).sum(1))
        return Visual()

    def session(self):
        return Session(self.root,self.cfg,"cpu",self.cache,self.load,self.mapping)

    def test_media_boundaries(self):
        v=torch.arange(32).reshape(4,8)
        g=torch.tensor([[1,2,2]])
        a=stamp("image",v,g)
        self.assertEqual(a,stamp("image",v.T.contiguous().T,g))
        for k,x,y in [("video",v,g),("image",v.to(torch.float32),g),("image",v+1,g),
                      ("image",v.view(2,16),g),("image",v,g.flip(-1))]:
            self.assertNotEqual(stamp(k,x,y),a)

    def test_order_and_new_prompt(self):
        one=torch.arange(32).reshape(4,8).float()
        two=one*3.
        three=two+1
        def perform(x,y,last=3,memo=None):
            ids=torch.tensor([[11,1,12,11,last]])
            grid=torch.tensor([[1,2,2]])
            args=dict(pixel_values=torch.cat((x,y)),input_ids=ids,image_grid_thw=grid.repeat(2,1),
                      pixel_values_videos=one,video_grid_thw=grid)
            weights=types.SimpleNamespace(embeddings=lambda a,dev:a.unsqueeze(-1).expand(-1,-1,8).float().clone())
            with patch.object(text,"_visual_weight_map",return_value=("visual.",self.mapping)), \
                    patch.object(text,"_load_vision_model",side_effect=self.load), \
                    patch.object(text,"_multimodal_positions",side_effect=lambda f,b,e,d:b["input_ids"]):
                out,pos=text._encode_visual(self.root,self.cfg,weights,args,"cpu",lambda:None,memo)
            self.assertTrue(torch.equal(pos,ids))
            return out
        baseline=perform(one,two)
        self.assertTrue(torch.equal(baseline,perform(one,two,memo=self.cache)))
        self.assertEqual((self.loaded,self.calls),(2,6))
        swap=perform(two,one,7,self.cache)
        self.assertTrue(torch.equal(swap[0,0],baseline[0,3]))
        self.assertTrue(torch.equal(swap[0,3],baseline[0,0]))
        self.assertTrue(torch.equal(swap[0,2],baseline[0,2]))
        self.assertEqual(swap[0,4,0].item(),7)
        self.assertEqual((self.loaded,self.calls,self.cache.hits),(2,6,3))
        swap.zero_()
        self.assertTrue(torch.equal(baseline,perform(one,two,memo=self.cache)))
        perform(one,three,memo=self.cache)
        self.assertEqual((self.loaded,self.calls,self.cache.hits),(3,7,8))
        self.source.write_bytes(b"new model")
        perform(one,three,memo=self.cache)
        self.assertEqual((self.loaded,self.calls),(4,10))
        perform(one,three,memo=VisualCache(0))
        self.assertEqual((self.loaded,self.calls),(5,13))

    def test_change_during_inference(self):
        s=self.session()
        self.source.write_bytes(b"replace")
        with self.assertRaises(RuntimeError):
            s.embed_media("image",torch.rand(4,8),torch.tensor([[1,2,2]]))
        self.assertEqual(self.cache.used,0)
        with self.assertRaises(RuntimeError):s.finish()
        with self.assertRaises(ValueError):
            Session(self.root,self.cfg,"cpu",self.cache,self.load,{"visual.x":"../outside"})

    def test_budget_and_lifetime(self):
        c=self.cache
        x=torch.arange(1<<17,dtype=torch.float32)
        c.put("a",x)
        x.zero_()
        self.assertEqual(c.lookup("a")[33],33.)
        c.put("b",x)
        c.lookup("a")
        c.put("c",x)
        self.assertIsNone(c.lookup("b"))
        self.assertEqual(c.evictions,1)
        self.assertEqual(c.used,1<<20)
        c.put("large",torch.empty(262145))
        self.assertEqual(c.evictions,1)
        c.put("c",torch.ones(2))
        self.assertEqual(c.used,x.nbytes+8)
        self.assertIsNone(VisualCache(1).lookup("a"))
        for arg in [-1,1025,True,2.5]:
            with self.assertRaises(ValueError):VisualCache(arg)
