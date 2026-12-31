"""Interoperability tests for pre-encoded MAGI-2 character references."""
import importlib
from io import BytesIO
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from safetensors.torch import save_file
import torch


_pkg = ModuleType("_t8_refmod_tests")
_pkg.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[_pkg.__name__] = _pkg
r = importlib.import_module(_pkg.__name__+".backend.references")
reader = importlib.import_module(_pkg.__name__+".backend.t8_refmod")
nodes = importlib.import_module(_pkg.__name__+".nodes")
loader = nodes.NODE_CLASS_MAPPINGS["T8MAGI2RefModLoader"]


def png(value,width=37):
    stream=BytesIO()
    Image.new("RGB",(width,22),(value,17,27)).save(stream,"PNG")
    return torch.tensor(list(stream.getvalue()),dtype=torch.uint8)


class RefModTest(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home=Path(temp.name)
        self.local=self.home/"magi2_refmods"
        self.extra=self.home/"external"
        self.path=self.local/"角色"/"test.safetensors"
        self.path.parent.mkdir(parents=True)
        self.extra.mkdir()
        self.name="角色/test.safetensors"
        self.node=loader()
        self.meta=dict(format="magi2-refmod-1",count="3",name="test",size="512",description="example")
        self.data={}
        for i,t in enumerate((torch.float16,torch.bfloat16,torch.float32)):
            self.data[f"image.{i}"]=png(i+1)
            self.data[f"latent.{i}"]=torch.full((48,1,2,3),i+1,dtype=t)
        manager=patch.dict(sys.modules,{"folder_paths":SimpleNamespace(models_dir=self.home,
                                          get_folder_paths=lambda name:[self.extra])})
        manager.start()
        self.addCleanup(manager.stop)
        self.write()

    def write(self,path=None,**meta):
        save_file(self.data,str(path or self.path),metadata={**self.meta,**meta})

    def test_reorder_matches_images_to_latents(self):
        self.assertEqual(self.node.INPUT_TYPES()["required"]["refmod"][0],[self.name])
        old=self.node.IS_CHANGED(self.name)
        group,lat,report=self.node.load(self.name.replace("/","\\"),"3，1")
        self.assertEqual([int(g.image[3,2,0]) for g in group.groups],[3,1])
        self.assertEqual(len(lat.images),2)
        self.assertEqual(lat.token_count(),12)
        for z,i in zip(lat.images,(2,0)):
            self.assertTrue(torch.equal(z,self.data[f"latent.{i}"]))
            self.assertEqual(z.dtype,self.data[f"latent.{i}"].dtype)
        self.assertIn("包内图 3",report.splitlines()[0])
        self.assertIn("ref_2 / figure_2",report.splitlines()[1])
        self.write(description="version with new metadata")
        self.assertNotEqual(old,self.node.IS_CHANGED(self.name))
        full,all_lat,_=self.node.load(self.name)
        self.assertEqual(len(full),3)
        self.assertTrue(torch.equal(all_lat.images[1],self.data["latent.1"]))

    def test_add_before_and_after_live_video_and_audio(self):
        track=r.AudioTrack(torch.ones(2,44100*2),44100,True)
        bundle=r.ReferenceBundle((
            r.ReferenceGroup("video",video_frames=np.zeros((25,24,32,3),np.uint8),video_fps=12.5,audio=track),
            r.ReferenceGroup("image",image=np.ones((22,32,3),np.uint8)),
            r.ReferenceGroup("audio",audio=track)))
        prev=r.ReferenceLatents(videos=[torch.zeros(48,7,4,2)],audios=[torch.ones(24,64),torch.zeros(25,64)],
                 images=[torch.zeros(48,1,2,3)],audio_parents=[0,-1],audio_normalized=True)
        for mode,ids,tags in (("append",[0,3,1],"ref_2 ref_1 ref_4 ref_3"),
                              ("prepend",[3,1,0],"ref_1 ref_3 ref_2 ref_5")):
            group,lat,_=self.node.load(self.name,"3 1",mode,bundle,prev)
            self.assertEqual([int(x[0,0,0,0]) for x in lat.images],ids)
            self.assertEqual(lat.audio_parents,[0,-1])
            self.assertTrue(lat.audio_normalized)
            self.assertIs(lat.videos[0],prev.videos[0])
            self.assertIs(lat.audios[0],prev.audios[0])
            self.assertEqual(len(prev.images),1)
            resolver=nodes.NODE_CLASS_MAPPINGS["T8MAGI2ReferencePrompt"]()
            self.assertEqual(resolver.resolve(group,"@图1 @视频1 @图2 @音频1",True)[0],tags)
        for a,b in ((None,prev),(bundle,None),(bundle,r.ReferenceLatents())):
            with self.assertRaises(ValueError):self.node.load(self.name,"2","append",a,b)
        prev.audio_parents=[-1,0]
        with self.assertRaisesRegex(ValueError,"配对"):self.node.load(self.name,"2","append",bundle,prev)

    def test_paths_and_priority(self):
        missing="missing.safetensors"
        for name in (missing,"../"+self.name,str(self.path),"C:/a.safetensors",r"dir\..\evil.safetensors",
                     "/foo.safetensors","name:file.safetensors","foo/.//bar.safetensors","missing.pt"):
            with self.subTest(name=name),self.assertRaises(ValueError):
                self.node.load(name)
        self.write(self.local/"ignore.safetensors.part")
        self.write(self.extra/"bonus.safetensors")
        (self.extra/"角色").mkdir()
        self.data["latent.0"].fill_(7)
        self.write(self.extra/self.name)
        self.assertEqual(reader.names(),["bonus.safetensors",self.name])
        self.assertEqual(float(self.node.load(self.name,"1")[1].images[0].mean()),7)

    def test_reject_invalid_or_unpaired_slots(self):
        for value in ("0","-1","2,2","4","2,","1.0","1/2","1e3","1\n@图1"):
            with self.subTest(value=value),self.assertRaises(ValueError):
                self.node.load(self.name,value)
        for kwargs in (dict(format="h3-refmod"),dict(count="0"),dict(count="51"),dict(count="2")):
            self.write(**kwargs)
            with self.assertRaises(ValueError):self.node.load(self.name)
        for key,value in (("latent.0",torch.zeros(16,1,3,3)),("latent.0",torch.zeros(48,2,2,1)),
                          ("latent.0",torch.zeros(48,1,2,2,dtype=torch.int8)),
                          ("latent.1",torch.full((48,1,2,1),float("nan"))),
                          ("image.2",png(80,2049)),("image.1",torch.zeros(4,4,dtype=torch.uint8))):
            with self.subTest(key=key),patch.dict(self.data,{key:value}):
                self.write()
                with self.assertRaises(ValueError):self.node.load(self.name)
        self.path.write_bytes((15000000).to_bytes(8,"little")+b"?")
        with self.assertRaisesRegex(ValueError,"文件头"):self.node.load(self.name)

    def test_loading_one_slot_skips_other_decodes_and_respects_cap(self):
        self.data["image.1"]=torch.tensor([1,2],dtype=torch.uint8)
        self.write()
        first,z,_=self.node.load(self.name,"1")
        self.assertEqual(len(first),1)
        batch=r.ReferenceBundle(first.groups*50)
        prev=r.ReferenceLatents(images=z.images*50)
        with self.assertRaisesRegex(ValueError,"50"):
            self.node.load(self.name,"1","append",batch,prev)
        with patch.object(reader,"stamp",side_effect=[reader.stamp(self.name),("changed",)]):
            with self.assertRaisesRegex(RuntimeError,"更换"):self.node.load(self.name,"1")

    def test_export_preserves_pixels_and_original_precision(self):
        refs,z,_=self.node.load(self.name,"3,1,2")
        node=nodes.NODE_CLASS_MAPPINGS["T8MAGI2ExportRefMod"]()
        out=self.local/"张三.safetensors"
        self.assertIn("尚未写入",node.save(refs,z,"张三")["result"][0])
        self.assertFalse(out.exists())
        report=node.save(refs,z,"张三",True)
        self.assertTrue(out.is_file())
        self.assertEqual(report["ui"]["text"][0],report["result"][0])
        data=out.read_bytes()
        decoded,latent,_=self.node.load(out.name)
        for i in range(3):
            self.assertTrue(np.array_equal(decoded.groups[i].image,refs.groups[i].image))
            self.assertEqual(z.images[i].dtype,latent.images[i].dtype)
            self.assertTrue(torch.equal(latent.images[i],z.images[i]))
        with self.assertRaises(FileExistsError):node.save(refs,z,out.name,True)
        self.assertEqual(out.read_bytes(),data)
        self.assertFalse(list(self.local.glob("*.part")))
        with patch("safetensors.torch.save_file",side_effect=OSError("test")):
            with self.assertRaises(OSError):node.save(refs,z,"interrupt",True)
        self.assertFalse((self.local/"interrupt.safetensors").exists())
        self.assertFalse(list(self.local.glob("*.part")))

    def test_reject_invalid_names_and_non_image_export(self):
        for name in ("..","../bad","C:test","  ","con","LPT3.backup","NUL","lost ","tab\tword","a/b","d"+"x"*97):
            with self.subTest(name=name),self.assertRaises(ValueError):
                reader.output_name(name)
        group=r.ReferenceGroup("audio",audio=r.AudioTrack(torch.ones(2,88200),44100))
        audio=r.ReferenceLatents(audios=[torch.ones(25,64)],audio_parents=[-1])
        with self.assertRaisesRegex(ValueError,"只保存图片"):
            reader.export("voice",r.ReferenceBundle((group,)),audio,enabled=True)
        self.assertFalse((self.local/"voice.safetensors").exists())

if __name__=="__main__":
    unittest.main()
