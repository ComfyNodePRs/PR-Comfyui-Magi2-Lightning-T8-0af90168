import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from backend import t8_lora as lora
from tools.convert_lora import convert


class AdapterFiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "test.safetensors"
        self.base = "block.layers.0.attention.linear_proj"
        self.key = self.base + ".weight"
        self.A = torch.randn(3, 2, 8192, dtype=torch.bfloat16)
        self.B = torch.randn(3, 6144, 2, dtype=torch.bfloat16)
        self.data = {self.base+".lora_A":self.A, self.base+".lora_B":self.B}

    def test_raw_metadata_conversion_and_stack_isolation(self):
        save_file(self.data, self.path, metadata={"lora_alpha":"4.0"})
        one, result = lora.read(self.path, .5)
        self.assertEqual((result["targets"], result["ignored"]), (1,0))
        self.assertEqual(one[self.key][0][2], 1.)
        second, _ = convert(self.path)
        with self.assertRaises(FileExistsError):
            convert(self.path)
        two, _ = lora.read(second, -1.)
        orig = (self.path, SimpleNamespace(int4_kernel="auto"), [], object())
        first = lora.with_patches(orig,one)
        final = lora.with_patches(first,two)
        self.assertIs(final[3],orig[3])
        self.assertEqual(len(first[4][self.key]),1)
        self.assertEqual([t[2] for t in final[4][self.key]], [1.,-2.])
        self.assertTrue(torch.equal(two[self.key][0][0],self.A))
        self.assertTrue(torch.equal(two[self.key][0][1],self.B))

    def test_file_alpha_takes_precedence(self):
        data = dict(self.data)
        data[self.base+".alpha"] = torch.tensor(0.)
        save_file(data,self.path,metadata={"lora_alpha":"4"})
        self.assertEqual(lora.read(self.path)[0][self.key][0][2],0.)

    def test_latentflow_numbered_projection(self):
        base = "diffusion_model.block.layers.0.attn.linear_proj.proj_"
        data = {}
        for i in (0,2):
            data[base+str(i)+".lora_down.weight"] = self.A[i]
            data[base+str(i)+".lora_up.weight"] = self.B[i]
            data[base+str(i)+".alpha"] = torch.tensor(float(i)+1)
        save_file(data,self.path)
        a,b,s = lora.read(self.path,-1.)[0][self.key][0]
        self.assertEqual(s,-1.)
        self.assertEqual(float(b[1].abs().sum()),0.)
        torch.testing.assert_close(a[2],self.A[2])
        torch.testing.assert_close(b[0],self.B[0].float()*.5)
        torch.testing.assert_close(b[2],self.B[2].float()*1.5)

    def test_strict_partial_unknown_missing_and_nan(self):
        data = dict(self.data, unrelated=torch.ones(1))
        save_file(data,self.path)
        with self.assertRaises(ValueError):
            lora.read(self.path)
        self.assertEqual(lora.read(self.path,strict=False)[1]["ignored"],1)
        for invalid in ({"bad.lora_A":self.A}, {self.base+".lora_B":self.B},
                        dict(self.data, **{self.base+".lora_A":self.A[:2]}),
                        dict(self.data, **{self.base+".lora_A":self.A*float("nan")})):
            save_file(invalid,self.path)
            with self.assertRaises(ValueError):
                lora.read(self.path,strict=False)

    def test_logical_shapes_match_all_supported_model_layers(self):
        from backend import stream, magi2
        targets={}
        arch=stream.config().arch_config
        with torch.device("meta"):
            for i in range(arch.num_layers):
                layer=magi2.TransformerLayer(arch,i)
                for name, m in layer.named_modules():
                    if isinstance(m,magi2.GroupedLinear) and m.weight.dtype==torch.bfloat16:
                        targets[f"block.layers.{i}.{name}.weight"]=(*m.weight.shape,m.num_modality)
        self.assertEqual(targets, dict(lora.shapes()))
