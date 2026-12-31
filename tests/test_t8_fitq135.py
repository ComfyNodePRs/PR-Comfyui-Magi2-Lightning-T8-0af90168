"""Dual-precision sharded FITQ discovery and validation. No network, large files or CUDA."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

from backend import t8_checkpoint as ck, t8_fitq_codec as codec
from tools import download_fitq as get, progress

PACKAGE = ModuleType("_t8_dual_fitq")
PACKAGE.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[PACKAGE.__name__] = PACKAGE
nodes = importlib.import_module(PACKAGE.__name__ + ".nodes")


class DualFitq(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)
        self.small = self.base / ck.FITQ_135_NAME
        self.large = self.base / ck.FITQ_NAME

    def make(self, path, label="1.35", complete=True):
        path.mkdir(parents=True)
        indices = range(2,38)
        config = dict(num_layers=40, hidden_size=6144, moe=dict(moe_layers=list(indices),num_heads=16,
                      num_experts=256,top_k=8))
        options = dict(manifest=ck.FITQ_MANIFEST,quant_method="fitq2_mhl_moe",version="2.0")
        (path/"config.json").write_text(json.dumps(dict(config,quantization_config=options)))
        fmt = codec.BANK_135 if label=="1.35" else codec.BANK_225
        rows = [dict(file=f"moe_layer_{i:02d}.safetensors",bytes=12,layer_idx=i,num_heads=16,
                     code_w13=fmt[i%len(fmt)],code_w2=fmt[0]) for i in indices]
        index = dict(format="magi2-fitq2-v1",variant="flagship",model_config=config,moe_shards=rows,
                     core_shard=dict(file="core.safetensors",bytes=12),total_moe_bytes=12*36,total_bytes=12*37)
        (path/ck.FITQ_MANIFEST).write_text(json.dumps(index))
        (path/ck.AUDIO_STATS).touch()
        if complete:
            for row in [index["core_shard"], *rows]:
                (path/row["file"]).write_bytes(b"0"*row["bytes"])
        return index

    def test_pins_and_status(self):
        a = get.entries("1.35")
        self.assertEqual(len(a),39)
        self.assertEqual({e["revision"] for e in a},{get.REVISION_135})
        self.assertEqual(len({e["sha256"] for e in a if e["sha256"]}),37)
        self.assertEqual(sum(e["size"] for e in a),99167968022)
        self.assertEqual(len(get.entries()),42)
        self.assertEqual(get.entries(),get.entries("2.25"))
        with self.assertRaises(ValueError):get.entries("1.25")
        self.make(self.large,"2.25")
        status = progress.fitq_progress(self.large.parent,progress.FITQ_135_MANIFEST)
        self.assertIn("1.35 bpw",status["description"])
        self.assertEqual(status["received_bytes"],0)
        self.assertEqual(status["moe_files"],0)
        self.assertFalse(get.check(self.base,a)["ok"])

    def test_audio_share_or_local(self):
        self.make(self.small)
        root,row = get.stats_entry(self.base,"1.35")
        self.assertEqual(root/row["path"],self.small/ck.AUDIO_STATS)
        (self.small/ck.AUDIO_STATS).unlink()
        shared = self.base/"MAGI-2-INT4-ConvRot"/ck.AUDIO_STATS
        shared.parent.mkdir()
        shared.touch()
        root,row = get.stats_entry(self.base,"1.35")
        self.assertEqual(root/row["path"],ck.audio_stats(self.small))
        self.assertEqual(ck.audio_stats(self.small),shared)

    def test_standalone_and_duplicates(self):
        self.make(self.small)
        for root in [self.small,self.small.parent,self.base]:
            with patch.object(nodes,"_roots",return_value=[root]):
                self.assertEqual(nodes._choices("model"),([ck.FITQ_135_NAME],))
                self.assertEqual(nodes._path("model",ck.FITQ_135_NAME),self.small)
        self.make(self.large,"2.25")
        dupe = self.base/"other"
        self.make(dupe/ck.FITQ_135_NAME,complete=False)
        with patch.object(nodes,"_roots",return_value=[dupe,self.base]):
            self.assertEqual(nodes._choices("model"),([ck.FITQ_NAME,ck.FITQ_135_NAME],))
            self.assertEqual(nodes._path("model",ck.FITQ_135_NAME),self.small)
            self.assertEqual(nodes._path("model",ck.FITQ_NAME),self.large)
            info = nodes.MAGI2Status().check()[0]
            for family in ("1.35","2.25"):self.assertIn("FITQ "+family+" bpw",info)

    def test_family_and_format(self):
        a=self.make(self.small)
        self.make(self.large,"2.25")
        self.assertEqual(ck.fitq_encoding(self.small),("1.35","fq1/fq1p25/fq1p5"))
        self.assertEqual(ck.fitq_encoding(self.large),("2.25","fq2/fq2p5"))
        a["moe_shards"][35]["code_w13"]="fq2"
        (self.small/ck.FITQ_MANIFEST).write_text(json.dumps(a))
        with self.assertRaisesRegex(ValueError,"mixed"):ck.inspect_fitq(self.small)
        (self.small/ck.FITQ_MANIFEST).write_bytes((self.large/ck.FITQ_MANIFEST).read_bytes())
        with self.assertRaisesRegex(ValueError,"folder"):ck.inspect_fitq(self.small)

    def test_validated_paths(self):
        self.make(self.small)
        def header(p):
            common = dict(format="magi2-fitq2-v1")
            if p.name=="core.safetensors":return dict(common,role="core"),1432
            return dict(common,layer_idx=str(int(p.stem[-2:])),num_heads="16"),128
        with patch("backend.t8_win_maps.header_info",side_effect=header)as f:
            paths=ck.inspect_fitq(self.small)
        self.assertEqual(f.call_count,37)
        self.assertEqual(len(paths),41)
        self.assertEqual(paths[38],self.small/"moe_layer_37.safetensors")
        paths[38].write_bytes(b"invalid")
        with self.assertRaisesRegex(ValueError,"layer_37"):ck.inspect_fitq(self.small)

    def test_tile_sizes(self):
        for code,words in [("fq1",8),("fq1p25",10),("fq1p5",12),("fq4",32),("fq4p5",36)]:
            self.assertEqual(codec.CODES[code].words,words)
        self.assertFalse(set(codec.BANK_CODES)&set(codec.CORE_CODES))


if __name__=="__main__":
    unittest.main()
