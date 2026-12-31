"""Offline FITQ progress and coordination. Never contact a model host in tests."""
import hashlib
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import download_fitq as cli
from tools.progress import fitq_progress


class FitqProgressTests(unittest.TestCase):
    def test_manifest(self):
        rows=cli.entries()
        self.assertEqual(len(rows),42)
        self.assertEqual(sum(row["size"] for row in rows if row["path"].endswith(".safetensors")),152262073013)
        with TemporaryDirectory()as d:
            root=Path(d)
            out=io.StringIO()
            with redirect_stdout(out):
                cli.main(["--models-dir",d,"--dry-run"])
            self.assertIn("0/36",out.getvalue())
            self.assertFalse(list(root.iterdir()))
            _,stats=cli.stats_entry(root)
            self.assertEqual(stats["path"],"2.25bpw/"+cli.AUDIO)
            first=root/"MAGI-2-INT4-ConvRot"/cli.AUDIO
            first.parent.mkdir()
            first.touch()
            base,stats=cli.stats_entry(root)
            self.assertEqual(base/stats["path"],first)
            result=cli.check(root,rows)
            self.assertFalse(result["ok"])
            self.assertEqual(result["moe_files"],0)
            self.assertEqual(len(result["missing"]),42)

    def test_sparse_status(self):
        block=32*1024**2
        with TemporaryDirectory()as d:
            folder=Path(d)
            entries=[dict(path="2.25bpw/core.safetensors",size=1,sha256="a"*64),
                     dict(path="2.25bpw/moe_layer_02.safetensors",size=block+19,sha256="d"*64)]
            root=folder/"2.25bpw"
            root.mkdir()
            (root/"core.safetensors").write_bytes(b"x")
            work=folder/".t8-download"
            work.mkdir()
            payload=work/("d"*64+".partial")
            state=payload.with_suffix(".json")
            with payload.open("wb")as f:f.truncate(block+19)
            for contents,covered in [("{}",0),("NaN",0),("[0,0,5,-1]",block),("[1,1,1]",19),
                                     ("[true, false, -1, 2]",0),("[0,1]",block+19),("[0",0)]:
                state.write_text(contents)
                status=fitq_progress(folder,entries)
                self.assertFalse(status["ok"])
                self.assertEqual(status["moe_files"],0)
                self.assertEqual(status["received_bytes"],1+covered)
            payload.rename(root/"moe_layer_02.safetensors")
            status=fitq_progress(folder,entries)
            self.assertTrue(status["ok"])
            self.assertEqual(status["moe_files"],1)
            self.assertEqual(status["received_bytes"],status["total_bytes"])

    def test_transfer_lock_and_local_hash(self):
        from filelock import FileLock,Timeout
        raw=b"test"
        record=dict(path="2.25bpw/moe_layer_02.safetensors",size=len(raw),sha256=hashlib.sha256(raw).hexdigest())
        stat=dict(record,path="2.25bpw/"+cli.AUDIO)
        with TemporaryDirectory()as d:
            base=Path(d)
            folder=base/"MAGI-2-FITQ"
            work=folder/".t8-download"
            work.mkdir(parents=True)
            def transfer(path,row,pool,attempts):
                out=path/row["path"]
                out.parent.mkdir(exist_ok=True)
                out.write_bytes(raw)
            with patch.object(cli,"stats_entry",return_value=(folder,stat)), \
                    patch("tools.download_int4.transfer",side_effect=transfer)as op:
                with FileLock(str(work/"fitq.lock")):
                    with self.assertRaises(Timeout):cli.download(base,[record],2,1)
                    self.assertFalse(op.called)
                result=cli.download(base,[record],2,1)
                self.assertEqual(op.call_count,2)
                self.assertEqual(result["moe_files"],1)
                self.assertTrue(result["ok"])
                self.assertEqual(json.loads((work/"verified.json").read_text()),result)
                (folder/record["path"]).write_bytes(b"abcd")
                self.assertFalse(cli.check(base,[record])["ok"])
