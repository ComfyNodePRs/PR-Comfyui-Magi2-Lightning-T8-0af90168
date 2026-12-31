"""Exercise Windows file-backed expert metadata and bounded fallback reads."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from backend.weights import Matrix, PinnedStaging, Swap, BankReader
from backend.t8_unmap import FileRows, enabled
from backend import weights, t8_io


def sample(root):
    path = Path(root)/'partial.safetensors'
    prefix = "layer.moe_mlp.W_gate_up"
    x = torch.randint(-127, 127, (16, 64, 128), dtype=torch.int8)
    scale = torch.randn(16, 64)
    info = torch.tensor(list(json.dumps({"format":"convrot_w4a4","num_experts":16}).encode()),
                        dtype=torch.uint8)
    save_file({prefix+'.weight': x, prefix+'.weight_scale': scale,
               prefix+'.comfy_quant': info}, str(path))
    with safe_open(str(path), framework="pt", device="cpu") as f, patch.object(
            weights, "windows_readinto", return_value=True):
        m = Matrix(f, prefix, (16,64,256), source=path)
        m.release_map(None)
    return m, (x,scale), path


class MapRelease(unittest.TestCase):
    def test_windows_prefetch_and_opt_out(self):
        opt = Swap(io_profile="windows_nvme")
        with patch("backend.t8_unmap.windows_overlapped", return_value=True), patch.dict(
            os.environ, MAGI2_T8_UNMAP="1", MAGI2_T8_PACK_DIR="", MAGI2_T8_RAM_CODEC="0"):
            self.assertTrue(enabled(opt,"cuda"))
            self.assertFalse(enabled(opt,"cpu"))
            self.assertFalse(enabled(Swap(io_profile="buffered"),"cuda"))
            self.assertFalse(enabled(Swap(io_profile="windows_nvme",ram_policy="compressed"),"cuda"))
            os.environ.pop("MAGI2_T8_UNMAP")
            self.assertTrue(enabled(opt,"cuda"))
            self.assertFalse(enabled(Swap(io_profile="windows_nvme",prefetch=False),"cuda"))
            with patch.dict(os.environ,MAGI2_T8_PACK_DIR="pack"):
                self.assertFalse(enabled(opt,"cuda"))
            with patch.dict(os.environ,MAGI2_T8_RAM_CODEC="1"):
                self.assertFalse(enabled(opt,"cuda"))
            with patch.dict(os.environ,MAGI2_T8_UNMAP="0"):
                self.assertFalse(enabled(opt,"cuda"))

    def test_detached_slice_loads(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank, expected, path = sample(tmp)
            self.assertTrue(all(isinstance(part, FileRows) for part in bank.parts))
            for source, target in zip(bank.read(2,15),expected):
                self.assertEqual(source.shape,target[2:15].shape)
                self.assertEqual(source.nbytes,target[2:15].nbytes)
                self.assertTrue(torch.equal(source.to('cpu'),target[2:15]))
                self.assertTrue(torch.equal(source[3:][:-2].load(),target[5:13]))
                self.assertFalse(source.is_contiguous())
                with self.assertRaises(TypeError):
                    _ = source[::2]
                with self.assertRaises(ValueError):
                    source.load(target)
                self.assertEqual(len(source[5:2].load()), 0)
            # No mapped view prevents renaming the shard on Windows.
            path.rename(path.with_suffix('.closed'))

    def test_changed_shard_is_not_silently_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank, _, path = sample(tmp)
            with path.open('ab') as stream:
                stream.write(b'extra')
            with self.assertRaises(OSError):
                bank.parts[0].load()

    def test_reject_bad_offsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank, expected, path = sample(tmp)
            for pos, stride, shared in [(0,1,False),(0,8192,True),(-1,8192,False),(20000,8192,False)]:
                with self.assertRaises(ValueError):
                    FileRows.from_part((str(path),pos,stride,shared),path.stat(),expected[0])

    @unittest.skipUnless(os.getenv("T8_MAGI2_TEST_CUDA")=="1" and os.name=="nt","Opt-in CUDA on Windows")
    def test_gpu_fallback_after_io_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            m, expected, path = sample(tmp)
            st = PinnedStaging("windows_nvme")
            try:
                for strategy in ("regular","fail","pageable"):
                    st._pageable = strategy=="pageable"
                    with BankReader(m,m,"cuda",True,st) as reader:
                        f=reader._fds[str(path)]
                        if strategy=="fail":
                            f.read_many=lambda *a: (_ for _ in ()).throw(OSError("test"))
                        for start, (a,b) in zip([1,7],reader.batches([(1,6),(7,12)]),strict=True):
                            for got,truth in zip(a+b, expected*2):
                                self.assertTrue(torch.equal(got.cpu(),truth[start:start+5]))
                self.assertGreater(st.overlapped_retries,0)
            finally:
                st.clear()
