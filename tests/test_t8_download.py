"""Exercise actual resume and file promotion without network access."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import download_int4 as dl
from tools import progress


class Transfers(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.stage = self.root / ".t8-download"
        self.stage.mkdir()
        self.data = b"ABCDEFGHIJ"
        self.sha = sha256(self.data).hexdigest()
        self.item = dict(path="test/model", size=10, repo="a/b", revision="c", source="file",
                         sha256=self.sha)
        self.calls = []

    def get(self, url, headers=None, **kwargs):
        if not headers:
            return nullcontext(SimpleNamespace(raise_for_status=lambda: None, headers={"location": "/f"}))
        self.calls.append(headers["Range"])
        lo, hi = map(int, headers["Range"][6:].split("-"))
        return nullcontext(SimpleNamespace(raise_for_status=lambda: None, status_code=206,
                           headers={"Content-Range": f"bytes {lo}-{hi}/10"},
                           iter_content=lambda n: [self.data[lo:hi+1]]))

    def transfer(self, get=None, attempts=1):
        with (ThreadPoolExecutor(1) as pool, patch.object(dl, "BLOCK", 4),
              patch.object(dl, "_client", return_value=SimpleNamespace(get=get or self.get)),
              patch.object(dl.time, "sleep")):
            dl.transfer(self.root, self.item, pool, attempts)

    def test_resume_promotes_verified_bytes_only(self):
        (self.stage / (self.sha + ".partial")).write_bytes(b"ABCDxxxxxx")
        (self.stage / (self.sha + ".json")).write_text("[0]")
        self.transfer()
        self.assertEqual(self.calls, ["bytes=4-7", "bytes=8-9"])
        self.assertEqual((self.root / "test/model").read_bytes(), self.data)
        self.assertEqual(list(self.stage.iterdir()), [])
        self.transfer()
        self.assertEqual(len(self.calls), 2)

    def test_wrong_digest_not_promoted(self):
        self.data = b"0123456789"
        with self.assertRaisesRegex(OSError, "Digest mismatch"):
            self.transfer()
        self.assertFalse((self.root / "test/model").exists())
        self.assertFalse((self.stage / (self.sha + ".json")).exists())

    def test_truncated_block_resumes_at_last_write(self):
        def get(*args, **kwargs):
            r = self.get(*args, **kwargs)
            if kwargs.get("headers", {}).get("Range") == "bytes=0-3":
                r.enter_result.iter_content = lambda n: [b"AB"]
            return r

        self.transfer(get, 2)
        self.assertEqual(self.calls[:2], ["bytes=0-3", "bytes=2-3"])
        self.assertEqual((self.root / "test/model").read_bytes(), self.data)

    def test_progress_does_not_count_preallocated_space(self):
        with patch.object(progress, "load_manifest", return_value=[self.item]):
            (self.stage / (self.sha + ".partial")).write_bytes(b"0" * 10)
            self.assertEqual(progress.progress(self.root)["received_bytes"], 0)
            (self.stage / (self.sha + ".json")).write_text(json.dumps([0]))
            result = progress.progress(self.root)
            self.assertEqual(result["received_bytes"], 10)
            self.assertFalse(result["ok"])


if __name__ == "__main__":
    unittest.main()
