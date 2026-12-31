"""Offline tests for the pinned INT4 + R2V manifest and file verifier."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import verify_models as verifier


SHARD = "model/model-00001-of-00041.safetensors"
CONFIG = "vision/config.json"


def lfs_file(name, data):
    return {"path": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "git_blob": "a" * 40}  # LFS pointer hash, intentionally unrelated to the payload.


class VerifyModelsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "models"
        self.manifest = Path(temp.name) / "manifest.json"
        self.entries = [
            lfs_file(SHARD, b"\x00\xffpayload"),
            {"path": CONFIG, "size": 6, "sha256": None,
             "git_blob": "ce013625030ba8dba906f756967f9e9ca394464a"},  # git hash-object of hello\n
        ]
        self.manifest.write_text(json.dumps(self.entries), encoding="utf-8")
        for path, data in ((SHARD, b"\x00\xffpayload"), (CONFIG, b"hello\n")):
            file = self.root / path
            file.parent.mkdir(parents=True)
            file.write_bytes(data)

    def test_pinned_manifest(self):
        report = verifier.verify_models(self.root)
        self.assertEqual(report["total_files"], 64)
        self.assertEqual(report["total_bytes"], 267_594_760_034)
        self.assertEqual(report["total_shards"], 41)
        self.assertEqual(len(report["missing"]), 64)
        self.assertEqual(report["completed_bytes"], 0)

    def test_payload_sha256_and_git_blob(self):
        report = verifier.verify_models(self.root, self.manifest, check_hash=True)
        self.assertTrue(report["ok"])
        self.assertEqual(report["mode"], "hash")
        self.assertEqual(report["completed_files"], 2)
        self.assertEqual(report["completed_shards"], 1)
        self.assertEqual(report["completed_bytes"], 15)
        self.assertEqual(report["total_bytes"], 15)

    def test_detects_same_size_corruption_only_with_hash(self):
        (self.root / SHARD).write_bytes(b"\xff\x00payload")
        (self.root / CONFIG).write_bytes(b"HELLO\n")
        self.assertTrue(verifier.verify_models(self.root, self.entries)["ok"])
        report = verifier.verify_models(self.root, self.entries, check_hash=True)
        self.assertFalse(report["ok"])
        self.assertEqual(report["completed_files"], 0)
        self.assertEqual(report["completed_shards"], 0)
        self.assertEqual(report["completed_bytes"], 0)
        self.assertEqual([item["algorithm"] for item in report["invalid"]], ["sha256", "git_blob"])

    def test_missing_and_truncated_files(self):
        (self.root / SHARD).rename(self.root / (SHARD + ".incomplete"))
        (self.root / CONFIG).write_bytes(b"short")
        report = verifier.verify_models(self.root, self.manifest)
        self.assertFalse(report["ok"])
        self.assertEqual(report["missing"], [SHARD])
        self.assertEqual(report["invalid"], [
            {"path": CONFIG, "reason": "size_mismatch", "expected": 6, "actual": 5}
        ])
        self.assertEqual(report["completed_bytes"], 0)

    def test_invalid_manifest_rejected_before_file_access(self):
        bad_paths = ("", "../outside", "./name", "a/../b", "a//b", "/abs", r"C:\foo", "d:/foo",
                     r"\\server\share", r"a\b", "a/b:stream", "file.", "dir/CON.txt", "a/\0b")
        invalid = [[lfs_file(name, b"x")] for name in bad_paths]
        invalid.extend([[], [lfs_file(SHARD.upper(), b"x"), self.entries[0]],
                        [{**self.entries[0], "size": -2}], [{**self.entries[0], "size": True}],
                        [{**self.entries[1], "git_blob": "not a hash"}],
                        [{**self.entries[0], "sha256": ""}]])
        with patch.object(verifier, "_check_one") as check:
            for manifest in invalid:
                with self.subTest(manifest=manifest), self.assertRaises(ValueError):
                    verifier.verify_models(self.root, manifest)
            check.assert_not_called()

    def test_directory_and_changed_file_are_invalid(self):
        (self.root / CONFIG).unlink()
        (self.root / CONFIG).mkdir()
        with patch.object(verifier, "_digest", return_value=None):
            report = verifier.verify_models(self.root, self.entries, check_hash=True)
        self.assertEqual([issue["reason"] for issue in report["invalid"]],
                         ["file_changed", "not_regular"])

    def test_link_target_must_stay_inside_root(self):
        outside = self.root.parent / "outside.json"
        outside.write_bytes(b"hello\n")
        config = self.root / CONFIG
        config.unlink()
        try:
            config.symlink_to(outside)
        except OSError:
            # Some Windows installations disallow symlinks without elevation.
            resolve = Path.resolve
            with patch.object(Path, "resolve", lambda p: outside if p == config else resolve(p)):
                report = verifier.verify_models(self.root, self.entries, check_hash=True)
        else:
            report = verifier.verify_models(self.root, self.entries, check_hash=True)
        self.assertEqual(report["invalid"], [{"path": CONFIG, "reason": "path_escape"}])

    def test_cli_json_exit_status_and_collision_guard(self):
        output = self.root.parent / "reports" / "verify.json"
        args = ["--models-dir", str(self.root), "--manifest", str(self.manifest)]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(verifier.main(args + ["--hash", "--json", str(output)]), 0)
        self.assertTrue(json.loads(output.read_text(encoding="utf-8"))["ok"])
        (self.root / SHARD).unlink()
        with redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(verifier.main(args + ["--json", "-"]), 1)
        self.assertEqual(json.loads(stdout.getvalue())["missing"], [SHARD])
        for target in (self.root / CONFIG, self.manifest):
            original = target.read_bytes()
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exit_code:
                verifier.main(args + ["--json", str(target)])
            self.assertEqual(exit_code.exception.code, 2)
            self.assertEqual(target.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
