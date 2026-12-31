"""CPU-only ComfyUI node tests. No installed weights or live host are used."""
from contextlib import ExitStack
import importlib
import json
import math
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from safetensors.torch import save_file


PACKAGE = ModuleType("_t8_selection_fixture")
PACKAGE.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[PACKAGE.__name__] = PACKAGE
nodes = importlib.import_module(PACKAGE.__name__ + ".nodes")
progress = importlib.import_module(PACKAGE.__name__ + ".tools.progress")
weights = importlib.import_module(PACKAGE.__name__ + ".backend.weights")
memory = importlib.import_module(PACKAGE.__name__ + ".backend.memory")
sampler = importlib.import_module(PACKAGE.__name__ + ".backend.sampler")

MODEL = "MAGI-2-INT4-ConvRot"
STATS = "audio_latent_stats.safetensors"


def tiny_checkpoint(root):
    """Write valid safetensors headers for adapters and all 40 layer shards."""
    folder = root / MODEL
    folder.mkdir(parents=True)
    tensor = torch.zeros(1, device="cpu")
    save_file({"test": tensor}, folder / STATS)
    index = {}
    for i in range(1, 42):
        key = "pre_adapter.test" if i == 1 else f"block.layers.{i - 2}.test"
        index[key] = f"model-{i:05d}-of-00041.safetensors"
        save_file({key: tensor}, folder / index[key])
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": index}), encoding="utf-8"
    )
    return folder


class ModelSelection(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.shared, self.local = self.base / "shared", self.base / "local"

    def test_registered_public_and_bundled_roots_in_order(self):
        public = self.base / "models" / "magi2"
        local = self.base / "plugin" / "models" / "magi2"
        host = SimpleNamespace(models_dir=public.parent,
                               get_folder_paths=Mock(return_value=[self.shared, self.shared, public]))
        with (patch.dict(sys.modules, {"folder_paths": host}),
              patch.object(nodes, "__file__", str(self.base / "plugin" / "nodes.py"))):
            self.assertEqual(nodes._roots(), [self.shared, public, local])
            host.get_folder_paths.side_effect = KeyError("magi2")
            self.assertEqual(nodes._roots(), [public, local])

    def test_complete_copy_wins_over_missing_shard_or_stats(self):
        shared = tiny_checkpoint(self.shared)
        local = tiny_checkpoint(self.local)
        with patch.object(nodes, "_roots", return_value=[self.shared, self.local]):
            self.assertEqual(nodes._path("model", MODEL), shared)
            self.assertEqual(nodes._choices("model"), ([MODEL],))
            for name in (STATS, "model-00020-of-00041.safetensors", "model-00041-of-00041.safetensors"):
                with self.subTest(missing=name):
                    target = shared / name
                    original = target.read_bytes()
                    target.unlink()
                    self.assertIs(nodes.MAGI2ModelLoader.VALIDATE_INPUTS(MODEL), True)
                    (loaded,) = nodes.MAGI2ModelLoader().load(MODEL)
                    self.assertEqual(loaded[0], local)
                    self.assertEqual(len(loaded[2]), 41)
                    self.assertTrue(all(file.parent == local for file in loaded[2]))
                    target.write_bytes(original)
                    self.assertEqual(nodes._path("model", MODEL), shared)

    def test_no_complete_copy_reports_the_missing_file(self):
        shared = tiny_checkpoint(self.shared)
        name = "model-00003-of-00041.safetensors"
        (shared / name).unlink()
        with patch.object(nodes, "_roots", return_value=[self.shared, self.local]):
            self.assertEqual(nodes._shard_score(shared), 0)
            self.assertIn(name, nodes.MAGI2ModelLoader.VALIDATE_INPUTS(MODEL))
            with self.assertRaises(FileNotFoundError):
                nodes._path("model", "../shared/" + MODEL)

    def test_pinned_sizes_take_priority_over_an_earlier_truncated_copy(self):
        shared, local = tiny_checkpoint(self.shared), tiny_checkpoint(self.local)
        entries = [{"path": f"{MODEL}/{f.name}", "source": f.name, "size": f.stat().st_size}
                   for f in local.iterdir()]
        manifest = self.base / "tools" / "int4_r2v.json"
        manifest.parent.mkdir()
        manifest.write_text(json.dumps(entries), encoding="utf-8")
        with (patch.object(nodes, "__file__", str(self.base / "nodes.py")),
              patch.object(nodes, "_roots", return_value=[self.shared, self.local])):
            self.assertEqual(nodes._shard_score(local), 2)
            self.assertEqual(nodes._path("model", MODEL), shared)
            for name in ("model-00005-of-00041.safetensors", "model.safetensors.index.json"):
                with self.subTest(file=name):
                    (shared / name).write_bytes(b"truncated")
                    self.assertEqual(nodes._shard_score(shared), 1)
                    self.assertEqual(nodes._path("model", MODEL), local)
                    self.assertIs(nodes.MAGI2ModelLoader.VALIDATE_INPUTS(MODEL), True)
                    (shared / name).write_bytes((local / name).read_bytes())

    def test_corrupt_header_is_reported_by_validation_with_filename(self):
        shared = tiny_checkpoint(self.shared)
        bad = shared / "model-00004-of-00041.safetensors"
        bad.write_bytes(b"bad")
        with patch.object(nodes, "_roots", return_value=[self.shared]):
            self.assertIn(bad.name, nodes.MAGI2ModelLoader.VALIDATE_INPUTS(MODEL))
            with self.assertRaisesRegex(ValueError, bad.name):
                nodes.MAGI2ModelLoader().load(MODEL)

    def test_progress_source_and_model_source_can_differ(self):
        shared = tiny_checkpoint(self.shared)
        self.local.mkdir()
        # The first directory supplies the transformer. The second has more
        # bytes on disk because its auxiliary components are further along.
        def snapshot(root):
            return dict(root=str(root), received_bytes=10 if root == self.local else 7,
                        description="10/20 GB" if root == self.local else "7/20 GB")

        with (patch.object(nodes, "_roots", return_value=[self.shared, self.local]),
              patch.object(progress, "progress", side_effect=snapshot)):
            (text,) = nodes.MAGI2Status().check()
        self.assertIn(str(self.local), text)
        self.assertIn("10/20 GB", text)
        self.assertIn(str(shared), text)
        self.assertTrue(math.isnan(nodes.MAGI2Status.IS_CHANGED()))

    def test_empty_install_status_and_default_choice(self):
        with (patch.object(nodes, "_roots", return_value=[self.shared]),
              patch.object(progress, "progress") as read):
            self.assertEqual(nodes._choices("model"), ([MODEL],))
            self.assertIn("download", nodes.MAGI2Status().check()[0])
            read.assert_not_called()

    def test_duplicate_fitq_paths_incomplete_copy_and_names(self):
        def create(base):
            parent = base / "MAGI-2-FITQ" / "2.25bpw"
            parent.mkdir(parents=True)
            (parent / nodes.FITQ_MANIFEST).write_text("{}")
            (parent / "config.json").write_text("{}")
            (parent / "audio_latent_stats.safetensors").touch()
            (parent / "core.safetensors").write_bytes(b"o"*11)
            for i in range(2, 38):
                (parent / f"moe_layer_{i:02d}.safetensors").write_bytes(b"m"*12)
            return parent
        a,b = create(self.local), create(self.shared)
        with patch.object(nodes, "_roots", return_value=[self.local, self.shared]):
            self.assertEqual(nodes._path("model",nodes.FITQ_NAME), a)
            # Earlier copy is still receiving layer 37.
            tail = a / "moe_layer_37.safetensors"
            tail.unlink()
            self.assertEqual(nodes._path("model",nodes.FITQ_NAME), b)
            with self.assertRaises(FileNotFoundError):
                nodes._path("model", "../MAGI-2-FITQ/2.25bpw")
        for base in (b,b.parent,self.shared):
            with patch.object(nodes, "_roots", return_value=[base]):
                self.assertEqual(nodes._path("model",nodes.FITQ_NAME), b)
        with (patch.object(nodes, "_models", side_effect=lambda kind: {nodes.FITQ_NAME:b} if kind=="model" else {}),
              patch.object(nodes, "_roots", return_value=[self.shared])):
            options=nodes.MAGI2NativeLoader.INPUT_TYPES()["required"]["model"]
            self.assertEqual(options,([nodes.FITQ_NAME,MODEL],))
            self.assertIsNot(nodes.MAGI2NativeLoader.VALIDATE_INPUTS(MODEL),True)

    def test_all_categories_have_one_t8_prefix(self):
        self.assertEqual(nodes.MAGI2Sampler.CATEGORY, nodes.MAGI2BatchSampler.CATEGORY)
        for name, cls in nodes.NODE_CLASS_MAPPINGS.items():
            with self.subTest(name=name):
                self.assertEqual(cls.CATEGORY.split("/")[:2], ["T8", "MAGI-2"])
                self.assertEqual(cls.CATEGORY.split("/").count("T8"), 1)


class BatchSelection(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(sys.modules, {"comfy.utils": SimpleNamespace(ProgressBar=Mock())}))
        self.device = SimpleNamespace(type="cuda")  # Metadata only. No torch CUDA calls.
        self.prepare = stack.enter_context(patch.object(nodes, "_prepare", return_value=(self.device, Mock())))
        self.headroom = stack.enter_context(patch.object(weights, "_cuda_headroom", return_value=7 * 2**30))
        self.swap = weights.Swap()
        self.plan = stack.enter_context(patch.object(memory, "plan_clip", return_value=self.swap))
        self.sample = stack.enter_context(patch.object(sampler, "sample", side_effect=self._fake_outputs))
        self.inputs = dict(model=(Path("stub"), self.swap, []), text=range(5),
                           width=320, height=192, seconds=1.0, fps=12.5, steps=16, seed=123)

    @staticmethod
    def _fake_outputs(*args, variants, metrics, **kwargs):
        metrics["variants"] = variants
        if variants == 1:
            return "video", "audio"
        return [f"v{i}" for i in range(variants)], [f"a{i}" for i in range(variants)]

    def test_dynamic_variant_values_are_checked_before_device_preparation(self):
        for count in (-1, 0, 1, 13, 2.0, "2", True, None):
            with self.subTest(variants=count), self.assertRaises(ValueError):
                nodes.MAGI2BatchSampler().run(**self.inputs, variants=count)
        with self.assertRaises(ValueError):
            nodes.MAGI2Sampler().run(**self.inputs, variants=2)
        self.prepare.assert_not_called()
        self.sample.assert_not_called()

    def test_incompatible_loader_is_rejected_before_sampling(self):
        self.inputs["model"] = (Path("stub"), object(), [])
        with self.assertRaisesRegex(ValueError, "T8"):
            nodes.MAGI2Sampler().run(**self.inputs)
        self.prepare.assert_not_called()

    def test_small_batches_below_cache_reserve_and_list_shape(self):
        self.assertEqual(nodes.MAGI2BatchSampler.OUTPUT_IS_LIST, (True, False))
        t, a = sampler.lengths(1.0, 12.5)
        per_clip = t * 20 * 12 + a + len(self.inputs["text"])
        for count in (2, 12):
            with self.subTest(variants=count):
                result, report = nodes.MAGI2BatchSampler().run(**self.inputs, variants=count)
                self.plan.assert_called_with(self.swap, per_clip * count, self.device, None)
                self.assertEqual(json.loads(report)["variants"], count)
                self.assertEqual(result, [
                    (f"v{i}", f"a{i}", 12.5, Path("stub") / STATS) for i in range(count)
                ])

    def test_single_sample_output_is_never_a_list(self):
        result, report = nodes.MAGI2Sampler().run(**self.inputs)
        self.assertEqual(result, ("video", "audio", 12.5, Path("stub") / STATS))
        self.assertEqual(json.loads(report)["variants"], 1)
        self.headroom.assert_not_called()

    def test_oversized_batch_accounts_for_reclaimable_vram_only(self):
        self.inputs.update(width=848, height=480, seconds=5.0)
        self.headroom.return_value = 4 * 2**30
        session = Mock()
        self.inputs["model"] += (session,)
        session.retained_gib.return_value = (64, 0)
        with self.assertRaisesRegex(RuntimeError, "GiB"):
            nodes.MAGI2BatchSampler().run(**self.inputs, variants=4)
        self.plan.assert_not_called()
        self.sample.assert_not_called()
        session.retained_gib.return_value = (0, 6)
        result, _ = nodes.MAGI2BatchSampler().run(**self.inputs, variants=4)
        self.assertEqual(len(result), 4)
        self.assertIs(self.sample.call_args.kwargs["session"], session)


if __name__ == "__main__":
    unittest.main()
