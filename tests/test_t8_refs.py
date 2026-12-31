"""CPU regressions for the T8 multi-reference nodes, using real MAGI-2 groups."""
from __future__ import annotations

import importlib
from fractions import Fraction
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest

import torch


# Mirror ComfyUI's package-relative imports without requiring a running host.
_pkg = ModuleType("_magi_t8_refs_test")
_pkg.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[_pkg.__name__] = _pkg
nodes = importlib.import_module(_pkg.__name__ + ".t8_refs")
refs = importlib.import_module(_pkg.__name__ + ".backend.references")


def images(n=1, value=0.4):
    return torch.full((n, 24, 32, 3), value, dtype=torch.float32)


def audio(seconds=2.0):
    signal = torch.linspace(-0.2, 0.2, round(seconds * 8000))
    return {"waveform": torch.stack([signal, -signal])[None], "sample_rate": 8000}


class Video:
    def __init__(self, n=25):
        self.calls = 0
        self.components = SimpleNamespace(images=images(n), audio=audio(), frame_rate=Fraction(25, 2))

    def get_components(self):
        self.calls += 1
        return self.components


class MultiReferenceTests(unittest.TestCase):
    def test_partner_groups_and_order(self):
        node=nodes.T8MAGI2ReferenceInputs()
        self.assertEqual(len(node.INPUT_TYPES()["optional"]),20)
        groups,prompt,report=node.convert("@Video1拍摄@Image2和@Image3，配@Audio1",
            audio_5=audio(),image_10=images(1,.6),video_5=Video(),image_3=images(2))
        self.assertEqual(prompt,"ref_4拍摄ref_2和ref_3，配ref_5")
        self.assertEqual([g.kind for g in groups.groups],["image","image","image","video","audio"])
        self.assertIsNotNone(groups.groups[3].audio)
        self.assertIn("ref_5",report)
        self.assertGreater(groups.groups[2].image.mean(),groups.groups[1].image.mean())
        groups,prompt,_=node.convert("@Image10 @Video5 @Audio5",include_video_audio=False,
            **{f"image_{i}":images() for i in range(1,11)},
            **{f"video_{i}":Video() for i in range(1,6)},
            **{f"audio_{i}":audio() for i in range(1,6)})
        self.assertEqual(prompt,"ref_10 ref_15 ref_20")
        self.assertTrue(all(g.audio is None for g in groups.groups if g.kind=="video"))
        for content,kwargs in [("@Audio1",dict(video_2=Video())),("@Image3",dict(image_5=images(2))),
                               ("@Image1",dict(image_11=images())),(" ",dict(image_1=images()))]:
            with self.assertRaises(ValueError):node.convert(content,**kwargs)

    def setUp(self):
        self.assemble = nodes.T8MAGI2MultiReference().assemble
        self.resolve = nodes.T8MAGI2ReferencePrompt().resolve
        self.preview = nodes.T8MAGI2ReferencePreview().preview

    def test_sockets(self):
        self.assertEqual(set(nodes.NODE_CLASS_MAPPINGS), set(nodes.NODE_DISPLAY_NAME_MAPPINGS))
        for cls in nodes.NODE_CLASS_MAPPINGS.values():
            self.assertTrue(callable(getattr(cls(), cls.FUNCTION)))
            self.assertEqual(len(cls.RETURN_TYPES), len(cls.RETURN_NAMES))
            schema = cls.INPUT_TYPES()
            if cls is nodes.T8MAGI2ReferenceInputs:
                self.assertEqual(cls.RETURN_TYPES,("MAGI2_REFERENCES","STRING","STRING"))
                self.assertEqual([p[0]for p in schema["optional"].values()],
                                 ["IMAGE"]*10+["VIDEO"]*5+["AUDIO"]*5)
                continue
            self.assertEqual({**schema["required"], **schema.get("optional", {})}["references"][0],
                             "MAGI2_REFERENCES")

    def test_default_order_and_chain_preserve_upstream(self):
        initial = refs.append_audio_reference(audio())
        bundle, report = self.assemble(
            references=initial, video_2=Video(), audio_1=audio(),
            image_6=images(1, 1.0), image_2=images(2, 0.0),
        )
        self.assertEqual(len(initial), 1)
        self.assertIs(initial.groups[0], bundle.groups[0])
        self.assertEqual([g.kind for g in bundle.groups], ["audio", "image", "image", "image", "video", "audio"])
        self.assertEqual([g.image.mean() for g in bundle.groups[1:4]], [0, 0, 255])
        self.assertIn("ref_2 / figure_1", report)
        self.assertIn("image_2[2]", report)
        self.assertIn("ref_6 / audio_2", report)
        self.assertTrue(bundle.groups[4].audio.own_track)
        self.assertIs(self.assemble(references=bundle)[0], bundle)

    def test_explicit_order_and_paired_audio(self):
        bundle, report = self.assemble(
            " V2，i2、 a1 v1 ", False, image_2=images(2), video_1=Video(), video_2=Video(),
            track_2=audio(2.5), audio_1=audio(),
        )
        self.assertEqual([g.kind for g in bundle.groups], ["video", "image", "image", "audio", "video"])
        self.assertFalse(bundle.groups[0].audio.own_track)
        self.assertAlmostEqual(bundle.groups[0].audio_seconds, 2.5)
        self.assertIsNone(bundle.groups[4].audio)
        self.assertEqual(refs.split_groups(bundle.groups)[-1], [0, -1])
        self.assertIn("外接音轨", report)
        self.assertIn("ref_4 / audio_1", report)

    def test_bad_inputs_rejected_before_expensive_video_decode(self):
        video = Video()
        for bad in ("i1", "v1,i1,i1", "i2,v1", "v1 i1 a1", ","):
            with self.subTest(order=bad), self.assertRaisesRegex(ValueError, "order"):
                self.assemble(order=bad, video_1=video, image_1=images())
        with self.assertRaisesRegex(ValueError, "track_2"):
            self.assemble(video_1=video, track_2=audio())
        with self.assertRaisesRegex(ValueError, "50"):
            self.assemble(order="v1,i1", video_1=video, image_1=images(51))
        self.assertEqual(video.calls, 0)
        with self.assertRaises(ValueError):
            self.assemble()
        with self.assertRaises(TypeError):
            self.assemble(references=object())
        with self.assertRaisesRegex(ValueError, "audio_2"):
            self.assemble(audio_2=audio(0.5))
        with self.assertRaisesRegex(ValueError, "video_1"):
            self.assemble(video_1=Video(8))

    def test_aliases_and_chinese_boundaries(self):
        bundle, _ = self.assemble("v1,a2,i6", audio_2=audio(), video_1=Video(), image_6=images(2))
        original = "把@图1放到@视频1，再用@音频1配音。@图片2跟随@参考2。\n@Image1 @Video01 @Audio1 @rEf2"
        resolved, report = self.resolve(bundle, original)
        self.assertEqual(resolved, "把ref_3放到ref_1，再用ref_2配音。ref_4跟随ref_2。\nref_3 ref_1 ref_2 ref_2")
        self.assertNotIn("未在提示词", report)
        self.assertEqual(self.resolve(bundle, "figure_2参考video_1，audio_1\nref_4")[0],
                         "ref_4参考ref_1，ref_2\nref_4")
        plain = "person@image1.net @@video2 a_ref_77 ref_88suffix"
        self.assertEqual(self.resolve(bundle, plain)[0], plain)

    def test_missing_and_unused_are_different(self):
        bundle, _ = self.assemble(image_2=images(), video_1=Video())
        normalized, report = self.resolve(bundle, "@图1")
        self.assertEqual(normalized, "ref_1")
        self.assertIn("未在提示词中点名，仍参与编码 ref_2", report)
        for bad in ("@音频1", "@图2", "@Video0", "ref_3", "figure_2", "audio_1", "@Ref9"):
            with self.subTest(alias=bad), self.assertRaisesRegex(ValueError, "未连接"):
                self.resolve(bundle, bad)
        normalized, report = self.resolve(bundle, "@图1 @音频1", False)
        self.assertEqual(normalized, "ref_1 @音频1")
        self.assertIn("未连接", report)

    def test_preview_cpu_layout_and_waveform(self):
        video = Video()
        bundle, _ = self.assemble(image_1=images(3, 1.0), video_2=video, audio_2=audio())
        preview, report = self.preview(bundle)
        self.assertEqual(preview.device.type, "cpu")
        self.assertEqual(preview.dtype, torch.float32)
        self.assertEqual(tuple(preview.shape), (1, 384, 1152, 3))
        self.assertGreaterEqual(float(preview.min()), 0)
        self.assertLessEqual(float(preview.max()), 1)
        self.assertEqual(float(preview[0, 100, 144, 0]), 1.0)
        self.assertGreater(float(preview[0, 302, 15, 1]), 0.7)
        self.assertIn("ref_5 / audio_1", report)
        self.assertEqual(video.calls, 1)


if __name__ == "__main__":
    unittest.main()
