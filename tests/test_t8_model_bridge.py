"""CPU contract tests for ComfyUI model-only LoRA loading without a host."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from backend.t8_lora import shapes
from backend.t8_model_bridge import append_to_comfy, from_comfy, to_comfy


KEY = "block.layers.0.attention.linear_qkv.weight"
FULL = "diffusion_model." + KEY


class _NativePatcher:
    """Just the native clone/patch storage contract exercised by the loader."""

    def __init__(self, model, load_device, offload_device):
        self.model = model
        self.load_device = load_device
        self.offload_device = offload_device
        self.patches = {}
        self.attachments = {}

    def clone(self):
        other = type(self)(self.model, self.load_device, self.offload_device)
        other.patches = {k: v[:] for k, v in self.patches.items()}
        other.attachments = self.attachments.copy()
        return other

    def set_attachments(self, key, attachment):
        self.attachments[key] = attachment

    def add_patches(self, patches, strength_patch=1.0, strength_model=1.0):
        added = []
        for key, adapter in patches.items():
            if key in self.model.state_dict():
                self.patches.setdefault(key, []).append(
                    (strength_patch, adapter, strength_model, None, None)
                )
                added.append(key)
        return added


class ModelBridgeTests(unittest.TestCase):
    def setUp(self):
        self.loaded = (Path("no-checkpoint"), object(), (), object())
        module = SimpleNamespace(ModelPatcher=_NativePatcher)
        with patch.dict(sys.modules, {"comfy.model_patcher": module}):
            self.base = to_comfy(self.loaded)
        out, width, self.groups = shapes()[KEY]
        self.a = torch.ones(2, width)
        self.b = torch.full((out, 2), 2.)

    def adapter(self, alpha=4.0):
        return SimpleNamespace(name="lora", weights=(self.b, self.a, alpha, None, None, None))

    def test_cpu_key_shell_preserves_handle_with_no_model_storage(self):
        self.assertIsInstance(self.base, _NativePatcher)
        self.assertEqual(self.base.load_device, torch.device("cpu"))
        self.assertEqual(self.base.offload_device, torch.device("cpu"))
        shell = self.base.model
        self.assertEqual(shell.model_config.unet_config, {})
        state = shell.state_dict()
        self.assertEqual(set(state), {"diffusion_model." + key for key in shapes()})
        self.assertEqual(sum(v.nbytes for v in state.values()), 0)
        self.assertFalse(list(shell.parameters()))
        state.clear()
        self.assertIn(FULL, shell.state_dict())
        self.assertEqual(from_comfy(self.base), (self.loaded, {}))

    def test_modern_adapter_legacy_tuple_stacking_and_clone_isolation(self):
        first = self.base.clone()
        self.assertEqual(first.add_patches({FULL: self.adapter()}, 0.75), [FULL])
        first.set_attachments("lora_metadata", {"author": "test"})
        second = first.clone()
        second.add_patches({FULL: ("lora", (self.b, self.a, None, None))}, -0.5)
        loaded, stack = from_comfy(second)
        self.assertIs(loaded, self.loaded)
        self.assertIsInstance(stack[KEY], tuple)
        self.assertEqual([scale for a, b, scale in stack[KEY]], [1.5, -0.5])
        for a, b, _ in stack[KEY]:
            self.assertTrue(torch.equal(a, self.a))
            self.assertTrue(torch.equal(b, self.b))
        self.assertEqual(len(from_comfy(first)[1][KEY]), 1)
        self.assertEqual(from_comfy(self.base)[1], {})

    def test_per_modality_pairs_and_short_patch_records(self):
        n = self.groups
        self.assertEqual(n, 3)
        a = self.a.unsqueeze(0).repeat(n, 1, 1)
        b = self.b.view(n, -1, 2)
        self.base.patches[FULL] = [(-1., ("lora", (b, a, 6.)), 1.)]
        (down, up, scale), = from_comfy(self.base)[1][KEY]
        self.assertTrue(torch.equal(down, a))
        self.assertTrue(torch.equal(up, b))
        self.assertEqual(scale, -3.)

    def test_append_raw_in_middle_of_native_stack(self):
        self.base.add_patches({FULL: self.adapter()}, .6)
        self.base.set_attachments("custom", "kept")
        model=append_to_comfy(self.base, {KEY: ((self.a,self.b,-.33),)})
        model.add_patches({FULL: self.adapter()}, .1)
        self.assertEqual([x[2] for x in from_comfy(model)[1][KEY]], [1.2,-.33,.2])
        self.assertEqual([x[2] for x in from_comfy(self.base)[1][KEY]], [1.2])
        self.assertEqual(model.attachments["custom"], "kept")
        silent=append_to_comfy(self.base, {KEY: ((self.a,self.b,0.),)})
        self.assertEqual(len(from_comfy(silent)[1][KEY]),1)
        with self.assertRaises(TypeError):
            append_to_comfy(object(),{KEY: ((self.a,self.b,.7),)})
        with self.assertRaises(ValueError):
            append_to_comfy(model,{})
        with self.assertRaises(ValueError):
            append_to_comfy(model,{"bad": ((self.a,self.b,.7),)})

    def test_old_adapter_object_and_explicit_zero_alpha(self):
        class LoRAAdapter:
            weights = (self.b, self.a, 0., None, None)

        self.base.add_patches({FULL: LoRAAdapter()}, -2.)
        self.assertEqual(from_comfy(self.base)[1][KEY][0][2], 0.)

    def test_zero_strength_is_a_noop_but_empty_load_is_rejected(self):
        self.base.add_patches({FULL: self.adapter()}, 0.)
        self.assertEqual(from_comfy(self.base)[1], {})
        self.base.add_patches({FULL: self.adapter()})
        clone = self.base.clone()
        with self.assertRaisesRegex(ValueError, "diffusion_model"):
            clone.add_patches({}, 1.)
        self.assertEqual(len(from_comfy(self.base)[1][KEY]), 1)

    def test_foreign_models_and_unsupported_patches_are_rejected(self):
        with self.assertRaises(TypeError):
            from_comfy(SimpleNamespace(model=object(), patches={}))
        for key, adapter in (
            ("diffusion_model.not_supported.weight", self.adapter()),
            ((FULL, (0, 0, 2)), self.adapter()),
            (FULL, ("diff", (self.a,))),
            (FULL, SimpleNamespace(name="loha", weights=())),
            (FULL, ("lora", (self.b, self.a, None, self.a))),
            (FULL, ("lora", (self.b, self.a, None, None, self.a))),
            (FULL, ("lora", (self.b, self.a, None, None, None, [2, 2]))),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.base.add_patches({key: adapter})
        self.assertFalse(self.base.patches)

    def test_patches_are_rechecked_before_sampling(self):
        for tail in ((0.5, None, None), (1., (0, 0, 1), None), (1., None, abs)):
            self.base.patches[FULL] = [(1., self.adapter(), *tail)]
            with self.subTest(tail=tail), self.assertRaises(ValueError):
                from_comfy(self.base)
        self.base.patches[FULL] = [(1., ("lora", (self.b, self.a[:, :-1])), 1.)]
        with self.assertRaises(ValueError):
            from_comfy(self.base)
        self.base.patches[FULL] = [(1., self.adapter(float("inf")), 1.)]
        with self.assertRaises(ValueError):
            from_comfy(self.base)
        self.a[0, 0] = float("nan")
        self.base.patches[FULL] = [(1., self.adapter(), 1.)]
        with self.assertRaises(ValueError):
            from_comfy(self.base)


if __name__ == "__main__":
    unittest.main()
