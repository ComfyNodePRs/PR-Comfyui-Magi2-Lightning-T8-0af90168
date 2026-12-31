import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from backend.memory import fit_limits, requested_limits
from backend.weights import HostCache


class Planning(unittest.TestCase):
    def test_short_clip_expert_cap(self):
        self.assertEqual(fit_limits(requested_limits(), 6251, 40, 24).experts_per_batch, 64)
        self.assertEqual(fit_limits(requested_limits(), 12000, 40, 24).experts_per_batch, 32)
        self.assertEqual(fit_limits(requested_limits(8), 6251, 40, 24).experts_per_batch, 8)

    def test_plan_across_shards(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, MAGI2_T8_CACHE_PLAN="1"):
            files = []
            expert = "block.layers.3.mlp.moe_mlp.W_gate_up"
            other = "block.layers.4.attention.linear_proj"
            for i, prefix in enumerate((expert, other)):
                path = Path(tmp) / f"{i}.safetensors"
                save_file({prefix+".weight": torch.zeros(8, dtype=torch.int8),
                           prefix+".weight_scale": torch.ones(1, dtype=torch.float32),
                           prefix+".comfy_quant": torch.zeros(1, dtype=torch.int8)}, path)
                files.append(path)
            cache = HostCache(0)
            cache.vram_remaining = 16
            cache.plan_int4(files)
            self.assertEqual(cache._gpu_keys, {expert+".weight_scale", other+".weight", other+".weight_scale"})
            self.assertEqual(cache.vram_remaining, 16)
            cache = HostCache(0)
            cache.vram_remaining = 32
            with patch.dict(os.environ, MAGI2_T8_CACHE_PLAN="0"):
                cache.plan_int4(files)
            self.assertIsNone(cache._gpu_keys)
