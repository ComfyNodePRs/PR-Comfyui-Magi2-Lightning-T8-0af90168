"""CPU checks of per-clip LoRA on streamed BF16 and packed ConvRot layers."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import torch

from backend import magi2 as m, stream, t8_lora_runtime as runtime
from backend.magi2_config import ModelConfig, MoEConfig
from backend.weights import HostCache, Swap, rotate


class _Handle(dict):
    get_tensor = dict.__getitem__


def _case(module, prefix, rotated=True):
    """Create zero base matrices and an independent unrotated, merged oracle."""
    gen = torch.Generator(device="cpu").manual_seed(582)
    for name, p in module.named_parameters():
        if name.endswith("sinks") or name.endswith("linear_g.weight"):
            p.normal_(0, 0.12, generator=gen)
        elif "norm" not in name:
            p.zero_()
    model = deepcopy(module)
    data = _Handle({prefix + k: v.clone() for k, v in module.state_dict().items()})
    patches = {}
    for name, layer in module.named_modules():
        if not isinstance(layer, m.GroupedLinear) or layer.weight.dtype != torch.bfloat16:
            continue
        key = prefix + name + ".weight"
        groups, rows, cols = layer.num_modality, layer.out_features, layer.in_features
        if rotated:
            data[key] = torch.zeros(groups * rows, cols // 2, dtype=torch.int8)
            data[key[:-7] + ".weight_scale"] = torch.ones(groups * rows)
            data[key[:-7] + ".comfy_quant"] = torch.tensor(list(b'{"format":"convrot_w4a4"}'),
                                                             dtype=torch.uint8)
        # Independent modality factors on the first projection, flattened
        # factors on the second. Select original input channels before B.
        separate = groups > 1 and ("gate_up" in name or "linear_qkv" in name)
        a = torch.eye(cols)[::cols // 4].contiguous()
        if separate:
            a = torch.stack([a.roll(7 * i, dims=1) for i in range(groups)])
        b = torch.randn(groups * rows, 4, generator=gen).bfloat16().float() * 0.25
        if separate:
            b = b.view(groups, rows, 4)
        scale = -0.5 if "down" in name or "proj" in name else 1.0
        patches[key] = ((a, b, scale),)
        layer.weight.copy_((b @ a).reshape_as(layer.weight) * scale)
    stream._load(data, model, prefix, "cpu")
    return model, patches


def _tokens(n, d=256):
    gen = torch.Generator(device="cpu").manual_seed(119)
    return torch.randn(n, d, generator=gen).sign().bfloat16()


class StreamingLoRA(unittest.TestCase):
    def assert_matches_merged(self, actual, expected):
        # The BF16 rounding points differ between a single merged GEMM and
        # separate low-rank projections.
        self.assertGreater(expected.float().norm().item(), 0.0)
        error = (actual.float() - expected.float()).norm() / expected.float().norm()
        self.assertLess(error.item(), 0.018)

    @torch.inference_mode()
    def test_nonzero_int4_base_uses_original_lora_basis(self):
        gen = torch.Generator(device="cpu").manual_seed(85)
        prefix = "block.layers.2.mlp."
        key = prefix + "merge_linear.weight"
        model = torch.nn.Module()
        model.merge_linear = m.GroupedLinear(512, 32)
        packed = torch.randint(-128, 128, (32, 256), generator=gen, dtype=torch.int8)
        before = packed.clone()
        handle = _Handle({
            key: packed, key + "_scale": torch.full((32,), 0.001),
            key[:-7] + ".comfy_quant": torch.tensor(list(b'{"format":"convrot_w4a4"}'), dtype=torch.uint8),
        })
        stream._load(handle, model, prefix, "cpu")
        x = torch.randn(5, 512, generator=gen).bfloat16()
        a = torch.randn(4, 512, generator=gen) / 16
        b = torch.randn(32, 4, generator=gen)
        base = model.merge_linear(x, 2)
        expected = (x.float() @ a.T @ b.T) * -0.25
        with runtime.use_loras({key: ((a, b, -0.25),)}):
            actual = model.merge_linear(x, 2)
            pre = model.merge_linear(rotate(x), 2, rotated=True)
        self.assert_matches_merged(actual.float() - base.float(), expected)
        torch.testing.assert_close(pre, actual, atol=0, rtol=0)
        torch.testing.assert_close(packed, before, atol=0, rtol=0)
        with (runtime.use_loras({key: ((a, b, 0.0),)}),
              patch.object(runtime, "rotate", side_effect=AssertionError("inactive adapter"))):
            torch.testing.assert_close(model.merge_linear(x, 2), base, atol=0, rtol=0)

    @torch.inference_mode()
    def test_scope_stack_scaling_and_cache_isolation(self):
        key = "block.layers.2.mlp.split_linear.weight"
        base = torch.nn.Module()
        base.split_linear = m.GroupedLinear(256, 16)
        handle = _Handle({key: torch.eye(256, dtype=torch.bfloat16)[:16].contiguous()})
        cache = HostCache(0)
        cache.tensors[key] = handle[key]
        cache.frozen = True
        before = handle[key].clone()
        stream._load(handle, base, "block.layers.2.mlp.", "cpu", cache)
        x = _tokens(5)
        expected = x[:, :16].clone()
        a = torch.eye(256)[:1]
        b = torch.ones(16, 1)
        entries = ((a, b, 0.5), (a.roll(1, 1), b, -0.125), (a, b, 0.0))
        stats, inactive = {}, {}
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            with runtime.use_loras({key: entries}, stats):
                result = base.split_linear(x, 2)
                torch.testing.assert_close(result, expected + x[:, :1] * 0.5 - x[:, 1:2] * 0.125)
                with runtime.use_loras({}, inactive):
                    torch.testing.assert_close(base.split_linear(x, 2), expected)
                torch.testing.assert_close(base.split_linear(x, 2), result)
                raise RuntimeError("cancelled")
        self.assertEqual(stats["lora_projections"], 12)
        self.assertEqual(inactive["lora_projections"], 0)
        torch.testing.assert_close(base.split_linear(x, 2), expected)
        torch.testing.assert_close(cache.tensors[key], before, rtol=0, atol=0)
        self.assertIs(cache.tensors[key], handle[key])

    @torch.inference_mode()
    def test_attention_modality_gqa_and_fast_projection(self):
        cfg = ModelConfig(hidden_size=256, head_dim=64, num_heads_q=4, num_heads_kv=2)
        for groups, rotated, labels in ((3, True, [1, 0, 2, 2, 0, 0]),
                                        (3, False, [2, 0, 2, 0, 0]),
                                        (1, False, [0, 0, 0, 1, 2, 2])):
            with self.subTest(groups=groups, rotated=rotated):
                original = m.Attention(cfg, groups)
                model, patches = _case(original, "block.layers.0.attention.", rotated)
                n = len(labels)
                x = _tokens(n)
                ctx = m.ForwardContext(torch.tensor(labels), n)
                theta = torch.arange(n * 16).view(n, 16).float() / 16
                rope = torch.cat((theta.sin(), theta.cos()), dim=1)
                expected = original(x, rope, ctx)

                def fused(attended, gates):
                    attended.copy_(attended.float() * gates[:, :, None])
                    return True

                stats = {}
                with (runtime.use_loras(patches, stats),
                      patch.object(stream, "fast_attn_gate_mul_inplace", side_effect=fused) as fast):
                    out = stream._attention(model, x.clone(), rope, ctx, Swap(token_chunk=2))
                self.assertEqual(fast.call_count, int(groups == 1))
                for got, want in zip(out.split(ctx.sizes), expected.split(ctx.sizes)):
                    if len(got):
                        self.assert_matches_merged(got, want)
                chunks = sum((size + 1) // 2 for size in ctx.sizes)
                self.assertEqual(stats["lora_projections"], chunks + (3 if groups == 1 else chunks))

    @torch.inference_mode()
    def test_dense_ffn_missing_middle_modality(self):
        original = m.MLP(256, 256, 3)
        model, patches = _case(original, "block.layers.1.mlp.")
        ctx = m.ForwardContext(torch.tensor([0, 0, 0, 2, 2]), 5)
        x = _tokens(5)
        expected = original(x, ctx)
        stats = {}
        with runtime.use_loras(patches, stats):
            out = stream._mlp(model, x.clone(), ctx, Swap(token_chunk=2), lambda: None)
        self.assertEqual(stats["lora_projections"], 6)
        self.assert_matches_merged(out, expected)

    @torch.inference_mode()
    def test_moe_split_merge_shared_and_additive_modality_ffn(self):
        config = MoEConfig(num_experts=2, top_k=1, num_heads=2, expert_intermediate_size=16,
                           shared_expert_intermediate_size=256, modality_specific_expert_intermediate_size=256,
                           split_merge_intermediate_size=256)
        original = m.MoELayer(ModelConfig(hidden_size=256, moe_config=config))
        model, patches = _case(original, "block.layers.2.mlp.")
        ctx = m.ForwardContext(torch.tensor([0, 0, 0, 1, 2, 2]), 6)
        x = _tokens(6)
        # Isolate the six 2D projections. Routed expert banks are unchanged.
        original.moe_mlp = torch.nn.Identity()
        expected = original(x, ctx)
        stats = {}
        with (runtime.use_loras(patches, stats),
              patch.object(stream, "_experts", side_effect=lambda _, z, *a, **kw: z),
              patch.object(runtime, "rotate", wraps=rotate) as transform):
            for mode in ("unpack", "fused"):
                opts = Swap(token_chunk=2, int4_kernel=mode)
                out = stream._mlp(model, x.clone(), ctx, opts, lambda: None)
                self.assert_matches_merged(out, expected)
            self.assertEqual(transform.call_count, 6)
        # Four shared projections use three chunks, two grouped projections
        # use four chunks, for both pre-rotated and separate rotation paths.
        self.assertEqual(stats["lora_projections"], 40)


if __name__ == "__main__":
    unittest.main()
