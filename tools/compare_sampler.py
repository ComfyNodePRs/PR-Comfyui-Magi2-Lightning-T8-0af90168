"""Compare the unmodified wrapper with T8, using identical weights, noise and prompt features.

Defaults to an offline CPU check of the adapters and first two dense layers.
Use --layers 40 --prompt ... for a complete sampler benchmark with Qwen.
The benchmark excludes Qwen encoding, VAE decode and video output.
"""
import argparse
from importlib import import_module, util
import json
import os
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load(folder, prefix):
    spec = util.spec_from_file_location(prefix, folder / "backend" / "__init__.py")
    mod = util.module_from_spec(spec)
    sys.modules[prefix] = mod
    spec.loader.exec_module(mod)
    for child in ("weights", "sampler", "memory"):
        import_module(f"{prefix}.{child}")
    return mod


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", type=Path, default=ROOT / ".research/wrapper")
    p.add_argument("--models-dir", type=Path, default=ROOT / "models/magi2")
    p.add_argument("--cuda", action="store_true", help="Explicitly opt into CUDA")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--layers", type=int, default=2, choices=range(1, 41))
    p.add_argument("--variants", type=int, default=2, choices=range(1, 13))
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--height", type=int, default=64)
    p.add_argument("--seconds", type=float, default=.4)
    p.add_argument("--fps", type=float, default=12.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prompt", help="Use actual Qwen features instead of synthetic inputs")
    p.add_argument("--kernel", choices=["unpack", "auto", "fused", "approx"], default="auto")
    p.add_argument("--attention", choices=["dense","sage2","sage_triton","sol_balanced","sol_fast","sparse_50","sparse_80","sparse_95",
                                           "qk_int8","qk_int8_50","qk_int8_80","qk_int8_95"], default="dense")
    p.add_argument("--ram-cache-gb", type=int, default=-1)
    p.add_argument("--vram-cache-gb", type=int, default=-1)
    p.add_argument("--experts", type=int, default=0)
    p.add_argument("--chunk", type=int, default=0)
    p.add_argument("--no-prefetch", action="store_true")
    p.add_argument("--keep-cache", action="store_true",
                   help="Reuse the loader cache between seeds within each measured round")
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if not a.cuda:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    if (a.repeat < 1 or a.warmup < 0 or a.steps < 1 or a.threads < 1 or a.experts < 0 or
            min(a.width, a.height) < 32 or a.width % 16 or a.height % 16):
        p.error("Invalid iteration count, dimensions or thread/expert limit")
    import torch
    torch.set_num_threads(a.threads)
    dev = torch.device("cuda:0" if a.cuda else "cpu")
    ref = load(a.upstream, "reference_magi")
    t8 = load(ROOT, "current_magi")
    root = a.models_dir / "MAGI-2-INT4-ConvRot"
    files = t8.weights.inspect_checkpoint(root, a.layers)
    if a.prompt:
        encoder = import_module("current_magi.text")
        text = encoder.encode_text(a.models_dir / "Qwen3.5-27B-Q4_K_M.gguf", a.prompt, dev,
                                   roots=[a.models_dir])
    else:
        text = torch.randn((4, 5120), generator=torch.Generator().manual_seed(1234)).bfloat16()
    video, audio = t8.sampler.lengths(a.seconds, a.fps)
    rows = video * (a.width // 16) * (a.height // 16) + audio + len(text)
    # Both engines use the same memory limits, even when a packed run is larger.
    requested = t8.memory.requested_limits(a.experts, a.chunk, not a.no_prefetch, True,
                                            a.ram_cache_gb, a.vram_cache_gb)
    standing = import_module("current_magi.session").WeightSession() if a.keep_cache else None
    opts = t8.memory.plan_clip(requested, rows * a.variants, dev, session=standing)
    native = import_module("current_magi.t8_native")
    io = import_module("current_magi.t8_io")
    options = vars(opts).copy()
    options.pop("int4_kernel")
    options.pop("attention")
    result = dict(scope="sampler only" if a.layers == 40 else "partial layers only",
                  device=torch.cuda.get_device_name(dev) if a.cuda else "cpu",
                  torch=torch.__version__, layers=a.layers, steps=a.steps, rows_per_seed=rows,
                  conditioning="Qwen" if a.prompt else "synthetic", variants=a.variants,
                  shape=[a.width, a.height, a.seconds, a.fps], seed=a.seed, threads=a.threads,
                  native_cpu_library=not a.cuda and native._library() is not None, keep_cache=a.keep_cache,
                  win_readinto=io.windows_readinto(), win_uncached=io.windows_uncached(),
                  queue_depth=os.getenv("MAGI2_T8_QUEUE_DEPTH","2"),
                  cache_plan=os.getenv("MAGI2_T8_CACHE_PLAN","0"),
                  kernel_requested=a.kernel, attention=a.attention, options=options, warmup=a.warmup, rounds=[])

    def run(engine, packed):
        cfg = engine.sampler.config()
        cfg.arch_config.num_layers = a.layers
        # No layer is replaced. For a partial run, only the first N layers
        # are visited; the post-adapter output is solely a numerical probe.
        kwargs = {"int4_kernel": a.kernel, "attention": a.attention} if packed else {}
        swap = engine.weights.Swap(**options, **kwargs)
        session = import_module(engine.__name__ + ".session").WeightSession() if a.keep_cache else None
        stats, outputs = {}, []
        if a.cuda:
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
        start = time.perf_counter()
        with patch.object(engine.sampler, "config", return_value=cfg):
            for j in range(1 if packed else a.variants):
                extra = dict(variants=a.variants, metrics=stats) if packed else {}
                outputs.append(engine.sampler.sample(
                    root, swap, text, a.width, a.height, a.seconds, a.fps, a.steps,
                    (a.seed+j) % 2**64, dev, files=files, session=session,
                    progress=lambda i, total: print(
                        f"pass {i//a.layers}/{total//a.layers}, {time.perf_counter()-start:.1f}s",
                        file=sys.stderr, flush=True) if i % a.layers == 0 else None, **extra))
        if a.cuda:
            torch.cuda.synchronize(dev)
        elapsed = time.perf_counter() - start
        if not packed or a.variants == 1:
            outputs = tuple(torch.stack(x) for x in zip(*outputs))
        else:
            outputs = outputs[0]
        return outputs, dict(elapsed=elapsed, peak_allocated=torch.cuda.max_memory_allocated(dev)
                             if a.cuda else None, stats=stats)

    for i in range(-a.warmup, a.repeat):
        measured = {}
        for name in (["baseline", "t8"] if i % 2 == 0 else ["t8", "baseline"]):
            print(f"round {i + 1}: {name}", file=sys.stderr, flush=True)
            measured[name] = run(ref if name == "baseline" else t8, name == "t8")
        if i < 0:
            continue
        metrics = {name: pair[1] for name, pair in measured.items()}
        for kind, x, y in zip(("video", "audio"), measured["baseline"][0], measured["t8"][0]):
            metrics[kind] = dict(max_abs=(x-y).abs().max().item(),
                                 relative_l2=((x-y).norm() / x.norm().clamp_min(1e-12)).item())
        result["rounds"].append(metrics)
    for name in ("baseline", "t8"):
        result[name + "_median_s"] = statistics.median(x[name]["elapsed"] for x in result["rounds"])
    key = "throughput_ratio" if a.variants > 1 else "single_latency_ratio"
    result[key] = result["baseline_median_s"] / result["t8_median_s"]
    result["cuda_initialized"] = torch.cuda.is_initialized()
    payload = json.dumps(result, indent=2, allow_nan=False)
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
