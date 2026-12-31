"""Profile the streaming sampler in isolation on a CUDA host.

The input prompt is synthetic. Timings use CUDA events at phase boundaries,
so a GPU waiting for file I/O or dispatch is included in that phase. Staging
time on the worker overlaps other work and must not be added to phase times.
"""
import argparse
from contextlib import ExitStack
import functools
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cuda", action="store_true", required=True)
    p.add_argument("--models-dir", type=Path, default=ROOT / "models/magi2")
    p.add_argument("--layers", type=int, default=5, choices=range(3, 41))
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=352)
    p.add_argument("--seconds", type=float, default=2.)
    p.add_argument("--variants", type=int, default=1)
    p.add_argument("--deterministic", action="store_true",
                   help="Check repeatability. Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before launch.")
    p.add_argument("--io-profile", choices=("system","buffered","windows_nvme"), default="system")
    p.add_argument("--io-window", choices=("auto","standard","exact","wide128","wide256"), default="auto")
    p.add_argument("--expert-policy", choices=("full","routing_light","routing_medium","routing_high"), default="full")
    p.add_argument("--ram-policy", choices=("standard","hot_rows","compressed","rotating_rows"), default="standard")
    p.add_argument("--experts", type=int, default=0)
    p.add_argument("--chunk", type=int, default=0)
    p.add_argument("--ram", type=int, default=0)
    p.add_argument("--vram", type=int, default=0)
    p.add_argument("--kernel", choices=("auto", "unpack", "fused", "approx"), default="auto")
    p.add_argument("--attention", choices=["dense","sage2","sage_triton","sol_balanced","sol_fast","sparse_50","sparse_80","sparse_95",
                                           "qk_int8","qk_int8_50","qk_int8_80","qk_int8_95"], default="dense")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    from dataclasses import replace
    import torch
    if a.deterministic:
        torch.use_deterministic_algorithms(True)
    from backend import stream, weights, memory, sampler
    from backend.t8_io import windows_readinto, windows_readahead_workers, windows_uncached, windows_overlapped
    from backend.t8_ahead import AheadReader
    device = torch.device("cuda:0")
    root = a.models_dir / "MAGI-2-INT4-ConvRot"
    cfg = sampler.config()
    cfg.arch_config.num_layers = a.layers
    files = weights.inspect_checkpoint(root, a.layers)
    gen = torch.Generator().manual_seed(1234)
    text = torch.randn((16, 5120), generator=gen).bfloat16()
    video, audio = sampler.lengths(a.seconds, 12.5)
    rows = video * (a.width // 16) * (a.height // 16) + audio + len(text)
    limits = memory.requested_limits(a.experts, a.chunk, True, True, a.ram, a.vram)
    opts = memory.plan_clip(replace(limits, int4_kernel=a.kernel, attention=a.attention,
                                    io_profile=a.io_profile, io_window=a.io_window, ram_policy=a.ram_policy,
                                    expert_policy=a.expert_policy), rows * a.variants, device)
    report = dict(gpu=torch.cuda.get_device_name(device), settings=vars(opts), deterministic=a.deterministic,
                  readinto=windows_readinto(), readahead=windows_readahead_workers(),
                  overlapped=windows_overlapped(a.io_profile),
                  ahead_mib=(os.getenv("MAGI2_T8_AHEAD_MIB","0") if a.io_profile=="system" else
                             "1152" if windows_overlapped(a.io_profile) else "0"),
                  unbuffered=(windows_uncached() if a.io_profile=="system" else windows_overlapped(a.io_profile)),
                  queue_depth=os.getenv("MAGI2_T8_QUEUE_DEPTH", "2"),
                  cache_plan=os.getenv("MAGI2_T8_CACHE_PLAN","1" if windows_overlapped(a.io_profile)
                                        and a.io_profile=="windows_nvme" else "0"),
                  scope="Synthetic conditioning. GPU timeline includes idle gaps. Phases overlap.",
                  layers=[], stats={})
    events, copies, waits = [], [], []
    primed=[]
    prime=AheadReader.prime
    def priming(reader,*args):
        ok=prime(reader,*args)
        primed.append(len(reader._early))
        return ok

    def timed(label, fn):
        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            if not events:
                return fn(*args, **kwargs)
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            result = fn(*args, **kwargs)
            end.record()
            events.append((label, start, end))
            return result
        return wrapped

    stage = weights.BankReader._stage

    def staging(reader, span):
        tick = perf_counter()
        result = stage(reader, span)
        copies.append(perf_counter() - tick)
        return result

    batches = weights.BankReader.batches

    def waiting(reader, spans):
        source = batches(reader, spans)
        try:
            for _ in spans:
                tick = perf_counter()
                item = next(source)
                waits.append(perf_counter() - tick)
                yield item
                del item
        finally:
            source.close()

    layer = stream.run_layer

    def run_layer(path, i, *args, **kwargs):
        slab = kwargs.get("staging")
        initial = (slab.direct_bytes, slab.read_seconds) if slab else (0, 0)
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        events.append(("total", begin, end))
        result = layer(path, i, *args, **kwargs)
        end.record()
        end.synchronize()
        record = dict(step=1+len(report["layers"])//a.layers, layer=i,
                      consumer_wait_ms=round(sum(waits)*1000,3),
                      primed_batches=sum(primed),stage_requests=len(copies), stage_worker_ms=round(sum(copies)*1000, 3))
        if slab:
            record.update(staged_read_bytes=slab.direct_bytes-initial[0],
                          staged_read_ms=round((slab.read_seconds-initial[1])*1000,3))
        waits.clear()
        primed.clear()
        for phase, left, right in events:
            name = phase + "_ms"
            record[name] = round(record.get(name, 0.) + left.elapsed_time(right), 3)
        print(json.dumps(record), flush=True)
        report["layers"].append(record)
        events.clear()
        copies.clear()
        return result

    with ExitStack() as scope:
        scope.enter_context(patch.object(sampler, "config", return_value=cfg))
        scope.enter_context(patch.object(stream, "run_layer", run_layer))
        scope.enter_context(patch.object(weights.BankReader, "_stage", staging))
        scope.enter_context(patch.object(weights.BankReader, "batches", waiting))
        scope.enter_context(patch.object(AheadReader,"prime",priming))
        for name in ("_load", "_branch_inputs", "_attention", "_mlp", "_experts"):
            scope.enter_context(patch.object(stream, name, timed(name[1:], getattr(stream, name))))
        video, audio = sampler.sample(root, opts, text, a.width, a.height, a.seconds, 12.5, a.steps,
                                      42, device, files=files, variants=a.variants, metrics=report["stats"])
    report["fingerprint"] = [float(x.norm()) for x in (video, audio)]
    report["latent_sha256"] = [hashlib.sha256(x.cpu().contiguous().view(torch.uint8).numpy()).hexdigest()
                               for x in (video,audio)]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
