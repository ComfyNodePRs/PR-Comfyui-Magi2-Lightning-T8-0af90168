"""Compare exact ConvRot launch shapes with shared data and interleaved CUDA events.

Only the kernel and its existing routing table are timed. The synthetic expert
batches omit routing, allocation, I/O, CPU transfers, text encoding and VAE.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile


# BM, BN, BK. All candidates preserve the weight rounding point and 4 warps.
TILES = {"current": (64, 128, 64), "short_k": (64, 128, 32),
         "narrow_n": (64, 64, 64), "tall_m": (128, 64, 32)}
PROJECTIONS = ((4096, 512), (512, 2048))
OPTIONS = dict(num_warps=4, num_stages=3)


def compile_only(arch):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    with tempfile.TemporaryDirectory(prefix="magi2_tune_") as cache:
        os.environ["TRITON_CACHE_DIR"] = cache
        import torch
        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource
        from backend.t8_int4 import _expert_w4_kernel as fn

        types = ["*bf16", "*i8", "*fp32", "*i32", "*bf16", "i32"] + ["constexpr"] * 6
        checks = []
        for n, k in PROJECTIONS:
            for name, (bm, bn, bk) in TILES.items():
                spec = dict(N=n, K=k, BM=bm, BN=bn, BK=bk, SCALE_AFTER_DOT=False)
                src = ASTSource(fn, dict(zip(fn.arg_names, types)), spec,
                                attrs={(i,): [["tt.divisibility", 16]] for i in range(5)})
                obj = triton.compile(src, target=GPUTarget("cuda", arch, 32), options=OPTIONS)
                checks.append(dict(name=name, N=n, K=k, shared_bytes=obj.metadata.shared,
                                   binary_bytes=len(obj.kernel)))
        if torch.cuda.is_initialized():
            raise RuntimeError("CUDA was initialized during offline compile")
        return dict(scope="offline compilation only", arch=arch, triton=triton.__version__,
                    checks=checks, cuda_initialized=False)


def benchmark(args):
    import torch
    from backend import grouped, t8_int4
    if (t8_int4.triton is None or torch.version.hip or not torch.cuda.is_available()
            or torch.cuda.get_device_capability()[0] < 8):
        raise RuntimeError("Requires NVIDIA SM80+ and Triton")

    @torch.inference_mode()
    def case(rows, n, k):
        counts = [rows + (i % 3 - 1) * (rows // 3) for i in range(args.experts)]
        x = torch.randn(sum(counts), k, device="cuda", dtype=torch.bfloat16)
        q = torch.randint(-128, 128, (args.experts, n, k // 2), dtype=torch.int8, device="cuda")
        scale = torch.rand(args.experts, n, device="cuda") / (4 * k**0.5)
        reference = t8_int4.grouped_mm_int4(x, q, scale, counts)
        if not t8_int4.can_use_int4_grouped_mm(x.device, (q, scale)):
            raise RuntimeError("Baseline fell back to unpack")
        out = torch.empty_like(reference)
        tables = {}
        for bm, _, _ in TILES.values():
            if bm in tables:
                continue
            # This benchmark owns the group metadata. Change the stride before
            # building its table so a 128-row tile never crosses experts.
            group = grouped.prepare_groups(counts)
            group.bm = bm
            tables[bm] = group.device_table(x.device)

        def launch(name):
            bm, bn, bk = TILES[name]
            table = tables[bm]
            return t8_int4._expert_w4_kernel[(len(table) * (n // bn),)](
                x, q, scale, table, out, len(table), n, k, bm, bn, bk, False, **OPTIONS)

        metrics = {}
        for name in TILES:
            out.fill_(float("nan"))
            compiled = launch(name)
            error = (out.float() - reference.float()).norm() / reference.float().norm().clamp_min(1e-8)
            if not float(error) < 0.001:
                raise ArithmeticError(f"{name} differs from the current fused kernel, relative L2 {error}")
            metrics[name] = dict(relative_l2=float(error), bitwise_equal=torch.equal(reference, out),
                                 registers=compiled.n_regs, spills=compiled.n_spills,
                                 shared_bytes=compiled.metadata.shared)
        order = list(TILES)
        for _ in range(5):
            for name in order:
                launch(name)
        torch.cuda.synchronize()
        # Rotate the first kernel each round. Reuse a single output buffer so
        # allocator and stream housekeeping affect all launches in the same way.
        events = {name: [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                         for _ in range(args.repeats)] for name in order}
        for i in range(args.repeats):
            offset = i % len(order)
            for name in order[offset:] + order[:offset]:
                start, end = events[name][i]
                start.record()
                launch(name)
                end.record()
        torch.cuda.synchronize()
        times = {name: [start.elapsed_time(end) for start, end in pairs] for name, pairs in events.items()}
        for name, values in times.items():
            ratios = [b / v for b, v in zip(times["current"], values)]
            metrics[name].update(median_ms=statistics.median(values),
                                 speedup=statistics.median(times["current"]) / statistics.median(values),
                                 paired_p25=statistics.quantiles(ratios, n=4)[0])
        return dict(rows=rows, total_rows=sum(counts), N=n, K=k, kernels=metrics)

    torch.manual_seed(113)
    samples = [case(rows, n, k) for rows in args.rows for n, k in PROJECTIONS]
    # A common BM keeps the table reusable across both projections.
    summary = []
    for i in range(0, len(samples), 2):
        pair = samples[i:i + 2]
        times = {name: sum(p["kernels"][name]["median_ms"] for p in pair) for name in TILES}
        summary.append(dict(rows=pair[0]["rows"], best=min(times, key=times.get),
                            combined_speedup={name: times["current"] / v for name, v in times.items()}))
    return dict(scope="GPU-resident exact INT4 expert kernels only, prebuilt tile tables, no allocation or I/O",
                gpu=torch.cuda.get_device_name(), triton=t8_int4.triton.__version__, torch=torch.__version__,
                experts=args.experts, repeats=args.repeats, summary=summary, samples=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cuda", action="store_true", help="Run the GPU comparison")
    mode.add_argument("--compile-only", action="store_true", help="Offline Triton compiler check")
    parser.add_argument("--arch", type=int, default=120, help="Offline compile target")
    parser.add_argument("--experts", type=int, choices=range(1, 129), default=32)
    parser.add_argument("--rows", type=int, nargs="+", default=[50, 96, 192, 256, 384, 512])
    parser.add_argument("--repeats", type=int, default=32)
    args = parser.parse_args()
    if min(args.rows) < 34 or max(args.rows) * args.experts > 65536 or args.repeats < 4:
        parser.error("Use >=34 rows, <=65536 total rows and >=4 repeats")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    report = compile_only(args.arch) if args.compile_only else benchmark(args)
    print(json.dumps(dict(tiles=TILES, launch=OPTIONS, **report), indent=2))


if __name__ == "__main__":
    main()
