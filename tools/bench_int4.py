"""Offline Triton compiler check or opt-in synthetic GPU microbenchmark."""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile


def compile_only(architectures):
    """Check code generation using Triton 3.4's AST API without a device or model."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    with tempfile.TemporaryDirectory(prefix="magi2_compile_") as cache:
        os.environ["TRITON_CACHE_DIR"] = cache
        import torch
        import triton
        from triton.compiler import ASTSource
        from triton.backends.compiler import GPUTarget
        from backend.t8_int4 import _expert_w4_kernel as fn

        signature = dict(zip(fn.arg_names, ["*bf16", "*i8", "*fp32", "*i32", "*bf16", "i32"]
                             + ["constexpr"] * 6))
        checks = []
        for arch in architectures:
            for n, k in ((4096, 512), (512, 2048)):
                for bm in (32, 64):
                    for defer in (False, True):
                        spec = dict(N=n, K=k, BM=bm, BN=128, BK=64, SCALE_AFTER_DOT=defer)
                        src = ASTSource(fn, signature, spec,
                                        attrs={(i,): [["tt.divisibility", 16]] for i in range(5)})
                        obj = triton.compile(src, target=GPUTarget("cuda", arch, 32),
                                             options={"num_warps": 4, "num_stages": 3})
                        checks.append(dict(arch=arch, shared_bytes=obj.metadata.shared,
                                           binary_bytes=len(obj.kernel), **spec))
        if torch.cuda.is_initialized():
            raise RuntimeError("Unexpected CUDA context during offline compile")
        print(json.dumps({"scope": "offline compilation only", "triton": triton.__version__,
                          "cuda_initialized": False, "checks": checks}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cuda", action="store_true", help="Enable GPU execution")
    mode.add_argument("--compile-only", action="store_true",
                      help="CPU only, requires Triton 3.4 and its bundled assembler")
    parser.add_argument("--arch", type=int, nargs="+", default=[86, 120], help="Offline compile targets")
    parser.add_argument("--experts", type=int, default=16)
    parser.add_argument("--rows", type=int, nargs="+", default=[16, 128, 512],
                        help="Mean routed rows per expert")
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    if min(args.experts, args.repeats, *args.rows) < 1:
        parser.error("All size and repeat arguments must be positive")

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    if args.compile_only:
        return compile_only(args.arch)

    import torch
    from backend import grouped, t8_int4, unpack
    from backend.weights import unpack as decode

    if (t8_int4.triton is None or torch.version.hip or not torch.cuda.is_available()
            or torch.cuda.get_device_capability()[0] < 8):
        parser.error("This comparison requires an NVIDIA SM80+ device with Triton")

    def measure(f):
        for _ in range(4):
            f()
        torch.cuda.synchronize()
        start_alloc = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                  for _ in range(args.repeats)]
        for start, end in events:
            start.record()
            f()
            end.record()
        torch.cuda.synchronize()
        times = [start.elapsed_time(end) for start, end in events]
        return {
            "median_ms": statistics.median(times),
            "peak_extra_bytes": torch.cuda.max_memory_allocated() - start_alloc,
        }

    @torch.inference_mode()
    def bench(rows, n, k):
        counts = [rows + (i % 3 - 1) * (rows // 3) for i in range(args.experts)]
        groups = grouped.prepare_groups(counts)
        x = torch.randn(sum(counts), k, device="cuda", dtype=torch.bfloat16)
        q = torch.randint(-128, 128, (args.experts, n, k // 2), dtype=torch.int8, device="cuda")
        s = torch.rand(args.experts, n, device="cuda") / (4 * k**0.5)

        def baseline():
            return grouped.grouped_mm(x, decode("convrot_w4a4", (q, s)), groups)

        ref = baseline()
        metrics = {"counts": counts, "N": n, "K": k, "unpack_grouped": measure(baseline)}
        if x.device in grouped._failed_devices or (x.device, "convrot_w4a4") in unpack._failed:
            raise RuntimeError("Baseline fell back from Triton. Timing comparison is invalid")
        for label, defer in (("fused", False), ("fused_scale_after_dot", True)):
            def run():
                return t8_int4.grouped_mm_int4(x, q, s, groups, scale_after_dot=defer)

            out = run()
            if not t8_int4.can_use_int4_grouped_mm(x.device, (q, s)):
                raise RuntimeError("Fused kernel unavailable. Timing comparison is invalid")
            rel = float((out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-8))
            del out
            if not rel < 0.01:
                raise ArithmeticError(f"{label} failed the 1% relative L2 error check ({rel})")
            result = measure(run)
            result["relative_l2"] = rel
            result["speedup"] = metrics["unpack_grouped"]["median_ms"] / result["median_ms"]
            metrics[label] = result
        return metrics

    torch.manual_seed(113)
    report = {
        "scope": "synthetic GPU-resident expert projection only, excluding disk, transfers and routing",
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "triton": t8_int4.triton.__version__,
        "cuda": torch.version.cuda,
        "repeats": args.repeats,
        "samples": [bench(rows, n, k) for rows in args.rows for n, k in ((4096, 512), (512, 2048))],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
