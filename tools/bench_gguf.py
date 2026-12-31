"""Check T8 GGUF decoder compilation offline or benchmark GPU-resident blocks."""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile


def compile_only(architectures):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    with tempfile.TemporaryDirectory(prefix="magi2_gguf_") as cache:
        os.environ["TRITON_CACHE_DIR"] = cache
        import torch
        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource
        from backend.t8_gguf import _BLOCKS, _ROWS, _decode_rows

        checks = []
        for arch in architectures:
            for kind in _BLOCKS:
                for dtype in ("fp32", "bf16"):
                    types = ["*u8", "*" + dtype, "i32", "constexpr", "constexpr"]
                    src = ASTSource(_decode_rows, dict(zip(_decode_rows.arg_names, types)),
                                    {"KIND": kind, "ROWS": _ROWS},
                                    attrs={(i,): [["tt.divisibility", 16]] for i in (0, 1)})
                    obj = triton.compile(src, target=GPUTarget("cuda", arch, 32),
                                         options={"num_warps": 4, "enable_fp_fusion": False})
                    entry = dict(arch=arch, kind=kind, output=dtype, binary_bytes=len(obj.kernel))
                    if dtype == "bf16":
                        entry["round_to_nearest"] = "cvt.rn.bf16" in obj.asm["ptx"]
                        if not entry["round_to_nearest"]:
                            raise RuntimeError(f"Check PTX rounding for {kind}, sm_{arch}")
                    checks.append(entry)
        if torch.cuda.is_initialized():
            raise RuntimeError("CUDA was initialized during offline compilation")
        return {"scope": "offline compilation only", "triton": triton.__version__,
                "cuda_initialized": False, "checks": checks}


def benchmark(repeats):
    import torch
    from backend import qwen_gguf, t8_gguf

    def measure(fn):
        for _ in range(4):
            fn()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                  for _ in range(repeats)]
        for begin, end in events:
            begin.record()
            fn()
            end.record()
        torch.cuda.synchronize()
        return {"median_ms": statistics.median(start.elapsed_time(end) for start, end in events),
                "peak_extra_bytes": torch.cuda.max_memory_allocated() - baseline}

    @torch.inference_mode()
    def case(kind, size, width):
        blocks = qwen_gguf._CHUNK_ELEMENTS // width
        x = torch.randint(0, 256, (blocks, size), dtype=torch.uint8, device="cuda")
        # All exponents are finite. Keep random mantissas and packed codes.
        if kind == "Q6_K":
            x[:, -1] = 0x29
        else:
            x[:, 1] = 0x29
            if kind != "Q8_0":
                x[:, 3] = 0x1D
        out = torch.empty((blocks, width), device=x.device, dtype=torch.bfloat16)

        def original():
            out.copy_(qwen_gguf._unpack(x, kind))

        def fused():
            if not t8_gguf.try_unpack_gguf(x, kind, out):
                raise RuntimeError(f"Fused {kind} kernel unavailable, comparison aborted")

        original()
        expected = out.clone()
        out.fill_(float("nan"))
        fused()
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        del expected
        ref = measure(original)
        new = measure(fused)
        return {"kind": kind, "elements": out.numel(), "bf16_equal": True, "unpack": ref,
                "fused": new, "speedup": ref["median_ms"] / new["median_ms"]}

    torch.manual_seed(123)
    return {"scope": "synthetic packed blocks on GPU, excluding disk, host transfer and language model",
            "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "repeats": repeats,
            "samples": [case(kind, *dims) for kind, dims in t8_gguf._BLOCKS.items()]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--compile-only", action="store_true", help="CPU only, with Triton and its assembler")
    mode.add_argument("--cuda", action="store_true", help="Enable GPU execution")
    parser.add_argument("--arch", type=int, nargs="+", default=[86, 120], help="Offline compile targets")
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    result = compile_only(args.arch) if args.compile_only else benchmark(args.repeats)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
