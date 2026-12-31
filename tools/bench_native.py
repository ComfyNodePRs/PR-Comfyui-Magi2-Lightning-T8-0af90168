"""CPU-only unpack benchmark on resident slices of local MAGI-2 and Qwen weights.

Build the optional native library before running. No weights are downloaded.
The timings cover allocation of a new BF16 result and decoding, not inference.
"""
from __future__ import annotations

import argparse
import gc
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter_ns


ROOT = Path(__file__).resolve().parents[1]


def measure(label, reference, native, args):
    import torch

    def verify():
        expected = reference()
        actual = native()
        if actual is None:
            raise RuntimeError(f"{label} native path unavailable, refusing to time a fallback")
        if (expected.device.type != "cpu" or actual.device.type != "cpu" or expected.dtype != torch.bfloat16
                or actual.dtype != expected.dtype or actual.shape != expected.shape):
            raise ArithmeticError(f"{label} expected matching CPU BF16 outputs")
        a, b = expected.view(torch.int16), actual.view(torch.int16)
        if not torch.equal(a, b):
            differing = int((a != b).sum().item())
            raise ArithmeticError(f"{label} differs at {differing}/{a.numel()} BF16 bit patterns")
        return list(actual.shape), actual.numel()

    shape, elements = verify()
    fns = {"reference": reference, "native": native}
    times = {name: [] for name in fns}
    gc.collect()
    for timed, rounds in ((False, args.warmup), (True, args.repeats)):
        for i in range(rounds):
            order = ("native", "reference") if i % 2 else ("reference", "native")
            for name in order:
                fn = fns[name]
                start = perf_counter_ns() if timed else 0
                result = fn()
                if timed:
                    times[name].append((perf_counter_ns() - start) / 1e6)
                if result is None:
                    raise RuntimeError(f"{label} {name} returned no output")
                del result  # Exclude freeing the result from both timings.
    verify()

    def summary(values):
        ms = median(values)
        return {"median_ms": ms, "times_ms": values, "bf16_output_gib_s": (elements * 2 / 2**30) / (ms / 1000)}

    baseline, fast = summary(times["reference"]), summary(times["native"])
    return {"kind": label, "shape": shape, "elements": elements, "bf16_bitwise_equal": True,
            "reference": baseline, "native": fast, "speedup": baseline["median_ms"] / fast["median_ms"]}


def convrot_cases(args):
    import torch
    from safetensors import safe_open
    from backend.t8_native import convrot

    path = args.models_dir / "MAGI-2-INT4-ConvRot" / "model-00004-of-00041.safetensors"
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        for name, rows in (("mlp.moe_mlp.W_gate_up", args.experts),
                           ("mlp.moe_mlp.W_down", args.experts), ("attention.linear_qkv", 1024)):
            key = "block.layers.2." + name + ".weight"
            # Only materialize the selected leading experts/rows. No mmap or disk
            # reads are performed by either decoder during measurement.
            q = reader.get_slice(key)[:rows].clone()
            scales = reader.get_slice(key + "_scale")[:rows].clone()
            if q.shape[0] != rows or scales.shape != q.shape[:-1]:
                raise ValueError(f"Unexpected ConvRot shape for {key}")

            def reference():
                # Original portable branch of backend.weights.unpack.
                codes = torch.stack(((q << 4) >> 4, q >> 4), -1).flatten(-2)
                return codes.float().mul_(scales.unsqueeze(-1)).bfloat16()

            sample = measure("convrot_w4a4", reference, lambda: convrot(q, scales), args)
            sample.update(file=path.name, tensor=key, input_bytes=q.nbytes + scales.nbytes,
                          baseline="PyTorch signed nibble unpack + FP32 scales + BF16 conversion")
            yield sample


def gguf_cases(args):
    import gguf
    import torch
    from backend import qwen_gguf, t8_native

    path = args.gguf or args.models_dir / "Qwen3.5-27B-Q4_K_M.gguf"
    reader = gguf.GGUFReader(path, mode="r")
    for kind in ("Q4_K", "Q5_K", "Q6_K", "Q8_0"):
        tensor = next((t for t in reader.tensors if t.tensor_type.name == kind and
                       t.name.startswith("blk.0.") and len(t.shape) == 2), None)
        if tensor is None:
            raise ValueError(f"Missing blk.0 {kind} matrix in {path.name}. Use Qwen3.5-27B-Q4_K_M.gguf.")
        columns, rows = map(int, tensor.shape)
        # Match the existing Qwen CPU loader's chunk size. Q8_0 projections
        # are small in this checkpoint, so compare their actual full shape.
        count = min(rows, max(1, qwen_gguf._CHUNK_ELEMENTS // columns))
        raw = tensor.data[:count].copy(order="C")
        shape = (count, columns)

        def reference():
            out = torch.empty(shape, device="cpu", dtype=torch.bfloat16)
            values = gguf.dequantize(raw, tensor.tensor_type)
            if not values.flags.writeable:
                values = values.copy()
            out.copy_(torch.from_numpy(values).reshape(shape))
            return out

        def native():
            out = torch.empty(shape, device="cpu", dtype=torch.bfloat16)
            return out if t8_native.gguf_into(raw, kind, out) else None

        sample = measure(kind, reference, native, args)
        sample.update(file=path.name, tensor=tensor.name, input_bytes=raw.nbytes,
                      baseline="gguf.dequantize + PyTorch BF16 copy")
        yield sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models" / "magi2")
    parser.add_argument("--gguf", type=Path, help="Path to Qwen3.5-27B-Q4_K_M.gguf")
    parser.add_argument("--scope", choices=("all", "convrot", "gguf"), default="all")
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--experts", type=int, default=4, help="Leading experts per projection (1 to 32)")
    parser.add_argument("--repeats", type=int, default=8, help="Alternating reference/native pairs per case")
    parser.add_argument("--warmup", type=int, default=2, help="Untimed pairs after the first parity check")
    parser.add_argument("--output", type=Path, help="Also save the JSON report as UTF-8")
    args = parser.parse_args()
    if args.threads < 1 or not 1 <= args.experts <= 32 or args.repeats < 2 or args.warmup < 0:
        parser.error("Use threads >= 1, experts 1..32, repeats >= 2 and warmup >= 0.")

    # Configure both PyTorch and the optional native OpenMP runtime before import.
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(args.threads)
    sys.path.insert(0, str(ROOT))
    import torch
    from backend import t8_native

    torch.set_num_threads(args.threads)
    lib = t8_native._library()
    if lib is None:
        parser.error("No usable native library. Check AVX2/F16C support, local build and MAGI2_T8_NATIVE.")
    report = {
        "scope": "CPU BF16 weight unpack only, real RAM-resident slices, new output allocation included. "
                 "Excludes disk, device transfers, matmul, generation and output release.",
        "method": "Alternate reference-first and native-first pairs. Ratio of medians. "
                  "Verify BF16 bits before and after each case.",
        "platform": platform.platform(), "processor": platform.processor() or platform.machine(),
        "torch": torch.__version__, "native_library": Path(lib._name).name,
        "torch_threads": torch.get_num_threads(), "omp_num_threads": args.threads,
        "repeats": args.repeats, "warmup": args.warmup, "samples": [],
    }
    with torch.inference_mode():
        if args.scope in ("all", "convrot"):
            report["samples"].extend(convrot_cases(args))
        if args.scope in ("all", "gguf"):
            report["gguf"] = version("gguf")
            report["samples"].extend(gguf_cases(args))
    if torch.cuda.is_initialized():
        raise RuntimeError("Unexpected CUDA context during CPU benchmark")
    report["cuda_initialized"] = False
    encoded = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
