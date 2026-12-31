"""Isolate MAGI-2 GQA on synthetic BF16 Q/K/V. Includes sparse selection time."""
import argparse
from pathlib import Path
import statistics
import sys
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cuda", action="store_true", required=True)
    p.add_argument("--rows", type=int, nargs="+", default=[6251, 16384, 57802])
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("--raw", action="store_true", help="Omit unselected tiles without centroid correction")
    p.add_argument("--int8", action="store_true", help="Include dense QK INT8 and use INT8 for selected QK blocks")
    p.add_argument("--dynamic", action="store_true", help="Also measure the Sage Triton and Sol kernels, before any step guards")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if min(a.rows) < 4096 or a.repeats < 2:
        p.error("Use at least 4096 rows and two repeats.")
    import torch
    from backend.attention import attention_with_sinks
    from backend.t8_sparse_kernel import try_sparse
    from backend.t8_qk import try_int8
    from backend.t8_sage import try_sage
    from backend.t8_sol import try_sol
    from backend.t8_attention import SOL
    from backend.t8_sparse_select import centroids, select_blocks

    def error(x, y):
        ss = torch.zeros(2, device="cuda")
        for left, right in zip(x.split(1024), y.split(1024)):
            ss[0].add_((left.float()-right.float()).square().sum())
            ss[1].add_(left.float().square().sum())
        return float((ss[0] / ss[1].clamp_min(1e-9)).sqrt())

    @torch.inference_mode()
    def case(n):
        q, k, v = [torch.randn(n, h, 128, device="cuda", dtype=torch.bfloat16) for h in (64,8,8)]
        sinks = torch.randn(64, device="cuda", dtype=torch.float32)
        tail = max(64, n // 100)
        ref = attention_with_sinks(q,k,v,sinks,n)
        out = torch.empty_like(q)
        modes = [0.] + (["qk_int8"] if a.int8 else []) + [0.5, 0.8, 0.95]
        if a.dynamic:
            modes += ["sage_triton", *SOL]
        samples = {s:[] for s in modes}
        metrics = {s:{} for s in modes}

        def compute(s):
            if not s:
                return attention_with_sinks(q,k,v,sinks,n)
            if s == "sage_triton":
                if not try_sage(q,k,v,sinks,out):
                    raise RuntimeError("Sage Triton unavailable. No timing for a fallback.")
                return out
            if s in SOL:
                if not try_sol(q,k,v,sinks,n-tail,SOL[s],out):
                    raise RuntimeError("Sol unavailable. No timing for a fallback.")
                return out
            if s == "qk_int8":
                if not try_int8(q,k,v,sinks,None,out):
                    raise RuntimeError("T8 INT8 path unavailable. No timing for a fallback.")
                return out
            indices = select_blocks(q,k,n-tail,s)
            extra = None if a.raw else centroids(k,v,indices,n-tail)
            if not (try_int8 if a.int8 else try_sparse)(q,k,v,sinks,indices,out,extra):
                raise RuntimeError("T8 sparse path unavailable. No timing for a fallback.")
            metrics[s]["kept"] = indices.shape[-1]
            return out

        for s in modes:
            metrics[s]["relative_l2"] = error(ref, compute(s))
        torch.cuda.synchronize()
        for i in range(a.repeats):
            split = i % len(modes)
            for s in modes[split:] + modes[:split]:
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                result = compute(s)
                end.record()
                end.synchronize()
                samples[s].append(start.elapsed_time(end))
                del result
        for s in modes:
            metrics[s]["ms"] = statistics.median(samples[s])
            metrics[s]["ratio"] = metrics[0.]["ms"]/metrics[s]["ms"]
        return dict(rows=n, protected_tail=tail, blocks=(n+63)//64, results=metrics)

    torch.manual_seed(456)
    report=dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, repeats=a.repeats,
                scope="Attention only, synthetic uncorrelated QKV, not a measure of video quality.",
                centroid_correction=not a.raw, int8_qk=a.int8, samples=[])
    for n in a.rows:
        row = case(n)
        report["samples"].append(row)
        print(json.dumps(row,allow_nan=False),flush=True)
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(report,indent=2,allow_nan=False), encoding="utf-8")


if __name__=="__main__":
    main()
