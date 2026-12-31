[简体中文](fitq-cache.md)　/　**English**

# Adaptive expert cache for FITQ

Extract one copy of the node package in ComfyUI/custom_nodes. Keep any previous copy outside the custom node folder. Follow the [installation and model guide](../README_EN.md), then restart ComfyUI. Model files are separate.

Drag the [5 second workflow](media/workflows/97.png) or [10 second workflow](media/workflows/98.png) onto the canvas. [JSON and API graphs](../example_workflows/FITQ-cache/) are included. Both workflows run 848 × 480 at 20 fps with eight full steps, Sage Fine, full expert routing and optional INT8 projections. Set dense and experts to bf16 to use the original projection precision.

- Select fitq_auto for layer-sharded FITQ with full routing, prefetch and the Windows NVMe profile. Leave ram_cache_gb at -1. A positive value caps all host weight caches in GiB. Zero disables host weight caching.
- The templates leave vram_cache_gb at 0. GPU memory is still required for inference. An automatic GPU cache can change batch and chunk sizes.
- The planner checks current RAM and Windows commit headroom. Core weights take priority below a 7 GiB cache budget. Above that, contiguous experts can remain in memory across steps. The cache may release expert rows between steps if available memory falls below 8 GiB. The process needs memory in addition to the weight cache.
- At zero GPU weight cache the 1.35bpw experts need 66.75 GiB for codes and about 2.53 GiB for scales. Allow another 4 GiB for the core and additional room for the system. Capacity was checked against real shard headers. A 128 GB machine has not been benchmarked.
- Workflow 92 uses a 24 GiB host limit for five seconds, 93 does the same for ten seconds and 94 requests 16 GiB. Workflow 95 selects frequently routed rows and can fragment reads. Workflow 96 prioritizes the shared core. The default and existing workflows retain their original choices.

Read the execution report for actual residency and cache hits. Host hits still require transfers to the GPU. Less disk activity need not produce a proportional runtime gain.

The original [license](../LICENSE) and non-commercial restrictions apply.


[![Workflow 97 · Adaptive expert cache](media/workflows/97.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/97.png)

## Measured cache trade-offs

The five-second test uses 1.35bpw, 848×480, 20 fps, INT8 projections, Sage Fine, eight full steps, seed 42 and no LoRA. The GPU weight cache is off. PyTorch allocations are capped at 10.5 GiB. Select a workflow number to download its PNG or [play the result with sound](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-int8.mp4).


| ID | 缓存 / Cache GiB | 进程峰值 / Working set GiB | 8 steps (s) | Total (s) | 专家读取 / Staged GB | SSD GB |
|---|---:|---:|---:|---:|---:|---:|
| [82](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/82.png) | 4.00 | 9.34 | 592.06 | 634.38 | 580.33 | 712.64 |
| [97](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/97.png) | 22.37 | 27.70 | 561.56 | 600.82 | 442.88 | 574.37 |
| [92](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/92.png) | 22.37 | 27.69 | 532.16 | 568.99 | 442.88 | 575.27 |
| [96](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/96.png) | 22.50 | 25.41 | 533.01 | 570.82 | 555.58 | 596.27 |

Workflow 97 started with 36.84 GiB available. It kept 35,049 encoded experts across 36 layers in 15.84 GiB. Against 82, staged reads fell **23.7%**, total SSD reads fell **19.4%** and elapsed time fell **5.3%**. Peak process working set rose by 18.36 GiB. All four clips had identical decoded RGB24 frames and PCM audio. Container metadata may differ.

Staged reads include alignment. SSD reads include the core and unrelated drive activity. Do not sum the counters. Workflows 92 and 97 read the same number of staged bytes yet finished about 32 seconds apart. Timings vary between runs.

## FP8 and INT8 projections

A separate test used a 16 GiB host cache and automatic GPU cache, with no allocator cap. A three-second request produced 78 frames at 25 fps (3.12 s), 32,070 tokens. Sage ran at the endpoints and SOL on the six inner steps, with full routing, seed 42 and no LoRA. Only projection settings and the output prefix changed.

| 工作流 / Workflow | 8 steps (s) | Total (s) | VRAM (GiB) | SSIM Y vs 76 | Video + audio |
|---|---:|---:|---:|---:|---|
| [76 · BF16](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/76.png) | 483.69 | 530.17 | 16.45 | 1.000 | [MP4](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-sol-bf16.mp4) |
| [85 · FP8](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/85.png) | 403.30 | 441.13 | 16.29 | 0.947 | [MP4](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-sol-fp8.mp4) |
| [91 · INT8](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/91.png) | 379.88 | 416.15 | 16.16 | 0.963 | [MP4](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-sol-int8.mp4) |

Workflow 85 ran 53,568 FP8 dense and 188,080 FP8 expert projections with BF16 outputs. FP8 reduced total time by 16.8% and INT8 by 21.5%. SSIM describes framewise luma similarity to this BF16 clip. It cannot rate lip sync, motion or other scenes. [Supported kernels and fallbacks](fitq-precision.md)

Both tests used a 24 GB RTX 5090 Laptop, 64 GB RAM, Windows and a single NVMe drive. One run per setting. GPU figures are board peaks including desktop use. Frame counts, cache budgets and attention settings differ between tests. Their speed ratios cannot be multiplied. Workflow 98 passed graph import. The table covers five-second cache tests only. [Per-step measurements](fitq-120.json) · [Workflow gallery](workflow-images.md)
