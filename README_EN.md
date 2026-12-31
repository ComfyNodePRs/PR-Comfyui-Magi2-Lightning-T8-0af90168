[简体中文](README.md)　/　**English**

# MAGI-2 Lightning · T8

Generate video with synchronized audio in ComfyUI from text, images, video and sound. Combine references, stack LoRAs, use native KSampler and stream weights from NVMe.

> **Non-commercial use only.** The [MAGI license](LICENSE) applies to the materials, derivatives and outputs, including the commercial restrictions in Section III, training restrictions in Section V.2 and the Acceptable Use Policy in Annex 1. Commercial use requires separate prior written authorization.

![Pouring tea in a bamboo courtyard · FITQ 2.25bpw · 8 steps](docs/media/tea.gif)

Tea in a bamboo courtyard · Text only · 848×480 · 8 full steps · No acceleration LoRA

[With audio](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-t8-sage-sol.mp4) · [5 seconds](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-5s.mp4) · [10 seconds](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-10s.mp4) · [Preview workflow](example_workflows/benchmarks/tea-sage-sol.json) · [Canvas](docs/media/tea-canvas.png)

## ComfyUI workflow

**Tea in a bamboo courtyard · FITQ 2.25bpw**　Set the cache, prompt and sampler from left to right. The save node shows the clip from this run.

![Complete ComfyUI canvas with model loading, joint sampling, decoding and output preview](docs/media/tea-canvas.png)

[Browse all 35 importable PNGs](docs/workflow-images.md) · [Low VRAM 1.35](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/71.png) · [Two LoRAs](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/73.png) · [Native KSampler with two images](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/78.png)

Save the original PNG and drop it onto the ComfyUI canvas to load the settings and connections. Place the weights separately using the [model layout](docs/model-layout.md).

## v1.2.0 · Adaptive expert caching

**64 / 128 GB of RAM**　Start with [97 · 5 s](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/97.png) or [98 · 10 s](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/98.png). Leave `fitq_auto` and `ram_cache_gb = -1` enabled. The node checks available memory at sampling time and can release cached experts under pressure. **32 GB or shared machines**　Use [82](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/82.png) / [83](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/83.png) for a 4 GiB weight cache limit.

- **5 s, Sage Fine**　On a 64 GB system, moving from 82 to 97 cut staged reads from 580.3 to 442.9 GB and total time from 634.4 to 600.8 s. Peak working set rose from 9.34 to 27.70 GiB. Decoded frames and audio matched exactly.
- **10 s, Sage Fine**　83 → 98, staged expert reads 583.0 → 468.5 GB, total 1259.4 → 1316.4 s, peak working set 9.34 → 24.45 GiB. All 200 decoded frames and audio matched. In this run 83 was faster and used less RAM. Choose 98 to reduce disk reads.
- **3 s requested, Sage + SOL**　[BF16](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-sol-bf16.mp4) 530.17 s, [FP8](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-sol-fp8.mp4) 441.13 s, [INT8](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-sol-int8.mp4) 416.15 s. Each produced 78 frames with 16.2–16.5 GiB peak board memory.
- **1.35 vs WF on the same laptop**　The local FITQ port of WF-MAGI2 v4.1.0 took 653.36 s for the same three-second request. T8 BF16 achieved **1.23×** its end-to-end speed and T8 INT8 **1.57×**. WF produced 75 frames and T8 78. Setup, cache budgets and images differed.

FITQ 1.35bpw at 480p, eight full steps, RTX 5090 Laptop 24 GB, 64 GB RAM. One run per setting. Only capacity planning was validated for 128 GB. [Settings and comparisons](docs/fitq-cache-en.md) · [Per-step data](docs/fitq-480p.json)

## v1.1.0 · FITQ 1.35 and optional acceleration

On our 480p, 5-second dialogue clip, INT8 reduced the eight sampling steps on 1.35 from **665.3 s to 592.1 s** (11.0% less time). The 99.17 GB model cut shard reads by **41.5%** relative to 2.25. Sampling time fell **3.2%** with the model change alone.

| FITQ · 5 s | 采样前 / Before (s) | 8 步 / Steps (s) | 全程 / Total (s) | VRAM (GiB) | 读取 / Reads (GB) |
|---|---:|---:|---:|---:|---:|
| [2.25 · BF16](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-5s.mp4) | 24.1 | 687.3 | 725.3 | 6.465 | 991.8 |
| [1.35 · BF16](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-bf16.mp4) | 57.6 | 665.3 | 737.0 | 5.858 | 580.1 |
| [1.35 · INT8](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-int8.mp4) | 27.7 | 592.1 | 634.4 | 6.015 | 580.3 |

848×480, 20 fps, Sage Fine, seed 42, 4 GiB host cache, single RTX 5090 Laptop 24 GB, one run per setting. A slower text startup affected 1.35 BF16. Compare the eight steps to isolate sampling. The 10.5 GiB allocator cap simulates a smaller budget. Click a model name for its output.

[82 · INT8 workflow](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/82.png) · [84 · BF16 endpoints](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/84.png) · [INT8, FP8, expert fusion and QK + RoPE tests](docs/fitq-precision.md)

## Performance on the same laptop

**Up to 5.62× vs the original wrapper** in a short INT4 test. Two runs of [ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/tree/d175746d8b1dec6df2771ec699d4556c76f9d61e) gave **3.56×** and **5.62×** speedups for T8. The larger ratio reflects a disk slowdown in the baseline. T8 used dual SSDs. These ratios do not predict 480p performance.

A separate **FITQ 2.25bpw** test used an RTX 5090 Laptop 24 GB, 64 GB RAM and one NVMe drive at 848×480, 25 fps, 3 seconds requested, 8 steps. WF ran a local FITQ port of [WF-MAGI2 v4.1.0](https://github.com/Work-Fisher/WF-MAGI2/releases/tag/v4.1.0).

| Attention | T8 total | WF total | Time saved | Peak VRAM T8 / WF |
|---|---:|---:|---:|---:|
| Sage Fine | **516.67 s** | 671.77 s | 23.1% | 16.82 / 18.19 GiB |
| Sage + SOL | **491.50 s** | 645.52 s | 23.9% | 16.78 / 18.15 GiB |

Totals include encoding, sampling, decoding and saving. Both processed the same latent lengths and exported 78 and 75 frames respectively. One run per setup, with different cache strategies. [Step timings, memory and all four clips](docs/validation.md)

## Installation and weights

Use a BF16-capable NVIDIA GPU and local NVMe. Tested on Windows with Python 3.12 and PyTorch 2.13 for CUDA 13.0. Keep ComfyUI’s PyTorch 2.8+ and matching torchvision. The accelerated examples require a compatible Triton build. We tested `triton-windows` 3.7.1.post27.

Search [ComfyUI Manager](https://registry.comfy.org/nodes/magi2-lightning-t8) for `magi2-lightning-t8` by `t8star`. To install manually, run the following from the ComfyUI directory using its Python environment.

```shell
git clone https://github.com/T8mars/Comfyui-Magi2-Lightning-T8.git custom_nodes/Comfyui-Magi2-Lightning-T8
python -m pip install -r custom_nodes/Comfyui-Magi2-Lightning-T8/requirements.txt
```

Run these commands in the node directory. The first downloads shared components (22.74 GB). The second fetches [FITQ 1.35 shards](https://huggingface.co/IHaBiS/MAGI-2-FITQ/tree/main/1.35bpw) (99.17 GB). To use 2.25 instead, change the second command to `--bpw 2.25` (152.26 GB). Both downloads support resuming.

```shell
python tools/download_int4.py --components-only --models-dir ../../models/magi2
python tools/download_fitq.py --bpw 1.35 --models-dir ../../models/magi2
```

Place the `2.25bpw` or `1.35bpw` directory under `ComfyUI/models/magi2/MAGI-2-FITQ/`. The streaming loader expects layer shards. Single-file checkpoints require a different layout. Existing [INT4 ConvRot](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot) users can start with workflows 68 / 69.

Enable only one copy of the T8 MAGI-2 nodes to prevent duplicate IDs.

<details>
<summary>Optional Windows builds for CPU unpacking and file reads</summary>

Both extensions ship as source. From an x64 Native Tools prompt with MSVC and the Windows SDK, enter the node directory and use ComfyUI’s Python. CPU unpacking requires AVX2 and F16C.

```bat
python tools/build_native.py
python tools/build_win_io.py
```

ComfyUI detects the CPU unpacker on restart. The Windows I/O worker is off by default. To try it, run `set MAGI2_T8_NATIVE_IO=1` in the same CMD window before starting ComfyUI. Compare each option separately with the same workflow.

</details>

## Model folder layout

**Pick one diffusion model.** Both FITQ variants can coexist in separate folders and share the audio statistics file. LoRAs go under `models/loras/`.

![ComfyUI file tree for FITQ, INT4, GGUF, vision, VAEs and LoRAs](docs/media/model-layout-en.png)

**[File-by-file download links, destinations and verification](docs/model-layout_EN.md)**

## Choose a workflow

Restart ComfyUI, drag a canvas JSON into the window, select the weights and queue the prompt. For API use, choose the corresponding file under `api/`.

- **FITQ 2.25** · [64 Low VRAM, 5 s](example_workflows/64_T8_FITQ_低显存_480P_5秒.json) / [65 Low VRAM, 10 s](example_workflows/65_T8_FITQ_低显存_480P_10秒.json) with an 8 GiB host weight cache and experimental 20 fps.
- **FITQ 1.35** · [71 Small model, 5 s](example_workflows/FITQ-1.35/71_T8_FITQ_1.35bpw_低显存_480P_5秒_内存缓存4GiB.json) · [Shard guide (Chinese)](docs/fitq-135.md) · Tested with a 5-second clip, 4 GiB host weight cache. About 35% smaller on disk. VRAM savings vary.
- **References and LoRAs** · [Two images](example_workflows/45_T8_FITQ_双图8步.json) · [Image, video and audio](example_workflows/04_T8_图视频音混参.json) · [Native KSampler + LoRA](example_workflows/43_T8_原生KSampler_双图与LoRA.json) · [All workflows](example_workflows/)

Start with `sage_fine` for detail. For extra speed, `sage_sol_fast` keeps Sage at both ends and switches to sparse attention in between. Motion details can change. Cache limits apply to cached weights only.

### Controls and connections

Select a screenshot to open the full canvas. For the two-image examples, copy `aviator.jpg` and `fox.jpg` from [sample_inputs](sample_inputs/) to `ComfyUI/input/`, or select your own images.

| [71 · Low VRAM](example_workflows/FITQ-1.35/71_T8_FITQ_1.35bpw_低显存_480P_5秒_内存缓存4GiB.json) | [73 · Stack two LoRAs](example_workflows/FITQ-1.35/73_T8_FITQ_1.35bpw_低显存_双LoRA_480P_5秒_内存缓存4GiB.json) |
|---|---|
| [![Cache and model settings](docs/media/low-memory.png)](docs/media/low-full.png) | [![Two optional LoRA nodes](docs/media/loras.png)](docs/media/loras-full.png) |

| [77 · Reference order](example_workflows/FITQ-1.35/77_T8_FITQ_1.35bpw_双图多参_2秒_内存缓存4GiB.json) | [78 · Native KSampler](example_workflows/FITQ-1.35/78_T8_FITQ_1.35bpw_原生KSampler_双图_LoRA_2秒_内存缓存4GiB.json) |
|---|---|
| [![Two sample images connected to the reference node](docs/media/reference.png)](docs/media/reference-full.png) | [![LoRA and native joint sampling](docs/media/native.png)](docs/media/native-full.png) |

## Credits and license

An independent T8 modification of [ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper). Thanks to [IHaBiS](https://huggingface.co/IHaBiS/MAGI-2-FITQ), [FITQ](https://github.com/Morrowmake/fitq), [WF-MAGI2](https://github.com/Work-Fisher/WF-MAGI2) and [LightX2V](https://light-ai.top/LightX2V-BLOG/posts/MAGI-2-Inference-Optimization/).

[LICENSE](LICENSE) · [NOTICE](NOTICE) · [Changes](docs/changes.md) · [Third-party licenses](THIRD_PARTY_LICENSES.md)

Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.

## T8

[Bilibili](https://space.bilibili.com/385085361) · [YouTube](https://www.youtube.com/@T8star-Aix/) · [API](https://api.seedance.nz/sign-up?aff=5f4w) · [Free gallery](https://www.openzhenzhen.com) · [Online AI apps](https://www.runninghub.ai/zh-cn/user-center/1907375370302308353/userPost?inviteCode=rh-v1121) · [ComfyUI bundle](https://pan.quark.cn/s/264edb7e36bd) · [Hugging Face](https://huggingface.co/t8star)

The API and online app links contain referral parameters. Local installation and inference require neither service.
