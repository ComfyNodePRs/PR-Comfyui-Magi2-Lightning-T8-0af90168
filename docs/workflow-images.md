# 可导入的工作流图 · Importable workflow PNGs

[中文首页](../README.md) · [English](../README_EN.md) · [模型目录 / Model layout](model-layout.md)

保存表中的 **PNG 原图**，拖进 ComfyUI 画布。图片内含节点、参数和连线，模型另行下载。截图和压缩过的图片可能丢失工作流，可改用同一行的 JSON。

Save an **original PNG** and drop it onto the ComfyUI canvas. Each file contains nodes, settings and connections. Download weights separately. Screenshots and recompressed copies can lose the workflow. Use the JSON on the same row if that happens.

- **71** 适合初次试用 1.35bpw。表中 RAM 是权重缓存上限，运行时还需要额外内存。
  **71** is a starting point for 1.35bpw. RAM is the weight cache limit. The process needs additional memory.
- **45 / 77 / 78** 使用 [aviator.jpg](../sample_inputs/aviator.jpg) 和 [fox.jpg](../sample_inputs/fox.jpg)。放入 `ComfyUI/input/`，或在画布里选择两张自己的图片。
  **45 / 77 / 78** use the two linked images. Place them in `ComfyUI/input/` or choose your own images on the canvas.
- **73 / 74 / 78** 先选择匹配的 LoRA，再调整强度。强度为 0 会跳过对应分支。
  **73 / 74 / 78** let you choose compatible LoRAs. A strength of 0 skips that branch.

## FITQ 1.35 bpw

| ID | 工作流 / Workflow | 视频 / Video | RAM | Attention | 原图 / Original | JSON |
|---|---|---|---|---|---|---|
| 71 | 低显存起步 / Low VRAM | 848×480 · 5 s · 20 fps | 4 GiB | Sage | [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/71.png) | [JSON](../example_workflows/FITQ-1.35/71_T8_FITQ_1.35bpw_低显存_480P_5秒_内存缓存4GiB.json) |
| 72 | 低显存长镜头 / Low VRAM, longer clip | 848×480 · 10 s · 20 fps | 4 GiB | Sage | [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/72.png) | [JSON](../example_workflows/FITQ-1.35/72_T8_FITQ_1.35bpw_低显存_480P_10秒_内存缓存4GiB.json) |
| 73 | 双 LoRA / Two optional LoRAs | 848×480 · 5 s · 20 fps | 4 GiB | Sage | [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/73.png) | [JSON](../example_workflows/FITQ-1.35/73_T8_FITQ_1.35bpw_低显存_双LoRA_480P_5秒_内存缓存4GiB.json) |
| 74 | 双 LoRA 长镜头 / Two LoRAs, longer clip | 848×480 · 10 s · 20 fps | 4 GiB | Sage | [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/74.png) | [JSON](../example_workflows/FITQ-1.35/74_T8_FITQ_1.35bpw_低显存_双LoRA_480P_10秒_内存缓存4GiB.json) |
| 75 | 均衡 / Balanced | 848×480 · 5 s · 20 fps | 16 GiB | Sage + SOL | [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/75.png) | [JSON](../example_workflows/FITQ-1.35/75_T8_FITQ_1.35bpw_Sage_SOL_480P_5秒_内存缓存16GiB.json) |
| 76 | 速度对照 / Benchmark | 848×480 · 3 s · 25 fps | 16 GiB | Sage + SOL | [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/76.png) | [JSON](../example_workflows/FITQ-1.35/76_T8_FITQ_1.35bpw_Sage_SOL_480P_3秒_25fps_内存缓存16GiB.json) |
| 77 | 双图参考 / Two image references | 640×352 · 2 s · 12.5 fps | 4 GiB | Sage | [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/77.png) | [JSON](../example_workflows/FITQ-1.35/77_T8_FITQ_1.35bpw_双图多参_2秒_内存缓存4GiB.json) |
| 78 | 原生 KSampler 与可选 LoRA / Native KSampler and optional LoRA | 640×352 · 2 s · 12.5 fps | 4 GiB | Sage | [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/78.png) | [JSON](../example_workflows/FITQ-1.35/78_T8_FITQ_1.35bpw_原生KSampler_双图_LoRA_2秒_内存缓存4GiB.json) |
| 79 | 低帧率对白 / Dialogue preview | 848×480 · 10 s · 12.5 fps | 4 GiB | Sage | [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/79.png) | [JSON](../example_workflows/FITQ-1.35/79_T8_FITQ_1.35bpw_低显存_对白_480P_10秒_12.5fps_内存缓存4GiB.json) |
| 80 | 低显存加速 / Low VRAM, accelerated | 848×480 · 5 s · 20 fps | 4 GiB | Sage + SOL | [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/80.png) | [JSON](../example_workflows/FITQ-1.35/80_T8_FITQ_1.35bpw_低显存_Sage_SOL_480P_5秒_内存缓存4GiB.json) |
| 81 | 低显存加速长镜头 / Low VRAM, longer clip | 848×480 · 10 s · 20 fps | 4 GiB | Sage + SOL | [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/81.png) | [JSON](../example_workflows/FITQ-1.35/81_T8_FITQ_1.35bpw_低显存_Sage_SOL_480P_10秒_内存缓存4GiB.json) |

## FITQ 2.25 bpw

| ID | 工作流 / Workflow | 视频 / Video | RAM | Attention | 原图 / Original | JSON |
|---|---|---|---|---|---|---|
| 44 | 最小示例 / First run | 256×144 · 2 s · 12.5 fps | Auto | Dense | [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/44.png) | [JSON](../example_workflows/44_T8_FITQ_单条8步.json) |
| 45 | 双图参考 / Two image references | 640×352 · 2 s · 12.5 fps | Auto | Sage | [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/45.png) | [JSON](../example_workflows/45_T8_FITQ_双图8步.json) |
| 64 | 低显存 / Low VRAM | 848×480 · 5 s · 20 fps | 8 GiB | Sage | [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/64.png) | [JSON](../example_workflows/64_T8_FITQ_低显存_480P_5秒.json) |
| 65 | 低显存长镜头 / Low VRAM, longer clip | 848×480 · 10 s · 20 fps | 8 GiB | Sage | [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/65.png) | [JSON](../example_workflows/65_T8_FITQ_低显存_480P_10秒.json) |
| 66 | 均衡 / Balanced | 848×480 · 5 s · 20 fps | 16 GiB | Sage | [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/66.png) | [JSON](../example_workflows/66_T8_FITQ_均衡_480P_5秒.json) |
| 67 | 均衡长镜头 / Balanced, longer clip | 848×480 · 10 s · 20 fps | 16 GiB | Sage | [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/67.png) | [JSON](../example_workflows/67_T8_FITQ_均衡_480P_10秒.json) |
| tea | 竹院倒茶 / Tea benchmark | 848×480 · 3 s · 25 fps | 16 GiB | Sage + SOL | [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/tea.png) | [JSON](../example_workflows/benchmarks/tea-sage-sol.json) |

## 双图与原生采样 · Two references and native sampling

[![78 · 双图、LoRA 与 KSampler / References, LoRA and KSampler](media/workflows/78.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/78.png)

18 张原图已在 ComfyUI 前端 1.62.3 中重新导入，并核对执行图。此项验证检查接线和参数，推理覆盖范围见[实测记录](validation.md)。

All 18 PNGs were reimported in ComfyUI frontend 1.62.3. Each generated API graph matched its source. This checks wiring and settings. See [inference coverage](validation.md).
