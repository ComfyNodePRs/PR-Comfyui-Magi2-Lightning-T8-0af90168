**简体中文**　/　[English](README_EN.md)

# MAGI-2 Lightning · T8

在 ComfyUI 中用文字、图片、视频和声音生成有声短片。支持多参考、叠加 LoRA、原生 KSampler 和 NVMe 分层读取。

> **仅限非商业用途。** MAGI 材料、衍生模型和输出受 [MAGI 许可全文](LICENSE) 约束，包括第 III 节的商业使用限制、第 V.2 节的训练限制及附件 1 的可接受使用政策。商业使用须事先取得单独书面授权。

![竹院倒茶 · FITQ 2.25bpw · 8 步实测片段](docs/media/tea.gif)

竹院倒茶 · 纯文本生成 · 848×480 · 完整 8 步 · 无加速 LoRA

[有声原片](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-t8-sage-sol.mp4) · [5 秒](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-5s.mp4) · [10 秒](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-10s.mp4) · [同款工作流](example_workflows/benchmarks/tea-sage-sol.json) · [节点图](docs/media/tea-canvas.png)

## 工作流界面

**竹院倒茶 · FITQ 2.25bpw**　按从左到右的顺序设置缓存、提示词和采样参数。右侧保存节点显示本次测试的原片。

![ComfyUI 完整画布，包含权重加载、音视频联合采样、解码和输出预览](docs/media/tea-canvas.png)

[下载 35 张可导入的工作流 PNG](docs/workflow-images.md) · [1.35 低显存](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/71.png) · [双 LoRA](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/73.png) · [原生 KSampler 双图](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/78.png)

保存 PNG 原图后拖入 ComfyUI。图内含参数和连线，模型按[目录图](docs/model-layout.md)单独放置。

## v1.2.0 · 自动专家缓存

**64 / 128 GB 内存**先试 [97 · 5 秒](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/97.png) 或 [98 · 10 秒](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/98.png)。保持 `fitq_auto` 和 `ram_cache_gb = -1`，按采样时可用内存分配，内存紧张时尝试回收。**32 GB 或多任务**先试 [82](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/82.png) / [83](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/83.png)，缓存上限 4 GiB。

- **5 秒，Sage Fine**　64 GB 实机从 82 切到 97，专家读取量从 580.3 降到 442.9 GB，整段从 634.4 降到 600.8 秒，进程内存峰值从 9.34 增至 27.70 GiB。解码后画面和音频一致。
- **10 秒，Sage Fine**　83 → 98，专家读取量 583.0 → 468.5 GB，整段 1259.4 → 1316.4 秒，进程内存峰值 9.34 → 24.45 GiB。200 帧和音频解码后一致。本次 83 号更快也更省内存，98 号减少读盘。
- **3 秒请求，Sage + SOL**　[BF16](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-sol-bf16.mp4) 530.17 秒， [FP8](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-sol-fp8.mp4) 441.13 秒， [INT8](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-sol-int8.mp4) 416.15 秒。三次均生成 78 帧，整卡峰值约 16.2–16.5 GiB。
- **1.35 与 WF 同机对照**　同样请求 3 秒，本地适配 FITQ 的 WF-MAGI2 v4.1.0 用了 653.36 秒。T8 BF16 整单速度为其 **1.23×**，T8 INT8 为 **1.57×**。WF 输出 75 帧，T8 输出 78 帧。两边的采样前处理、缓存预算和画面有差异。

以上为 FITQ 1.35bpw、480p、完整 8 步，RTX 5090 Laptop 24 GB、64 GB 内存，各档实测一次。128 GB 仅核验容量规划。[设置和完整对照](docs/fitq-cache.md) · [逐步计时](docs/fitq-480p.json)

## v1.1.0 · FITQ 1.35 与可选加速

在本机 480p、5 秒、8 步文戏中，1.35 的 INT8 采样用时从 **665.3 秒降到 592.1 秒**，省时 **11.0%**。只换到 99.17 GB 的小模型，分片读取量减少 **41.5%**，采样时间减少 **3.2%**。

| FITQ · 5 s | 采样前 / Before (s) | 8 步 / Steps (s) | 全程 / Total (s) | VRAM (GiB) | 读取 / Reads (GB) |
|---|---:|---:|---:|---:|---:|
| [2.25 · BF16](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-5s.mp4) | 24.1 | 687.3 | 725.3 | 6.465 | 991.8 |
| [1.35 · BF16](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-bf16.mp4) | 57.6 | 665.3 | 737.0 | 5.858 | 580.1 |
| [1.35 · INT8](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-int8.mp4) | 27.7 | 592.1 | 634.4 | 6.015 | 580.3 |

848×480，20 fps，Sage Fine，种子 42，4 GiB 主机缓存，RTX 5090 Laptop 24 GB，单次实测。1.35 原生组文本编码启动较慢，比较采样请看 8 步一栏。PyTorch 分配器限额 10.5 GiB。点击表内模型名试听原片。

[82 · INT8 工作流](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/82.png) · [84 · 首尾保留原生精度](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/84.png) · [INT8、FP8、专家融合和 QK + RoPE 实测](docs/fitq-precision.md)

## 同机实测

**相对原版最高测得 5.62×。** 对照 [ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/tree/d175746d8b1dec6df2771ec699d4556c76f9d61e) 的 INT4 小样，两次基线分别对应 **3.56×** 和 **5.62×**。后者遇到磁盘慢读，T8 使用双 SSD 优化。该倍数受存储影响，不能外推到 480P。

下表是独立的 **FITQ 2.25bpw** 测试。RTX 5090 Laptop 24 GB，64 GB 内存，单 NVMe，848×480，25 fps，目标 3 秒，8 步。WF 使用本地适配 FITQ 的 [WF-MAGI2 v4.1.0](https://github.com/Work-Fisher/WF-MAGI2/releases/tag/v4.1.0)。

| 注意力 | T8 整段 | WF 整段 | T8 节时 | 峰值显存 T8 / WF |
|---|---:|---:|---:|---:|
| Sage Fine | **516.67 s** | 671.77 s | 23.1% | 16.82 / 18.19 GiB |
| Sage + SOL | **491.50 s** | 645.52 s | 23.9% | 16.78 / 18.15 GiB |

整段含编码、采样、解码和保存。两边潜空间长度相同，原生导出分别为 78 和 75 帧。每档各跑一次，缓存与实现有差异。[逐步耗时、内存和四段原片](docs/validation.md)

## 安装与权重

优先使用 Windows、支持 BF16 的 NVIDIA 显卡和本地 NVMe。测试环境为 Python 3.12、PyTorch 2.13 CUDA 13.0。沿用 ComfyUI 的 PyTorch 2.8+ 和匹配的 torchvision。加速工作流需要匹配的 Triton，Windows 实测使用 `triton-windows` 3.7.1.post27。

在 [ComfyUI Manager](https://registry.comfy.org/nodes/magi2-lightning-t8) 搜索 `magi2-lightning-t8`，认准发布者 `t8star`。手动安装可在 ComfyUI 根目录使用同一 Python 环境运行以下命令。

```shell
git clone https://github.com/T8mars/Comfyui-Magi2-Lightning-T8.git custom_nodes/Comfyui-Magi2-Lightning-T8
python -m pip install -r custom_nodes/Comfyui-Magi2-Lightning-T8/requirements.txt
```

进入节点目录。第一行下载共享组件，约 22.74 GB。第二行下载 [FITQ 1.35 分片](https://huggingface.co/IHaBiS/MAGI-2-FITQ/tree/main/1.35bpw)，约 99.17 GB。需要 2.25 时把第二行改为 `--bpw 2.25`，约 152.26 GB。两档任选其一，均可断点续传。

```shell
python tools/download_int4.py --components-only --models-dir ../../models/magi2
python tools/download_fitq.py --bpw 1.35 --models-dir ../../models/magi2
```

分片位于 `ComfyUI/models/magi2/MAGI-2-FITQ/` 下的 `2.25bpw` 或 `1.35bpw`。本节点按层读取，单体文件无法直接替代分片。已有 [INT4 ConvRot](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot) 可使用 68 / 69 号工作流。

只启用一份 T8 MAGI-2 节点，避免同名冲突。

<details>
<summary>可选加速 · 在 Windows 本地编译 CPU 解包与文件读取模块</summary>

这两项只附源码。安装 MSVC 和 Windows SDK 后，在 x64 Native Tools 命令行中进入节点目录，使用 ComfyUI 的 Python。CPU 解包模块需要 AVX2 和 F16C。

```bat
python tools/build_native.py
python tools/build_win_io.py
```

重启后会自动探测 CPU 解包模块。Windows 读取模块还需要在启动 ComfyUI 的同一个 CMD 窗口执行 `set MAGI2_T8_NATIVE_IO=1`，默认关闭。可以分别试用，在相同工作流下比较。

</details>

## 模型目录结构图

**扩散模型任选一档。** 两档 FITQ 可以并存，分别保留完整分片。音频统计文件可共用。LoRA 放在 `models/loras/`。

![ComfyUI 模型放置结构，包含 FITQ、INT4、GGUF、视觉组件、VAE 和 LoRA](docs/media/model-layout-zh.png)

**[查看每个文件的下载地址、保存位置和校验方法](docs/model-layout.md)**

## 选择工作流

重启 ComfyUI，将画布 JSON 拖入窗口，选好权重后运行。调用接口用相邻的 `api/` 目录。

- **FITQ 2.25** · [64 低显存 5 秒](example_workflows/64_T8_FITQ_低显存_480P_5秒.json) / [65 低显存 10 秒](example_workflows/65_T8_FITQ_低显存_480P_10秒.json)。默认使用 8 GiB 主机权重缓存和实验性 20 fps。
- **FITQ 1.35** · [71 小模型 5 秒](example_workflows/FITQ-1.35/71_T8_FITQ_1.35bpw_低显存_480P_5秒_内存缓存4GiB.json) · [分片指南](docs/fitq-135.md)。5 秒文戏已实测，4 GiB 主机权重缓存。体积减少约 35%，显存节省随场景变化。
- **参考与 LoRA** · [双图](example_workflows/45_T8_FITQ_双图8步.json) · [图、视频、声音](example_workflows/04_T8_图视频音混参.json) · [原生 KSampler + LoRA](example_workflows/43_T8_原生KSampler_双图与LoRA.json) · [全部工作流](example_workflows/)

追求细节先用 `sage_fine`。想再快些可试 `sage_sol_fast`，它保留首尾的 Sage 计算，中间步骤采用稀疏注意力，可能改变运动细节。缓存上限只约束权重缓存。

### 界面细节与接线

点击下图查看完整画布。双图示例先把 [sample_inputs](sample_inputs/) 中的 `aviator.jpg` 和 `fox.jpg` 复制到 `ComfyUI/input/`，也可以直接选择自己的图片。

| [71 · 低显存加载](example_workflows/FITQ-1.35/71_T8_FITQ_1.35bpw_低显存_480P_5秒_内存缓存4GiB.json) | [73 · 双 LoRA 叠加](example_workflows/FITQ-1.35/73_T8_FITQ_1.35bpw_低显存_双LoRA_480P_5秒_内存缓存4GiB.json) |
|---|---|
| [![低显存缓存与模型选择](docs/media/low-memory.png)](docs/media/low-full.png) | [![两个可选的 LoRA 节点](docs/media/loras.png)](docs/media/loras-full.png) |

| [77 · 双图参考顺序](example_workflows/FITQ-1.35/77_T8_FITQ_1.35bpw_双图多参_2秒_内存缓存4GiB.json) | [78 · 原生 KSampler 接线](example_workflows/FITQ-1.35/78_T8_FITQ_1.35bpw_原生KSampler_双图_LoRA_2秒_内存缓存4GiB.json) |
|---|---|
| [![两张示例图与多参节点](docs/media/reference.png)](docs/media/reference-full.png) | [![LoRA 与原生联合采样](docs/media/native.png)](docs/media/native-full.png) |

## 来源与许可

T8 基于 [ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper) 独立修改。感谢 [IHaBiS](https://huggingface.co/IHaBiS/MAGI-2-FITQ)、[FITQ](https://github.com/Morrowmake/fitq)、[WF-MAGI2](https://github.com/Work-Fisher/WF-MAGI2) 和 [LightX2V](https://light-ai.top/LightX2V-BLOG/posts/MAGI-2-Inference-Optimization/) 的工作。

[LICENSE](LICENSE) · [NOTICE](NOTICE) · [改动清单](docs/changes.md) · [第三方许可](THIRD_PARTY_LICENSES.md)

Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.

## T8

[B站](https://space.bilibili.com/385085361) · [YouTube](https://www.youtube.com/@T8star-Aix/) · [API](https://api.seedance.nz/sign-up?aff=5f4w) · [免费画廊](https://www.openzhenzhen.com) · [在线 AI 应用](https://www.runninghub.ai/zh-cn/user-center/1907375370302308353/userPost?inviteCode=rh-v1121) · [ComfyUI 整合包](https://pan.quark.cn/s/264edb7e36bd) · [Hugging Face](https://huggingface.co/t8star)

API 与在线应用链接含推广参数，安装和本地运行均无需注册。
