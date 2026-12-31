# MAGI-2 FITQ 1.35bpw 使用指南

使用 [IHaBiS 发布的 1.35bpw 分片目录](https://huggingface.co/IHaBiS/MAGI-2-FITQ/tree/fa76a47b76787df08007a27dd46b4c486b8e0b63/1.35bpw)。第一次先试 [71 号 5 秒](../example_workflows/FITQ-1.35/71_T8_FITQ_1.35bpw_低显存_480P_5秒_内存缓存4GiB.json)。工作流里已指定新模型，旧的 2.25bpw 工作流也可以手动切换。

## 已有 MAGI-2 环境

1. 更新整套 T8 节点，避免将新模型搭配旧版解码器。检查 ComfyUI 的 `models/magi2/MAGI-2-FITQ/1.35bpw/`，目录下直接放置 `config.json`、`magi2_fitq_manifest.json`、`core.safetensors` 和 `moe_layer_02.safetensors` 至 `moe_layer_37.safetensors`。保持原文件名，不要混用其他量化档的分片。
2. 保留原先的 Qwen3.5-27B 文本编码器、Turbo VAE、EAR VAE 和音频统计文件。双图工作流还需要视觉组件和 Wan VAE。示例使用 `Qwen3.5-27B-Q4_K_M.gguf`。安装了其他受支持的文本编码器时请在加载器里切换。音频统计文件 `audio_latent_stats.safetensors` 可放在此分片目录内，或沿用 `models/magi2/MAGI-2-INT4-ConvRot/` 下的 672 字节文件。无需另装 INT4 扩散权重。
3. 重启 ComfyUI，将 [FITQ-1.35 工作流](../example_workflows/FITQ-1.35/) 下的 JSON 拖入画布。程序调用时使用同目录下的 `api/`。在加载器里确认模型为 `MAGI-2-FITQ/1.35bpw`。扩散模型的加载、按需读取、原生 LoRA、联合采样和双路解码沿用 T8 节点。

## 下载与完整性

在插件根目录使用 ComfyUI 自带的 Python。以下三条命令依次用于检查大小和断点、补齐下载并校验、离线重新校验。已经下载和校验过模型的用户可以跳过。使用自定义模型路径时替换 `--models-dir` 参数，终点为 `magi2`。

```powershell
python tools/download_fitq.py --bpw 1.35 --models-dir ../../models/magi2 --dry-run
python tools/download_fitq.py --bpw 1.35 --models-dir ../../models/magi2
python tools/download_fitq.py --bpw 1.35 --models-dir ../../models/magi2 --verify-only
```

分片文件共 99,167,968,022 字节，约 92.36 GiB，另需共享组件和临时运行空间。脚本固定发布修订，核对 37 份权重的 SHA-256 和两份配置的 Git 对象哈希。已有分片损坏时，先移出被点名的文件再恢复下载。需要共享组件时，按照主说明安装 Qwen、视觉组件和解码器。

[模型作者](https://huggingface.co/IHaBiS/MAGI-2-FITQ) 说明单体与分片使用相同的量化权重。T8 的当前入口识别分片目录，便于断点续传、单独修复和按层从 NVMe 读取。无需下载第二份单体文件，重命名单体文件为 `core.safetensors` 也无法代替分片。

## 可选计算精度

v1.1.0 可在原图上加入 [FITQ 计算精度节点](fitq-precision.md)。对照 71 和 82 可观察 INT8 对同一片段的影响。保持默认值时使用原生投影。新图与旧图共用相同的模型分片。

## 选择工作流

| 编号 | 用途 | 采样配置 |
| --- | --- | --- |
| 71 / 72 | 848×480，5 秒 / 10 秒 | 20 fps，Sage Fine，4 GiB 主机权重缓存 |
| 73 / 74 | 与 71 / 72 同规格，增加两个可选 LoRA | 默认关闭，逐个选择并设置非零强度 |
| 75 / 76 | 显存和内存宽裕时测试吞吐 | 5 秒 20 fps / 请求 3 秒 25 fps，Sage + SOL，16 GiB 主机权重缓存，显存缓存自动分配 |
| 77 | 双图多参，640×352，2 秒 | 12.5 fps，Sage Fine，自定义参考顺序 |
| 78 | 双图、原生 KSampler、可选 LoRA | 640×352，2 秒，12.5 fps，CFG 1，Euler |
| 79 | 对白预览，848×480，10 秒 | 12.5 fps，125 帧，Sage Fine，4 GiB 主机权重缓存 |
| 80 / 81 | 与 71 / 72 同规格，改用 Sage + SOL | 20 fps，4 GiB 主机权重缓存 |

所有示例默认完整计算 8 步，不跳步，不裁剪专家，不启用 DMD。Sage + SOL 在第一和最后一步用 Sage，中间六步用 SOL。20 fps 属于实验帧率，5 秒和 10 秒分别输出 100 帧和 200 帧。25 fps 的 T8 示例按时间轴对齐后输出 78 帧，即 3.12 秒。77 和 78 可将 `sample_inputs` 中的 `aviator.jpg` 和 `fox.jpg` 放进 ComfyUI 的 input 目录，或在画布上换成自己的两张图。

**显存紧张时先试 71**。4 GiB 指主机内存中常驻的权重缓存上限。该档显存权重缓存为零，显卡仍需容纳计算中的权重、注意力和解码张量。10 秒压力偏大时先试 79，再缩短时长或降低分辨率。若机器缺少对应注意力内核，先查看采样报告里的回退次数。

**需要检查画质时**，固定种子、提示词、帧率和注意力，仅切换 1.35 和 2.25 两个模型。小模型的主要优势是减少存储和分片读取量。显存峰值还取决于激活值和解码阶段。[作者提示](https://huggingface.co/IHaBiS/MAGI-2-FITQ) 长镜头快速摇摄时，1.35 可能出现背景连续性问题。关心此类细节时请保留 2.25 做对照。

Windows 省内存读取只在匹配已知长度及头部哈希的官方核心文件时生效。启动前设置 `MAGI2_T8_PINNED_CORE=0` 可以切回通用读取路径。完整权重校验仍然由下载器负责。原有 INT4 与 FITQ 混合实验及双盘镜像使用各自的旧清单，不在本次 1.35 分片工作流范围内。
