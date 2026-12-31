**简体中文**　/　[English](fitq-cache-en.md)

# MAGI-2 Lightning T8 · 自动专家缓存

从 v1.2.0 起，节点可以按实际可用内存为 FITQ 分配专家缓存。[返回首页](../README.md) · [工作流图库](workflow-images.md) · [原始计时](fitq-120.json)

## 先用 97 号

重启 ComfyUI，拖入 [97 号 PNG](media/workflows/97.png)，改提示词后运行。生成 10 秒用 [98 号](media/workflows/98.png)。两份模板均为 848 × 480、20 fps、8 个完整步骤、完整路由、Sage Fine、INT8 计算。要用 BF16，在计算精度节点把 dense 和 experts 都改为 bf16。

[完整工作流和 API 图](../example_workflows/FITQ-cache/)　·　[模型与下载位置](model-layout.md)

| 设置 | 用法 |
| --- | --- |
| 专家路由与读取策略 → ram_policy | 选择 `fitq_auto`，用于 Windows NVMe、按层分片的 FITQ 模型、预取和完整路由。 |
| 显存与预取 → ram_cache_gb | `-1` 自动，正数限制主机权重缓存总量，单位 GiB，包括主干、缩放参数和专家编码。`0` 关闭主机缓存。 |
| 显存与预取 → vram_cache_gb | 模板设为 `0`，把显存留给计算。手动设置 `-1` 可尝试显存缓存，可能改变分块和输出。 |
| 查看路由与计时 | 查看实际缓存、常驻专家数、覆盖层数和内存回收记录。 |

## 不同内存的机器

- **32 GB** 可用自动档。可用量较低时优先缓存主干。希望限制到 4 GiB 时用 [82 号](media/workflows/82.png) 或 [83 号](media/workflows/83.png)。
- **64 GB** 先试 97 或 98。同时运行其他应用可以把自动档上限设成 16。实际进程还要容纳编码、解码、临时缓冲和框架，工作集可能明显高于缓存上限。
- **128 GB** 仍按实时可用量分配。关闭显存权重缓存时，全部 1.35 专家编码、缩放参数和 4 GiB 主干预算合计约 73.28 GiB。系统和运行时另需空间。已按实际模型头核对容量，未在 128 GB 实机测试。

自动档同时考虑可用内存和 Windows 剩余提交额度，填充前会再检查一次，计划预留至少 12 GiB。预算低于 7 GiB 时优先缓存主干。步间可用量低于 8 GiB 时，尝试释放专家缓存，目标恢复到约 10 GiB 可用或释放全部可回收专家。无法保证抵御其他程序突然的大额分配。

内存命中仍需把权重传给显卡。速度同时受注意力计算、频率和读写重叠影响。常驻范围是一次采样的多步复用，默认不跨队列持有。

## 手动对照

92、93 号申请连续专家缓存，上限 24 GiB，94 号为 16 GiB。95 号按首次使用频率保留，可能造成大量分散读取，仅供实验。96 号优先缓存主干。旧工作流沿用原设置。

请遵守原项目与模型的许可证和非商业使用范围。


[![97 号 · 5 秒自动专家缓存](media/workflows/97.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/97.png)

## 自动档省了多少读取

同一段倒茶对白，848×480、20 fps、5 秒、完整 8 步、种子 42，1.35bpw、INT8、Sage Fine、无 LoRA。显存权重缓存关闭，PyTorch 分配器上限 10.5 GiB。点击编号下载工作流，或[播放有声原片](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-int8.mp4)。


| ID | 缓存 / Cache GiB | 进程峰值 / Working set GiB | 8 steps (s) | Total (s) | 专家读取 / Staged GB | SSD GB |
|---|---:|---:|---:|---:|---:|---:|
| [82](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/82.png) | 4.00 | 9.34 | 592.06 | 634.38 | 580.33 | 712.64 |
| [97](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/97.png) | 22.37 | 27.70 | 561.56 | 600.82 | 442.88 | 574.37 |
| [92](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/92.png) | 22.37 | 27.69 | 532.16 | 568.99 | 442.88 | 575.27 |
| [96](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/96.png) | 22.50 | 25.41 | 533.01 | 570.82 | 555.58 | 596.27 |

97 号采样启动时可用 36.84 GiB，常驻 36 层的 35,049 份专家编码，共 15.84 GiB。相对 82 号，专家分批读取减少 **23.7%**，整盘读取减少 **19.4%**，总耗时减少 **5.3%**，进程内存峰值增加 18.36 GiB。四份样片的 100 帧 RGB24 像素和解码 PCM 音频逐项一致。文件封装和工作流元数据可能不同。

专家读取包含分片对齐开销，SSD 为整块设备的读数，含主干权重和其他活动，两者不可相加。92 与 97 的实际用量近似、专家读取相同，耗时仍相差约 32 秒。多次取样才能判断小幅速度差异。

## FP8、INT8 与原生投影

另一组 480p 文戏使用 16 GiB 主机缓存上限和自动显存缓存，适合显存充足的机器。请求 3 秒，实际 78 帧、25 fps、3.12 秒，32,070 tokens。首尾两步用 Sage，中间六步用 SOL。完整路由，8 步，种子 42，无 LoRA。三份工作流只改变稠密和专家投影精度以及保存路径，未设显存分配器限额。

| 工作流 / Workflow | 8 steps (s) | Total (s) | VRAM (GiB) | SSIM Y vs 76 | Video + audio |
|---|---:|---:|---:|---:|---|
| [76 · BF16](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/76.png) | 483.69 | 530.17 | 16.45 | 1.000 | [MP4](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-sol-bf16.mp4) |
| [85 · FP8](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/85.png) | 403.30 | 441.13 | 16.29 | 0.947 | [MP4](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-sol-fp8.mp4) |
| [91 · INT8](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/91.png) | 379.88 | 416.15 | 16.16 | 0.963 | [MP4](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-sol-int8.mp4) |

85 号运行了 53,568 次 FP8 稠密投影和 188,080 次 FP8 专家投影，投影结果回到 BF16。FP8 与 INT8 的整段耗时分别减少 16.8% 和 21.5%。SSIM 只表示与本次 BF16 样片的逐帧亮度相似度，不能判断动作、口型或其他镜头的好坏。[算子支持与回退条件](fitq-precision.md)

两组均使用 RTX 5090 Laptop 24 GB、64 GB 内存、Windows、单 NVMe，每档各跑一次。显存是整卡峰值，含桌面占用。不同分组的帧数、缓存和注意力策略不同，不能把两组提速相乘。98 号已验证工作流导入，本表未计入 10 秒自动档推理。
