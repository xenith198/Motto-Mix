# Motto-Mix

[English](README.md) | 简体中文

Motto-Mix 是面向音乐播放器的自动混音模型。给定按播放顺序排列的两首歌，它会寻找前曲适合退出的乐句和后曲适合进入的小节，决定两者如何对拍、何时交接，并生成一段可以插入播放队列的立体声音频。

模型由数字信号处理和音乐规则组成，默认无需下载神经网络权重。播放器负责解码、队列管理和音频输出。仓库提供 [Python 接口](motto_mix.py)、[命令行工具](automix.py) 和 [Android Demo](android/README.zh-CN.md)。APK 用于演示播放期间的后台分析、切入点标记和跳转试听。

## 模型如何选点

模型在**前曲的后半段**找出口，在**后曲的前半段**找入口。两首歌各自按实际长度计算。假设前曲长 4 分钟，后曲长 3 分钟，搜索范围分别是前曲的 2 分至 4 分和后曲的开头至 1 分 30 秒。

模型在这个范围内选择混音起点，常规混音片段的重叠长度为 8、16 或 32 拍。两首歌都是 120 BPM 时，16 拍的重叠段持续 8 秒。模型也可以让一小节尾奏自然收束，再引入后曲的重拍。

1. **定位节拍和乐句。** 模型用声音起始时刻、低频重音和能量变化估计拍速与小节起点，再结合和声与人声活动划分段落。
2. **判断人声能否自然交接。** 模型比较左右声道的共同成分与差异，估计中央前景和各频段的声像宽度。它会避开两段强人声同时出现的位置，尽量保留完整唱句。居中的乐器也可能被识别为前景。
3. **选择处理方式。** 模型比较候选片段的节奏重音、音色、和声与响度。前曲仍在演唱时，可以压低后曲伴奏的中频，给人声留出空间。鼓点清晰时，可以逐步交接低频，配合动态扫频突出下一小节的重拍。
4. **生成混音片段。** 模型先选定方案，再按逐拍时间表用 Rubber Band R3 变速并保持音高。只渲染选定的片段，不对成品重新打分。

当前模型适合节拍稳定、每小节四拍的立体声歌曲。拍点不可靠、风格差距过大或缺少合适乐句时，模型返回 `ChangeTrack`。播放器可以继续播放前曲并提示换歌。模型不会自动改用普通交叉淡化。

## 快速试听

在仓库根目录使用 Python 3.12，并确保系统可加载支持 R3 引擎的 Rubber Band 3 动态库。以下命令以 Debian 12 为例，Python 环境需另行准备。

```sh
sudo apt install librubberband2
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-mix.txt
python automix.py A.flac B.flac --out demo-mix
```

每首立体声歌曲的最低时长为 45 秒，输出目录须尚未创建。成功后，`preview.flac` 提供带前后文的 24 位试听片段，`report.json` 记录切入位置、拍速、处理方式和各阶段耗时。默认保持输入顺序，添加 `--both-orders` 可比较两个方向。

命令行默认采用立体声分析。若已有 Breeze 权重，先运行 `python -m pip install -r requirements-clarity.txt` 安装 ONNX Runtime，再给命令行添加 `--model /path/to/mss-model.onnx`。仓库不附带权重。

## 接入自己的播放器

### 1. 在后台准备混音

将仓库根目录加入 Python 模块搜索路径。模型接收两首完整歌曲的 PCM 数组或 NumPy 内存映射文件。采样率为 44,100 Hz，数据类型为 `float32`，形状为 `(帧数, 2)`，每帧依次为左、右声道，通常取值在 -1 到 1 之间。已有解码器可以直接提供符合条件的 PCM。

下面的示例使用仓库自带的解码器。实际项目可以在开始播放 A 后，在后台线程准备混音片段。每次任务使用独立的缓存路径。歌曲越长，分析量和缓存需求通常越大，建议在确定下一首歌后尽早开始。

```python
from pathlib import Path

import numpy as np

from motto_mix import RATE, prepare
from planner import ChangeTrack
from trackio import decode

a = decode(Path("A.flac"))
b = decode(Path("B.flac"))
cache = Path("join.f32")

def show_cue(frame):
    print(f"切入点 {frame / RATE:.2f} 秒")

route = prepare(a, b, cache, on_cue=show_cue)
if isinstance(route, ChangeTrack):
    print(route.reason, route.message)
else:
    join = np.memmap(cache, mode="r", dtype="<f4", shape=(route.join_frames, 2))
    segments = (a[:route.start], join, b[route.resume:])
    print(route.choice.strategy, route.choice.beats, "拍")
    print(f"后曲接管时间 {route.handoff / RATE:.2f} 秒")
```

`prepare` 是同步调用，需要能提前读取两首歌。请在音频回调之外执行。`on_cue` 在选点完成后触发，可先更新界面。等函数成功返回，再启用跳转和缓存播放。解码失败、PCM 格式错误、缺少动态库或缓存写入失败时，调用方需处理异常并丢弃本次缓存。

### 2. 用同一条时间轴输出音频

示例中的 `segments` 是三个数组视图，播放器按顺序分块读取即可。若 A 已在播放，只需从当前帧继续读到 `start`。缓存为无文件头的小端双声道浮点 PCM，每帧 8 字节。下面的帧位置均从 0 开始，除以 44,100 即可换算为秒。

| 字段 | 单位 | 播放器的用法 |
| --- | --- | --- |
| `start` | 输出帧 | 在这一帧停止读取 A，开始读取缓存。缓存含切入前的原曲片段 |
| `cue` | 输出帧 | 标记混音起点。跳到这里时，从缓存的 `cue - start` 帧开始读 |
| `handoff` | 输出帧 | 后曲接管的时刻，可在这里切换曲名和封面 |
| `join_frames` | 帧数 | 缓存长度。读到输出帧 `start + join_frames` 时切回原曲数据 |
| `resume` | B 的原曲帧 | 缓存播完后，从 B 的这一帧继续读取 |
| `choice.a_start` 和 `choice.b_start` | 原曲秒数 | 两首歌参与混音的起点，供界面展示或调试 |

输出总帧数为 `start + join_frames + len(b) - resume`。后曲在缓存内已经播放了一段，从 `choice.b_start` 恢复会重复播放。连续播放请读取 `join.f32`。`route.preview` 的两端有独立试听用的淡入淡出，适合单独导出。

### 3. 处理队列变化

- 用户更换下一首歌时，取消旧任务或丢弃旧结果，避免把上一对歌曲的缓存接到新队列中。
- 如果音频输出已经写过 `start`，继续播放 A，保留手动跳转试听的选项。此时直接从缓存开头播放会重复一段音频。
- 收到 `ChangeTrack` 时，可用 `reason` 区分 `unsupported_track`、`unreliable_beats`、`style_mismatch` 和 `no_candidate`，用 `message` 显示换歌提示。

## Android 参考实现

[Android Demo](android/README.zh-CN.md) 使用 Chaquopy 调用同一套 Python 模型。构建时，[prepare.sh](android/prepare.sh) 会复制模型源码并编译 Rubber Band，依赖配置见 [app/build.gradle.kts](android/app/build.gradle.kts)。Kotlin 端从返回的 JSON 读取 `handoffFrame` 和 `joinFrames`，分别对应 Python 的 `handoff` 和 `join_frames`。

| 文件 | 负责的工作 |
| --- | --- |
| [mobile.py](android/app/src/main/python/mobile.py) | 分块解码、重采样、映射 PCM 缓存并调用模型 |
| [Engine.kt](android/app/src/main/java/com/skyline/mottomix/Engine.kt) | 连接 Kotlin 与 Python，转发进度和切入点，按需调用 Breeze |
| [Studio.kt](android/app/src/main/java/com/skyline/mottomix/Studio.kt) | 在后台准备混音，管理任务和播放状态 |
| [Timeline.kt](android/app/src/main/java/com/skyline/mottomix/Timeline.kt) | 用一个 AudioTrack 连续输出三段音频，处理跳转和错过切入点的情况 |

## 许可证

Motto-Mix 的原创源码采用 [Apache License 2.0](LICENSE)。第三方依赖和可选模型权重保留各自的许可条款。

Android Demo 包含 [Rubber Band](https://github.com/breakfastquay/rubberband/tree/2be46b0dffb13273a67396c77bc9278736bb03d2#licence)。按上游说明，对外分发包含该库的 APK 时需遵守 GPL 的要求并提供对应源码，或取得适用的商业授权。

[公开版 Demo APK](https://github.com/xenith198/Motto-Mix/releases/tag/0.1.0-Preview) 整体按 [GNU GPL v3](android/GPL-3.0.txt) 分发。发布页提供 Demo 源码和构建所用版本的 Rubber Band 源码。
