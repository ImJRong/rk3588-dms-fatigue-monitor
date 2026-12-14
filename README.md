# RK3588 DMS — 驾驶员疲劳监测

[![lint](https://github.com/ImJRong/rk3588-dms-fatigue-monitor/actions/workflows/ci.yml/badge.svg)](https://github.com/ImJRong/rk3588-dms-fatigue-monitor/actions/workflows/ci.yml)
![C++17](https://img.shields.io/badge/C%2B%2B-17-blue)
![RKNN](https://img.shields.io/badge/RKNN-2.5.0-005CED)
![License](https://img.shields.io/badge/license-MIT-green)

**简体中文** | [English](README.en.md)

在 Orange Pi 5 Plus（RK3588）上实时检测驾驶员疲劳状态：YuNet 检测人脸 → 2d106det 取 106 关键点 →
由 EAR / MAR / 头部姿态按规则分级 L0–L3，不使用分类模型。支持本地窗口与浏览器两种观看方式。

> Real-time driver fatigue monitoring on RK3588. Face detection and 106-point landmarks run on the NPU;
> fatigue is graded by geometric rules (eye aspect ratio, mouth aspect ratio, head pose) instead of a
> classifier, which keeps the output continuous, explainable, and requires only a per-driver calibration.

## 效果

<p align="center"><img src="docs/assets/demo.webp" width="560"></p>

<p align="center">
  <img src="docs/assets/state_alert.jpg" width="31%">
  <img src="docs/assets/state_closed.jpg" width="31%">
  <img src="docs/assets/state_yawn.jpg" width="31%">
  <br>
  <sub>ALERT · L0　｜　CLOSED · L2　｜　YAWN · L3</sub>
</p>

采集 640×480，输出为 ROI 方形画面（480×576）。动图为清醒 → 闭眼 → 打哈欠的连续过程。

## 为什么不用分类模型

疲劳不是一张图片的属性，是一段时间的属性：闭眼 100 ms 是眨眼，闭眼 900 ms 是微睡眠，
两者在单帧上长得一模一样。所以行业标准 PERCLOS 从一开始就按时间定义——Wierwille 等（1994）
给出的是「一分钟内眼睑闭合超过 80% 的时间占比」，NHTSA 资助的验证研究（Dinges 等，1998）
确认它是当时最可靠的警觉度指标。

三分类 CNN 的末端输出是「这一帧像哪种状态」，不是「已经闭了几秒」。闭眼 4.5 秒等于 135 帧，
每帧独立打分，中间几帧判成清醒，连续段就断了——实测最长连续只有 0.5 秒。要拿到时长，
还得在模型外面自己数帧，那时长信息已经不在模型里了。

几何判据直接给连续量：眼睛高度 ÷ 宽度（EAR，Soukupová & Čech，2016）每帧一个实数，
低于基线 40% 即判闭合，对时间积分就是闭眼时长，除以窗口就是 PERCLOS。同一个量还能逐项
排查，换人只需重校准基线（取最近 2 秒 p90），不必重训。

代价是依赖关键点精度：640×480 下眼睛约 40×15 像素，开度 50% 与完全闭合只差 2–3 像素，
半睁状态判不出来；侧脸超过约 40° 时关键点失真，需姿态门控。这两条与模型选择无关，
是分辨率的物理下限。

## 架构

```mermaid
%%{init: {'themeVariables': {'fontFamily': 'Times New Roman, SimSun, serif'}}}%%
flowchart TB
    A[摄像头 / 视频] --> B[YuNet × 2<br/>NPU 核 0 / 核 1]
    B --> C[2d106det<br/>NPU 核 2]
    C --> D[EAR / MAR / 头姿]
    D --> E[判定状态机<br/>PERCLOS · 分级 · 保持]
    E --> F[OSD 面板]
    F --> G[mp4 / CSV]
    F --> H[x264 → UDP / RTSP]
    I[TCP 5001<br/>calib / reset] -.-> E
```

检测与「关键点 + 判定 + 绘制」分线程并行。RK3588 有三个 NPU 核，两个检测实例分别绑核 0 与核 1、
轮流从同一队列取帧，关键点走核 2：一帧仍要依次走完两道工序，单帧延迟不变；下一帧能在上一帧做后处理时
就开始检测，检测吞吐翻倍——并行换的是吞吐，不是延迟。

队列深度按输入分。文件要逐帧对照基线，容量 2 且按帧号保序，一帧不丢；摄像头只保留最新，容量 1，
写满丢旧帧。视频是实时流，积压的旧帧处理完再显示，看到的就是几秒前的画面；丢一帧几乎看不出，
延迟一秒很明显。细节见 [`docs/architecture.md`](docs/architecture.md)。

## 目录

| 路径 | 内容 |
|---|---|
| `board/src/core/` | 检测、关键点、判定、PERCLOS（纯算法，无 I/O）；classifier 仅供 `dms_demo` / `dms_compare` 对照 |
| `board/src/apps/` | 进程入口。编译产物只有一个 `dms`，其余名字都是它的软链：`dms_geo` 主程序、`dms_demo` 对照链路、`dms_probe` 模型体检、调试工具 |
| `board/third_party/rknn/` | RKNN 头文件（运行库由系统提供） |
| `configs/dms.conf` | 判定阈值，改后重跑即可，无需重新编译 |
| `models/` | 运行所需权重与 ONNX 源模型，清单见 [`models/README.md`](models/README.md) |
| `research/` | Python 原型与阈值推导的实验脚本 |
| `tools/` | 模型转换、推流、观看端、诊断脚本 |
| `docs/` | 判据推导、系统架构、开发记录 |

## 快速开始

依赖（Ubuntu 22.04）：

| 组件 | 版本 | 来源 |
|---|---|---|
| gcc / g++ | 11 | `sudo apt install build-essential` |
| CMake | ≥ 3.16 | `sudo apt install cmake` |
| OpenCV | 4.5.4 | `sudo apt install libopencv-dev` |
| librknnrt | 2.5.0 | Rockchip `rknn-toolkit2` 中 `rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so`，拷贝到 `/usr/lib/` |

```bash
git clone https://github.com/ImJRong/rk3588-dms-fatigue-monitor.git ~/dms
cd ~/dms
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
```

在仓库根目录编译，产物也落在根 `build/`，与 `models/`、`configs/` 同级，因此直接在这里运行：

```bash
./build/dms_geo path/to/video.mp4 outputs/video_geo.mp4       # 离线处理
./build/dms_geo 0                                             # 实时，需先校准
```

视频或摄像头输入自备。

实时模式下按 `C` 校准（取最近 2 秒 EAR 的 p90 作为睁眼基线），`R` 重置；也可通过控制口操作：

```bash
echo calib  | nc <board-ip> 5001
echo status | nc <board-ip> 5001
```

推流：

| 方式 | 板端 | 观看端 |
|---|---|---|
| 局域网窗口 | `sh vpu_udp.sh [720p]` | `python tools/udp_view.py` |
| 浏览器 | `sh vpu_browser.sh [720p]` | `http://<board-ip>:8081` |

编码为 libx264 zerolatency，单进程完成编码与封装，输出为 ROI 方形画面。
板端默认发往 `127.0.0.1:5000`，跨机观看需指定上位机地址：

```bash
DMS_DEST=<pc-ip>:5000 sh vpu_udp.sh 720p
python tools/udp_view.py --ctrl-host <board-ip>
```

## 判定规则

| 指标 | 阈值 | 说明 |
|---|---|---|
| 睁眼基线 | 人工校准 | 最近 2 秒 EAR 的 p90 |
| 闭眼阈 | 基线 × 0.40 | 低于阈值且持续 0.5 秒确认为闭眼 |
| 回滞退出 | 基线 × 0.75 | 仅用于显示去抖 |
| 眨眼 | 0.08–0.40 秒 | 只计数，不计入 PERCLOS |
| L1 | 连续闭眼 2 秒 | — |
| L2 | 连续闭眼 3 秒；或 PERCLOS ≥ 15% 持续 5 秒 | 满足任一项 |
| L3 | 连续闭眼 5 秒；或 PERCLOS ≥ 30% 持续 3 秒 | 满足任一项 |
| 报警保持 | 6 / 8 / 10 秒 | 升级立即生效，降级需满足保持时长 |

公式推导、取点索引与文献来源见 [`docs/geometric_rules.md`](docs/geometric_rules.md)。

## 性能（板端实测）

| 项 | 数值 |
|---|---|
| 人脸检测（单核） | 17.2–23.5 ms |
| 人脸检测（双核并行，每帧分摊） | 7.0–11.0 ms |
| 106 关键点 | 4.5–4.9 ms |
| 单帧 | 9.0–12.0 ms（84–111 fps） |
| 采集帧率 | 640×480 YUYV 30 fps；1280×720 MJPG 约 26 fps |

三段测试素材分别为 1280×720、720×1280、480×854，检测输入统一缩放到 640×640。数值随 CPU 调频策略
浮动，测试时为 `ondemand`。处理吞吐高于相机帧率，实际输出帧率由相机决定。

## 已知限制

- 半睁状态无法判定：640×480 下眼睛约 40×15 像素，开度 50% 与完全闭合仅差 2–3 像素
- 单目相机无法判断是否正对镜头，校准姿势偏斜会使角度判据整体偏移
- 侧脸超过约 40° 时远侧眼睛关键点失真，由姿态门控判为无效帧
- 戴墨镜时 EAR 失效，戴口罩时 MAR 失效，当前未处理
- 光照突变不自适应，基线仅在人工校准时更新

## 文档

- [`docs/architecture.md`](docs/architecture.md) — 模块分层、数据流、线程模型
- [`docs/geometric_rules.md`](docs/geometric_rules.md) — 判据公式、阈值来源与文献
- [`docs/guide.md`](docs/guide.md) — 完整使用说明：EAR 取点、校准流程、推流参数、模型转换
- [`docs/PROGRESS.md`](docs/PROGRESS.md) — 阶段记录与问题复盘
- [`docs/board.md`](docs/board.md) — 板端部署与故障排查
- [`docs/conventions.md`](docs/conventions.md) — 目录职责、文件命名、提交标题

## 许可与声明

代码采用 MIT 许可，见 [`LICENSE`](LICENSE)。

- `2d106det` 权重源自 InsightFace，其模型许可仅限非商业研究用途；仓库收录该权重只为复现实验，商业使用需另行授权
- 本项目为研究原型，未在实车环境验证，不可直接用于量产或安全相关决策
- 仓库不含任何数据集与采集素材
