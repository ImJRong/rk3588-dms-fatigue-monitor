# RK3588 DMS — 驾驶员疲劳监测

[![lint](https://github.com/ImJRong/rk3588-dms-fatigue-monitor/actions/workflows/ci.yml/badge.svg)](https://github.com/ImJRong/rk3588-dms-fatigue-monitor/actions/workflows/ci.yml)

**简体中文** | [English](README.en.md)

在 Orange Pi 5 Plus（RK3588）上实时检测驾驶员疲劳状态：YuNet 检测人脸 → 2d106det 取 106 关键点 →
由 EAR / MAR / 头部姿态按规则分级 L0–L3，不使用分类模型。支持本地窗口与浏览器两种观看方式。

> Real-time driver fatigue monitoring on RK3588. Face detection and 106-point landmarks run on the NPU;
> fatigue is graded by geometric rules (eye aspect ratio, mouth aspect ratio, head pose) instead of a
> classifier, which keeps the output continuous, explainable, and requires only a per-driver calibration.

## 为什么不用分类模型

三分类 CNN 在自采数据上指标很高，但对闭眼时长不敏感：同一段视频里连续闭眼 4.5 秒，
模型最长只判出 0.5 秒。关键点是回归任务，只关心五官位置，对光照与场景变化更稳；
输出为连续量，可逐项排查，换人只需重新校准基线，不必重训。

## 架构

```mermaid
flowchart LR
    A[摄像头 / 视频] --> B[YuNet<br/>NPU 核 0]
    B --> C[2d106det<br/>NPU 核 1]
    C --> D[EAR / MAR / 头姿]
    D --> E[判定状态机<br/>PERCLOS · 分级 · 保持]
    E --> F[OSD 面板]
    F --> G[mp4 / CSV]
    F --> H[x264 → UDP / RTSP]
    I[TCP 5001<br/>calib / reset] -.-> E
```

检测与「关键点 + 判定 + 绘制」拆为两级流水线，队列深度固定为 1（写满丢旧帧，排队会直接变成画面延迟），
单帧延迟不变，吞吐上限由约 31 fps 提升至约 60 fps。细节见 [`docs/architecture.md`](docs/architecture.md)。

## 目录

| 路径 | 内容 |
|---|---|
| `board/src/core/` | 检测、关键点、判定、PERCLOS、分类（纯算法，无 I/O） |
| `board/src/apps/` | 进程入口：`dms_geo` 主程序、`dms_demo` 对照链路、`dms_probe` 模型体检、调试工具 |
| `board/third_party/rknn/` | RKNN 头文件（运行库由系统提供） |
| `configs/dms.conf` | 判定阈值，改后重跑即可，无需重新编译 |
| `models/` | 运行所需权重与 ONNX 源模型，清单见 [`models/README.md`](models/README.md) |
| `src/` | Python 原型与阈值推导的实验脚本 |
| `tools/` | 模型转换、推流、观看端、诊断脚本 |
| `docs/` | 判据推导、系统架构、开发记录 |

## 快速开始

依赖：OpenCV 4.5.4、librknnrt 2.5.0、gcc 11。

```bash
cd ~/dms
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
```

`board/` 目录自包含，整体拷贝到板端即可；运行时需要仓库内的 `models/` 与 `configs/`，视频或摄像头输入自备。

```bash
./build/dms_geo path/to/video.mp4 outputs/video_geo.mp4       # 离线处理
./build/dms_geo 0                                             # 实时，需先校准
```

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

编码为 libx264 zerolatency，单进程完成编码与封装，输出为 ROI 方形画面叠加 96 px 状态栏。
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
| L1 / L2 / L3 | 连续闭眼 2 / 3 / 5 秒 | 或 PERCLOS 15% / 30%，分别持续 5 / 3 秒 |
| 报警保持 | 6 / 8 / 10 秒 | 升级立即生效，降级需满足保持时长 |

公式推导、取点索引与文献来源见 [`docs/geometric_rules.md`](docs/geometric_rules.md)。

## 性能（板端实测）

| 项 | 数值 |
|---|---|
| 人脸检测 | 16.8–21.6 ms |
| 106 关键点 | 5.1–6.5 ms |
| 单帧处理 | 22–28 ms（约 35–45 fps） |
| 采集帧率 | 640×480 YUYV 30 fps；1280×720 MJPG 约 26 fps |

处理吞吐高于相机帧率，实际输出帧率由相机决定。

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
- [`board/docs/README.md`](board/docs/README.md) — 板端部署与故障排查

## 许可与声明

代码采用 MIT 许可，见 [`LICENSE`](LICENSE)。

- `2d106det` 权重源自 InsightFace，其模型许可仅限非商业研究用途；仓库收录该权重只为复现实验，商业使用需另行授权
- 本项目为研究原型，未在实车环境验证，不可直接用于量产或安全相关决策
- 仓库不含任何数据集与采集素材
