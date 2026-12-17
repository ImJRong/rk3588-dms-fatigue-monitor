# RK3588 DMS — 驾驶员疲劳与分心监测

[![lint](https://github.com/ImJRong/rk3588-dms-fatigue-monitor/actions/workflows/ci.yml/badge.svg)](https://github.com/ImJRong/rk3588-dms-fatigue-monitor/actions/workflows/ci.yml)
![C++17](https://img.shields.io/badge/C%2B%2B-17-blue)
![RKNN](https://img.shields.io/badge/RKNN-2.5.0-005CED)
![License](https://img.shields.io/badge/license-MIT-green)

**简体中文** | [English](README.en.md)

在 Orange Pi 5 Plus（RK3588）上实时监测驾驶员疲劳与分心：
YuNet 检测人脸（双 NPU 核）→ 2d106det 取 106 关键点 → WHENet 回归头部姿态（混合量化，可抽帧）→
`GeoJudge` 按 EAR / MAR / 头姿做时序判定，输出 L0–L3 疲劳等级和 `DIST` 分心告警。
画面顶部为 112px 状态栏：四行文字信息 + 右侧头部方向圆盘。

> Real-time driver fatigue and distraction monitoring on RK3588. YuNet face detection, 106-point
> landmarks and WHENet head-pose regression run on the NPU; fatigue is graded by temporal rules
> over EAR / MAR (PERCLOS, blink, yawn) instead of a fatigue classifier, and distraction is detected
> from sustained large head-pose deviations. Output includes an on-screen status bar and head-direction dial.

## 效果

<p align="center">
  <img src="docs/assets/demo_fatigue.gif" width="46%">
  <img src="docs/assets/demo_distraction.gif" width="46%">
  <br>
  <sub>疲劳：CLOSED L1 → L2 → L3 STOP → YAWN　｜　偏头分心：DOWN 2.2s → DISTRACTED（3.0s）</sub>
</p>

<p align="center">
  <img src="docs/assets/state_alert.jpg" width="31%">
  <img src="docs/assets/state_closed.jpg" width="31%">
  <img src="docs/assets/state_yawn.jpg" width="31%">
  <br>
  <sub>ALERT · L0　｜　CLOSED · L2　｜　YAWN（L3 STOP）</sub>
</p>

默认采集 640×480，ROI 模式输出为「480×480 人脸画面 + 112px 状态栏」= **480×592**。上方 GIF 裁剪自实时推流画面并缩放到 480×592。
动图为哈欠 → 清醒 → 闭眼（L1）的连续过程。

状态栏内容：

- 第 1 行：状态灯 + 瞬时状态（ALERT / CLOSED / YAWN / NO FACE）+ 疲劳等级（L0 OK / L1 TIRED / L2 REST / L3 STOP）
- 第 2 行：PERCLOS 进度条与百分比 + `closed` / `yawn` / `blink`
- 第 3 行：分心方向与计时进度（`FORWARD` / 方向 `x.x/x.xs` / `ALERT LEFT x.xs` / `TIMER PAUSED`）+ 实时 `yaw` / `pitch`
- 第 4 行：结论大字（NORMAL DRIVING / TAKE A REST / REST SOON / STOP NOW / DISTRACTED / CANNOT MEASURE）+ EAR/MAR/基线小字
- 右侧圆盘：圆心是校准后的正前方，圆点偏移表示头部左右/上下偏转方向和幅度；外圈颜色与橙色进度弧表示大角度连续偏转计时，满圈达到 3 秒触发分心告警

## 为什么疲劳不用分类模型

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

头部姿态单独由轻量回归模型 **WHENet** 输出连续角度（不是疲劳分类器）：解决 2D 关键点几何在
正脸坐着、闭眼、歪头时角度漂移的问题，也避免把「正脸」误判成低头。眼遮挡检测已暂时移除，
当前不做遮挡门控，后续计划用轻量眼部三分类模型补上。

## 架构

```mermaid
%%{init: {'themeVariables': {'fontFamily': 'Times New Roman, SimSun, serif'}}}%%
flowchart TB
    A[摄像头 / 视频] --> B[YuNet × 2<br/>NPU 核 0 / 核 1]
    B --> C[2d106det<br/>NPU 核 2]
    C --> P[WHENet 头姿回归<br/>NPU 核 2 · 默认每 2 帧]
    C --> D[EAR / MAR]
    P --> E[GeoJudge 判定状态机<br/>PERCLOS · L0–L3 · 分心 DIST]
    D --> E
    E --> F[顶部 112px 状态栏 + 头部方向圆盘]
    F --> G[mp4 / CSV / 事件截图]
    F --> H[x264 → UDP / 浏览器]
    I[TCP 5001<br/>calib / reset / status] -.-> E
```

检测与「关键点 + WHENet + 判定 + 绘制」分线程并行。RK3588 有三个 NPU 核，两个检测实例分别绑核 0 与核 1、
轮流从同一队列取帧；关键点走核 2，WHENet 与关键点共用核 2（顺序推理，默认每 2 帧跑一次，中间帧复用上次姿态）。
一帧仍要依次走完两道工序，单帧延迟不变；下一帧能在上一帧做后处理时就开始检测，检测吞吐翻倍——并行换的是吞吐，不是延迟。

队列深度按输入分。文件要逐帧对照基线，容量 2 且按帧号保序，一帧不丢；摄像头只保留最新，容量 1，
写满丢旧帧。视频是实时流，积压的旧帧处理完再显示，看到的就是几秒前的画面；丢一帧几乎看不出，
延迟一秒很明显。细节见 [`docs/architecture.md`](docs/architecture.md)。

## 目录

| 路径 | 内容 |
|---|---|
| `board/src/core/` | 检测、关键点、WHENet 头姿、判定状态机（纯算法，无 I/O）；classifier 仅供旧 `dms_demo` / `dms_compare` 对照 |
| `board/src/apps/` | 进程入口。编译产物只有一个 `dms`，其余名字都是它的软链：`dms_geo` 主程序、`dms_demo` 旧对照链路、`dms_probe` 模型体检、调试工具 |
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
./build/dms_geo path/to/video.mp4 outputs/video_geo.mp4       # 离线处理，输出整帧叠加状态栏
./build/dms_geo 0                                             # 实时，需先校准
DMS_PIPE=1 DMS_ROI=480 ./build/dms_geo path/to/video.mp4 /tmp/out.mp4 0 > /dev/null
                                                              # 离线输出 ROI 状态栏视频（480×592）
```

视频或摄像头输入自备。

实时模式下按 `C` 校准（提示「正对镜头、睁眼、保持约 2 秒」，取最近约 2 秒有效帧的 p90 作为睁眼基线，
并记录头部角度零点），`R` 重置；也可通过控制口操作：

```bash
echo calib  | nc <board-ip> 5001
echo status | nc <board-ip> 5001
```

离线批量测试可设 `DMS_AUTO_CALIB=1`：缓存满约 2 秒且有效帧足够时自动校准一次（只用于文件/测试，实时模式仍需人工确认）。

推流：

| 方式 | 板端 | 观看端 |
|---|---|---|
| 局域网窗口 | `sh tools/vpu_udp.sh [720p]` | `python tools/udp_view.py` |
| 浏览器 | `sh tools/vpu_browser.sh [720p]` | `http://<board-ip>:8081` |

编码为 libx264 zerolatency，单进程完成编码与封装。默认采集 640×480 YUYV，ROI 480，输出 **480×592**；
`720p` 采集 1280×720 MJPG，ROI 720，输出 **720×832**。
板端默认发往 `127.0.0.1:5000`，跨机观看需指定上位机地址：

```bash
DMS_DEST=<pc-ip>:5000 sh tools/vpu_udp.sh 720p
python tools/udp_view.py --ctrl-host <board-ip>
```

## 判定规则

### 疲劳（L0–L3）

| 指标 | 阈值 | 说明 |
|---|---|---|
| 睁眼基线 | 人工校准 / 离线自动校准 | 最近约 2 秒有效帧 EAR 的 p90 |
| 闭眼阈 | 基线 × 0.40 | 低于阈值且持续 0.5 秒确认为闭眼 |
| 回滞退出 | 基线 × 0.75 | 仅用于显示去抖 |
| 眨眼 | 0.08–0.40 秒 | 只计数，不计入 PERCLOS |
| 哈欠 | MAR > 0.50 持续 1.2 秒 | 只计数，不参与疲劳分级 |
| L1 | 连续闭眼 2 秒 | — |
| L2 | 连续闭眼 3 秒；或 PERCLOS ≥ 15% 持续 5 秒 | 满足任一项 |
| L3 | 连续闭眼 5 秒；或 PERCLOS ≥ 30% 持续 3 秒 | 满足任一项 |
| 报警保持 | L1 6 s / L2 8 s / L3 10 s | 升级立即生效，降级需满足保持时长 |

PERCLOS 窗口 60 秒，按时间记账；闭眼中间短暂 EAR 越线容忍 0.60 秒，避免一段闭眼被切碎。

### 分心（DIST，独立于疲劳等级）

| 指标 | 阈值 | 说明 |
|---|---|---|
| 起算偏离角 | 15° | 头部偏转超过该角计入 30 秒 DIST 时间占比 |
| 回到正前方 | 11° | 回差，避免方向文字和 DIST 抖动 |
| 左右分心角 | yaw ≥ 45° | 持续 3 秒触发 `DISTRACTED` |
| 上下分心角 | pitch ≥ 30° | 低头/抬头持续 3 秒触发 `DISTRACTED` |
| 累计窗口 | 30 秒 | `dist_ratio` 为窗口内偏离前方时间占比，占比本身不直接报警 |

分心计时只在「有效帧 + 清醒睁眼 + 非张嘴」时累计。闭眼、哈欠或无效帧会让 3 秒计时
**暂时冻结**：若在 0.40 秒（`blink_max_sec`）内恢复有效清醒帧，保留原进度继续计时；超过 0.40 秒
仍未恢复才清零。短暂眨眼不会打断已累计的偏转进度，持续闭眼/持续哈欠则不会把疲劳误算成分心。
闭眼、打哈欠时，只要头姿仍由 WHENet 给出，`yaw` / `pitch` 数字和圆盘仍照常显示。

公式推导、取点索引、校准质检与文献来源见 [`docs/geometric_rules.md`](docs/geometric_rules.md)。

## 性能（板端实测）

当前版本（含 WHENet 头姿，`DMS_POSE_EVERY=2`）实测口径：

| 项 | 数值 | 口径 |
|---|---|---|
| 实时采集帧率 | 28.4–28.5 fps | 640×480 YUYV，板端 live 日志（2026-12-17） |
| 检测分摊耗时 | 11.6 ms/帧 | 同上，双检测线程绑 NPU 核 0/1 |
| 关键点 + WHENet 分摊耗时 | 16.4 ms/帧 | 同上，WHENet 与关键点共用核 2、每 2 帧推理一次 |
| 绘制耗时 | 0.9–1.1 ms/帧 | 同上 |
| 离线 test3 | 30.0 ms/帧（检测 18.5 + 关键点/WHENet 11.5） | 720×1280，1400 帧，ROI 管道模式 |

检测与关键点/WHENet 分线程并行，单帧耗时不能直接相加；输出帧率主要受视频源/相机限制。
720p MJPG 相机采集上限约 26–28 fps。数值随 CPU 调频策略浮动。

## 已知限制

- 眼遮挡检测已暂时移除：当前不识别手、眼镜、纸条等遮挡；2d106det 在遮挡时仍强制输出 106 点，遮挡帧的 EAR/角度可能不可信，后续计划用轻量眼部三分类模型补齐
- WHENet 仍在 2d106det 关键点成功后才运行；关键点彻底失败时本帧显示 `CANNOT MEASURE`，角度为 `--`
- 半睁状态无法稳定判定：640×480 下眼睛约 40×15 像素，开度 50% 与完全闭合仅差 2–3 像素
- 单目相机无法判断是否正对镜头，校准姿势偏斜会使角度判据整体偏移
- 戴墨镜时 EAR 失效，戴口罩时 MAR 失效；遮挡检测暂未启用
- 光照突变不自适应，基线只在人工校准时更新
- 本项目为研究原型，未在实车环境验证，不可直接用于量产或安全相关决策

## 文档

- [`docs/architecture.md`](docs/architecture.md) — 模块分层、数据流、线程模型、输出与配置
- [`docs/geometric_rules.md`](docs/geometric_rules.md) — EAR/MAR/WHENet 头姿、校准、疲劳与分心判据、已知限制与文献
- [`docs/guide.md`](docs/guide.md) — 完整使用说明：参数、校准、推流、输出布局、模型转换
- [`docs/PROGRESS.md`](docs/PROGRESS.md) — 阶段记录与问题复盘
- [`docs/board.md`](docs/board.md) — 板端部署与故障排查
- [`docs/conventions.md`](docs/conventions.md) — 目录职责、文件命名、提交标题

## 许可与声明

代码采用 MIT 许可，见 [`LICENSE`](LICENSE)。

- `2d106det` 权重源自 InsightFace，其模型许可仅限非商业研究用途；仓库收录该权重只为复现实验，商业使用需另行授权
- WHENet 权重来自公开项目，商业使用前请确认上游许可
- 本项目为研究原型，未在实车环境验证，不可直接用于量产或安全相关决策
- 仓库不含任何数据集与采集素材