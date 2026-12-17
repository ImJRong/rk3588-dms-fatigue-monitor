# 使用说明

项目概览与快速开始见根目录 `README.md`，本文为完整使用说明：部署、参数、校准、状态栏、推流与模型转换。
平台为 Orange Pi 5 Plus（RK3588），Python 原型在 `research/`，板端 C++ 在 `board/`。

主链路：

```
视频帧 → YuNet 检测人脸（双 NPU 核）
       → 2d106det 取 106 关键点（NPU 核 2）
       → WHENet 回归头姿（NPU 核 2，默认每 2 帧）
       → EAR / MAR + GeoJudge
       → L0–L3 疲劳 + DIST 分心 + 112px 状态栏/圆盘
```

疲劳判定使用 EAR / MAR / 头姿等可测量与时序规则，不使用疲劳分类模型；头姿使用 WHENet 回归模型。
判据推导见 [`geometric_rules.md`](geometric_rules.md)。

## 目录

| 路径 | 内容 |
|---|---|
| `research/` | Python 原型与阈值推导脚本 |
| `board/` | 板端 C++ 源码与 CMake 工程 |
| `configs/dms.conf` | 判定阈值配置（缺失项用代码默认值） |
| `models/` | RKNN 模型与 ONNX 源模型，清单见 [`models/README.md`](../models/README.md) |
| `tools/` | 模型转换、推流、观看器、诊断脚本 |
| `docs/` | 判据推导、架构、进度与部署记录 |

## 环境

板端（Ubuntu 22.04）：

| 组件 | 版本 | 说明 |
|---|---|---|
| gcc / g++ | 11 | `sudo apt install build-essential` |
| CMake | ≥ 3.16 | `sudo apt install cmake` |
| OpenCV | 4.5.4 | `sudo apt install libopencv-dev` |
| librknnrt | 2.5.0 | Rockchip `rknpu2` 运行库，拷到 `/usr/lib/` |
| ffmpeg | 4.4.2 | 推流与离线转码，需含 libx264 |

Python 原型在 PC 上使用 Miniconda 环境 `yolo`（Python 3.11、opencv-python、onnxruntime、numpy、matplotlib）。
模型转换依赖 rknn-toolkit2 2.5.0，需在 Linux 环境（如 WSL 或板端）安装。

## 编译与运行

```bash
cd ~/dms
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
```

默认 Release；Debug 不做优化，推理耗时增加数倍。

```bash
# 离线处理：输出整帧 W×H，顶部叠加 112px 状态栏
./build/dms_geo path/to/video.mp4 outputs/video_geo.mp4

# 离线 ROI 输出：输出 480×(480+112) = 480×592，需要管道模式
DMS_PIPE=1 DMS_ROI=480 DMS_AUTO_CALIB=1 ./build/dms_geo data/videos/test3.mp4 /tmp/test3.mp4 0 > /dev/null

# 实时摄像头：先按 C 校准
./build/dms_geo 0

# 模型体检
./build/dms_probe models/face_detection_yunet_2023mar.rknn path/to/photos
```

`dms_geo` 参数：`<视频路径|设备号|-> [输出 mp4] [fps]`；输出填 `-` 表示不写视频。
不设 `DMS_PIPE` 时离线输出整帧 `W×H`，状态栏直接贴顶（`draw_panel`），不做 ROI 裁剪。

### 常用环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `DMS_PIPE` | 未设置 | 管道模式：处理后的帧写 stdout，日志写 stderr；ROI 合成仅在此时生效 |
| `DMS_ROI` | 0 | ROI 边长（像素）；管道模式且 ≥128 时输出 `side × (side+112)` |
| `DMS_AUTO_CALIB` | 未设置 | 文件/测试用：`lm_ok` 且缓存有效帧 ≥40 时自动校准一次 |
| `DMS_DET_WORKERS` | 2 | YuNet 检测线程数（1–2） |
| `DMS_CORE_DET` | 0 | 检测首核，第二路自动用下一核 |
| `DMS_CORE_LM` | 2 | 2d106det 绑定 NPU 核 |
| `DMS_CORE_POSE` | 2 | WHENet 绑定 NPU 核（默认与关键点共用） |
| `DMS_POSE_EVERY` | 2 | WHENet 每 N 帧推理一次，中间帧复用上次姿态 |
| `DMS_W` / `DMS_H` / `DMS_FMT` | 640 / 480 / YUYV | 摄像头分辨率与像素格式；720p 用 `1280/720/MJPG` |
| `DMS_BUFS` | 2 | V4L2 采集缓冲帧数 |

阈值配置文件路径固定为运行目录下的 `configs/dms.conf`，没有环境变量覆盖入口。

## 校准

实时模式默认未校准，顶部显示 `WAIT CALIB`，所有帧状态为 `CALIB`。校准需要人工确认：

- 按 `C` 或 TCP 5001 发送 `calib`：取最近约 2 秒缓存的有效帧做质检，通过后写入基线并记录头姿零点
- 按 `R` 或发送 `reset`：清空校准、基线、零点、PERCLOS 历史、次数统计和分心状态

校准要求与质检（详见 `geometric_rules.md` 第五节）：

1. 画面中有效帧 ≥15；正对镜头、眼睛睁开、头部稳定约 2 秒
2. 睁眼基线不是固定值，取 `p90(EAR)`；角度零点取 pitch/yaw/roll 的中位数
3. 质检失败返回 `NO_FACE` / `EYES_NOT_OPEN` / `UNSTABLE` / `NOT_FORWARD`，不覆盖既有基线
4. 配置文件阈值：`calib_yaw_max_deg=25`、`calib_pitch_max_deg=60`、`calib_pose_jitter_max_deg=6`

离线批量测试可加 `DMS_AUTO_CALIB=1` 自动校准一次；实时模式不要自动校准，避免把闭眼/歪头取样成基线。

## 判定规则摘要

| 指标 | 默认阈值 | 说明 |
|---|---|---|
| 睁眼基线 | 最近约 2 秒 p90 | 人工校准 / 离线自动校准 |
| 闭眼阈 | 基线 × 0.40 | 低于阈值且累计 0.5 秒确认闭眼，回溯计入 PERCLOS |
| 回滞退出 | 基线 × 0.75 | 只影响显示状态 |
| 眨眼 | 0.08–0.40 秒 | 只计数，不进 PERCLOS |
| 哈欠 | MAR > 0.50 持续 1.2 秒 | 一次事件只计一次，允许 0.35 秒中断；不参与分级 |
| L1 | 连续闭眼 2 秒 | 轻度疲劳 |
| L2 | 连续闭眼 3 秒；或 PERCLOS ≥ 15% 持续 5 秒 | 任一满足 |
| L3 | 连续闭眼 5 秒；或 PERCLOS ≥ 30% 持续 3 秒 | 任一满足 |
| 报警保持 | L1 6 s / L2 8 s / L3 10 s | 升级立即，降级需等保持时长 |
| 分心起算 | 偏离前方 ≥ 15° | 计入 30 秒窗口 `dist_ratio`，占比本身不报警 |
| 分心告警 | yaw ≥ 45° 或 pitch ≥ 30°，持续 3 秒 | 方向文字显示进度，满 3 秒显示 `DISTRACTED` |

分心计时仅在有效、清醒睁眼、非张嘴帧累计；闭眼/哈欠/无效帧时冻结，0.40 秒内恢复继续，超过清零。
普通眨眼不会清零已累计进度。完整公式、门控与暂停规则见 [`geometric_rules.md`](geometric_rules.md)。

## 输出布局

顶部状态栏固定高 112px，左侧四行文字 + 右侧头部方向圆盘：

```
● ALERT                         L0 OK     ╭───────╮
PERCLOS ████░░░░ 12%  closed 0.1s yawn 0 blink 24/m  │   ●   │  ← 圆点偏移=方向/幅度
FORWARD                               yaw +1 pitch -2 │       │  ← 外圈+进度弧=分心计时
NORMAL DRIVING                  EAR 0.18 MAR 0.27 ...╰───────╯
```

- 第 1 行：状态灯 + 瞬时状态（`ALERT` / `CLOSED` / `YAWN` / `NO FACE`）+ 等级（`L0 OK` / `L1 TIRED` / `L2 REST` / `L3 STOP`）
- 第 2 行：PERCLOS 条与百分比 + `closed`（连续闭眼秒数）/ `yawn`（60 秒内次数）/ `blink`（次/分）
- 第 3 行：分心状态 + 角度读数
  - `FORWARD`：正前方；`LEFT 20` / `RIGHT 18` / `DOWN 12` / `UP 10`：偏离方向与角度
  - `LEFT 1.2/3.0s`：同方向大角度偏转累计中；`ALERT LEFT 3.0s`：已达到 3 秒（方向名随实际方向变化）
  - `TIMER PAUSED`：仅在已有累计进度（`distract_sec > 0`）且当前闭眼/张嘴/无效时出现；普通眨眼无进度不显示
  - `yaw +1 pitch -2`：实时角度；未校准或头姿不可用时 `yaw -- pitch --`
- 第 4 行：结论大字 + 小字
  - 结论：`NORMAL DRIVING` / `TAKE A REST` / `REST SOON` / `STOP NOW` / `DISTRACTED` / `CANNOT MEASURE`
  - 小字：`EAR 0.18 MAR 0.27 base 0.19`（窗口填充后），或 `warm-up`，或校准/控制口回执
- 右侧圆盘：横轴按 45°、纵轴按 30° 归一化；圆点位置表示 yaw/pitch 方向和幅度。外圈颜色：绿=正前/正常，橙=大角度偏转或计时中，红=分心告警，灰=无有效头姿。橙色进度弧 12 点起顺时针，满一圈=持续满 3 秒

显示文字有 0.25 秒最短驻留与严重度优先，仅用于大字状态防抖；`TIMER PAUSED`、圆盘和角度数字使用未去抖的原始状态。
闭眼或打哈欠时，只要 WHENet 仍给出头姿，`yaw/pitch` 和圆盘继续显示，不会暂停角度检测。

### 输出文件与快照

| 输出 | 路径 | 说明 |
|---|---|---|
| 离线视频 | 参数指定 mp4 | 不设 `DMS_PIPE` 为整帧 `W×H` 贴状态栏；设 `DMS_PIPE` + `DMS_ROI>=128` 为 `side × (side+112)` |
| 离线 CSV | `outputs/<视频名>_geo.csv` | 逐帧判定结果 |
| 实时 CSV | `outputs/live_frames.csv` | 实时逐帧结果 |
| 事件图 | `outputs/events/L{级别}_{帧号}_{时间}s.jpg`、`DIST_{方向}_{帧号}_{时间}s.jpg` | 等级上升/分心告警时保存 |
| 实时快照 | `outputs/live/last.jpg` | 摄像头非管道模式每 3 帧写入原始帧（不含状态栏） |

CSV 表头：

```
frame,time_sec,state,ear,mar,pitch,yaw,closed_sec,perclos,yawns,blink_per_min,level,conclusion,dist_ratio,dist_sec,dist_dir,dist_alert
```

摄像头模式画面做水平镜像，`dist_dir` 的左右标签已交换以与镜像画面一致；文件模式保持原画面口径（`yaw>0` 标为 `LEFT`）。
`dist_dir`：0=前方，1=左，2=右，3=下（低头），4=上（抬头）。

### 控制口

TCP 5001，单行文本协议，一次连接一条命令：

```bash
echo calib  | nc <板端IP> 5001   # 质检并校准，返回 OK base=... thr=... 或错误码
echo reset  | nc <板端IP> 5001   # 清空校准与累计状态
echo status | nc <板端IP> 5001   # 返回校准/基线/角度/分心状态
```

浏览器页面上的 `C` / `R` 按钮经 `tools/ctrl_page.py` 转发同一协议。

## 推流

编码为 libx264 zerolatency，单进程完成编码与封装，无中间 FIFO；`DMS_ENC=mpp` 可切回 MPP 硬编链路。

| 方式 | 板端命令 | 观看端 |
|---|---|---|
| 局域网窗口 | `sh tools/vpu_udp.sh [default\|720p]` | PC 上 `python tools/udp_view.py` |
| 浏览器 | `sh tools/vpu_browser.sh [default\|720p]` | `http://<板端IP>:8081`（MediaMTX WebRTC） |

| 命令 | 采集 | 输出（含 112px 状态栏） | 码率 | 时间戳帧率 |
|---|---|---|---|---|
| `sh tools/vpu_udp.sh` | 640×480 YUYV | 480×592 | 3 Mbps | 30 |
| `sh tools/vpu_udp.sh 720p` | 1280×720 MJPG | 720×832 | 6 Mbps | 25 |

ROI 边长跟随采集短边，两种模式取景一致，仅分辨率不同；`DMS_ROI=0` 输出整幅画面（判定始终用整幅画面，ROI 只影响传输内容）。
单项参数可用环境变量覆盖：`DMS_ROI` / `DMS_BPS` / `DMS_GOP` / `DMS_FPS` / `DMS_PRESET` / `DMS_ENC` / `DMS_DEST` / `DMS_W` / `DMS_H` / `DMS_FMT`。`sh tools/vpu_udp.sh help` 查看用法。

默认目标为 `127.0.0.1:5000`，跨机推流须显式指定：

```bash
DMS_DEST=<pc-ip>:5000 sh tools/vpu_udp.sh 720p
python tools/udp_view.py --ctrl-host <board-ip>
```

关键帧间隔 15 帧（25 fps 下约 0.6 秒）。间隔过大时丢包后需等待下一个 I 帧才恢复，表现为画面冻结。

## 性能（当前版本，含 WHENet）

| 项 | 数值 | 口径 |
|---|---|---|
| 实时采集帧率 | 28.4–28.5 fps | 640×480 YUYV，板端 live 日志（2026-12-17） |
| 检测（双核分摊） | 11.6 ms/帧 | 同上 |
| 关键点 + WHENet（每 2 帧） | 16.4 ms/帧 | 同上，WHENet 与关键点共用核 2 |
| 绘制 | 0.9–1.1 ms/帧 | 同上 |
| 离线 test3 | 30.0 ms/帧（检测 18.5 + 关键点/WHENet 11.5） | 720×1280，1400 帧，ROI 管道 |

检测与后处理分线程并行，不能把各段数字简单相加；实际输出帧率由视频源/相机决定。数值随 CPU 调频策略浮动。

摄像头裸采上限（与判定程序无关）：

| 格式 | 分辨率 | 实测 |
|---|---|---|
| YUYV | 640×480 | 30.0 fps |
| MJPG | 1280×720 | 27.6 fps |
| MJPG | 1920×1080 | 24.0 fps |
| YUYV | 960×544 | 20.8 fps |
| YUYV | 800×480 | 23.4 fps |

## 模型转换

关键点模型（rknn-toolkit2 2.5.0 环境）：

```bash
python tools/convert_landmark.py
```

脚本从 `tools/calib_list.txt` 的 399 张图中筛出人脸裁图做量化校准，并逐点比较 ONNX 与 RKNN 输出误差。

WHENet 头姿模型：输入固定 224×224 RGB，混合量化（`quantized_hybrid_level=1`、`auto_hybrid_cos_thresh=0.98`）
生成 `models/whenet_int8_hybrid.rknn`；普通 INT8 量化误差偏大未采用。验证结果：整体 MAE 0.868°，最大
yaw/roll/pitch 误差 2.928°/3.952°/3.713°。模型说明与许可见 `models/README.md`。

分类模型转换（旧 `dms_demo` 对照链路）：`python tools/convert_rknn.py`。

## 已知限制

- 眼遮挡检测已暂时移除：当前不识别手、眼镜、纸条等遮挡；2d106det 在遮挡时仍强制输出点位，遮挡帧的 EAR/角度可能不可信，后续计划用轻量眼部三分类模型补齐
- WHENet 仍在 2d106det 关键点成功后运行；关键点彻底失败时本帧显示 `CANNOT MEASURE`、角度 `--`
- 半睁状态无法稳定判定：640×480 下眼睛约 40×15 像素，开度 50% 与完全闭合仅差 2–3 像素
- 单目相机无法判断是否正对镜头，校准姿势偏斜会使角度零点整体偏移
- 戴墨镜时 EAR 失效、戴口罩时 MAR 失效；遮挡检测暂未启用
- 光照突变不自适应，基线仅在校准时更新
- 本机 USB 2.0 UVC 摄像头 1080p 无真实细节，实际可用上限为 720p，因此推流不提供 1080p 模式
- FL3D / UTA-RLDD 为外部数据，与可见光自拍场景存在域差异

## 文档

- [`geometric_rules.md`](geometric_rules.md) — 判据公式、阈值来源、文献出处
- [`architecture.md`](architecture.md) — 模块分层、线程与输出
- [`PROGRESS.md`](PROGRESS.md) — 阶段性进度与决策记录
- [`board.md`](board.md) — 板端环境、编译、推流与故障排查