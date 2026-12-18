# 使用说明

本说明涵盖板端环境、编译运行、校准、画面状态、推流、输出和排障。项目概览见根目录 [`README.md`](../README.md)，判定公式与限制见 [`rules.md`](rules.md)，模型清单与转换见 [`models/README.md`](../models/README.md)。

主链路：视频帧 → YuNet 人脸检测（双 NPU 核）→ 2d106det 106 关键点 → WHENet 头姿（NPU 核 2，默认每 2 帧）→ EAR / MAR + `GeoJudge` → L0–L3 疲劳 + `DIST` 分心 + 状态栏/圆盘。

## 环境

板端（Orange Pi 5 Plus，RK3588，Ubuntu 22.04）：

| 组件 | 版本 | 说明 |
|---|---|---|
| 系统 / 内核 | Ubuntu 22.04.5 / 5.10.160-rockchip | aarch64，5.8 GB 内存 |
| gcc / g++ | 11.4 | `sudo apt install build-essential` |
| CMake | ≥ 3.16 | `sudo apt install cmake` |
| OpenCV | 4.5.4 | `sudo apt install libopencv-dev` |
| librknnrt | 2.5.0 | Rockchip `rknpu2` 运行库，拷到 `/usr/lib/`；NPU 驱动 0.9.6 |
| ffmpeg | 4.4.2 | 推流与离线转码，需含 libx264 |

Python 原型在 PC 上使用 Miniconda 环境 `yolo`（Python 3.11、opencv-python、onnxruntime、numpy、matplotlib）。模型转换需在 Linux 环境安装 rknn-toolkit2 2.5.0。

## 编译与运行

以下命令均假设仓库位于 `~/dms`：

```bash
cd ~/dms
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
```

默认用 Release；Debug 不做优化，推理耗时会增加数倍。构建只产出一个 `dms`，并在 `build/` 下生成 `dms_geo`（主程序）、`dms_demo`（旧对照）、`dms_probe`、`dms_debug`、`dms_compare` 软链。

```bash
# 离线处理：输出整帧 W×H，顶部叠加状态栏
./build/dms_geo path/to/video.mp4 outputs/video_geo.mp4

# 离线 ROI 输出（含状态栏，默认 480×592）
DMS_PIPE=1 DMS_ROI=480 DMS_AUTO_CALIB=1 ./build/dms_geo data/videos/test3.mp4 /tmp/test3.mp4 0 > /dev/null

# 实时摄像头：先按 C 校准
./build/dms_geo 0

# 模型体检
./build/dms_probe models/face_detection_yunet_2023mar.rknn path/to/photos
```

`dms_geo` 参数：`<视频路径|设备号|-> [输出 mp4] [fps]`；输出填 `-` 表示不写视频。不设 `DMS_PIPE` 时输出整帧 `W×H`，状态栏直接贴顶；设置 `DMS_PIPE=1` 且 `DMS_ROI>=128` 时输出 `side × (side+112)`（默认 480×592，720p 为 720×832）。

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
| `DMS_CTRL_BIND` | `127.0.0.1` | 控制口绑定地址；仅本机访问，设 `0.0.0.0` 才允许局域网连接 |

阈值配置文件固定放在运行目录下的 `configs/dms.conf`，不能通过环境变量覆盖。配置写错（非数字、参数互相矛盾等）会在启动时打印具体项并退出；未知配置项会打印警告后忽略。

## 校准

实时模式启动会先套用 `configs/dms.conf` 里的默认睁眼基线 `default_ear_base`，不用校准就能直接进入判定；效果不满意再手动校准覆盖：

- 按 `C` 或向本机 TCP `127.0.0.1:5001` 发送 `calib`：取最近约 2 秒的有效帧做质检，通过后写入睁眼基线（`p90(EAR)`）和头姿零点
- 按 `R` 或发送 `reset`：清空累计状态；实时模式回到默认基线，文件模式回到未校准

校准要求正对镜头、睁眼、头部稳定约 2 秒，且有效帧 ≥15。失败返回 `NO_FACE` / `EYES_NOT_OPEN` / `UNSTABLE` / `NOT_FORWARD`，不覆盖既有基线；完整质检阈值见 [`rules.md`](rules.md#校准质检)。

离线批量测试可加 `DMS_AUTO_CALIB=1` 自动校准一次；文件模式不套用默认基线，避免把闭眼或歪头取样成基线。

## 画面与状态

顶部状态栏显示当前状态（`ALERT` / `CLOSED` / `YAWN` / `INVALID` / `CALIB`）、疲劳等级（`L0 OK` / `L1 TIRED` / `L2 REST` / `L3 STOP`）、PERCLOS、分心方向与计时以及实时 `yaw` / `pitch`；右侧圆盘显示头部偏离方向与分心计时进度。结论显示为 `NORMAL DRIVING` / `TAKE A REST` / `REST SOON` / `STOP NOW` / `DISTRACTED` / `CANNOT MEASURE`。

状态文字有 0.25 秒防抖；闭眼或打哈欠时，只要 WHENet 给出头姿，角度和圆盘继续显示。`TIMER PAUSED` 仅在有累计分心进度且当前暂停时出现；关键点彻底失败时显示 `CANNOT MEASURE`、角度为 `--`。

## 输出、统计与控制口

| 输出 | 路径 | 说明 |
|---|---|---|
| 离线视频 | 参数指定 mp4 | 整帧 `W×H` 或 ROI `side × (side+112)` |
| 离线 CSV | `outputs/<视频名>_geo.csv` | 逐帧判定结果 |
| 实时 CSV | `outputs/live_frames.csv` | 实时逐帧结果 |
| 事件图 | `outputs/events/L{级别}_{帧号}_{时间}s.jpg`、`DIST_{方向}_{帧号}_{时间}s.jpg` | 等级上升 / 分心告警时保存 |
| 实时快照 | `outputs/live/last.jpg` | 摄像头非管道模式每 3 帧写入原始帧（不含状态栏） |

CSV 表头：

```
frame,time_sec,state,ear,mar,pitch,yaw,closed_sec,perclos,yawns,blink_per_min,level,conclusion,dist_ratio,dist_sec,dist_dir,dist_alert,invalid_reason
```

`invalid_reason`：0=有效，1=几何/关键点缺失或姿态解算失败，2=置信度不足，3=保留（现在没用），4=眼部几何异常（含 EAR 超限），5=姿态不可信。退出时终端会汇总有效/无效/待校准占比、无效原因、EAR 分位（p10/p50/p90）、实际处理帧率等运行统计。

摄像头模式画面做水平镜像，`dist_dir` 的左右标签也跟着交换，和镜像画面保持一致；文件模式保持原画面口径（`yaw>0` 标为 `LEFT`）。`dist_dir`：0=前方，1=左，2=右，3=下（低头），4=上（抬头）。

控制口为 TCP 5001 单行文本协议，一次连接一条命令；默认只监听 `127.0.0.1`：

```bash
echo calib  | nc 127.0.0.1 5001   # 质检并校准，返回 OK base=... thr=... 或错误码
echo reset  | nc 127.0.0.1 5001   # 清空校准与累计状态
echo status | nc 127.0.0.1 5001   # 返回校准/基线/角度/分心状态
```

局域网设备需要访问控制口时，启动时显式放开：`DMS_CTRL_BIND=0.0.0.0 ./build/dms_geo 0`。浏览器页面上的 `C` / `R` 按钮经 `tools/ctrl_page.py` 转发同一协议。

## 离线评测

先用主程序生成逐帧 CSV，再用评测脚本汇总；没有标注时输出运行统计，提供 `--labels` 时额外算闭眼/哈欠/分心事件的精确率、召回率与 F1：

```bash
DMS_AUTO_CALIB=1 ./build/dms_geo data/videos/test3.mp4 - > /dev/null
python3 tools/eval_geo.py outputs/test3_geo.csv
python3 tools/eval_geo.py outputs/test1_geo.csv outputs/test2_geo.csv --out outputs/eval_report.md
```

`labels.csv` 每行一个真值区间：`csv,event,start_sec,end_sec`，`event` 为 `closed` / `yawn` / `distracted`；完整格式和匹配口径见 `tools/eval_geo.py` 开头。

## 推流

编码为 libx264 zerolatency，单进程完成编码与封装；`DMS_ENC=mpp` 可切回 MPP 硬编链路。

### 浏览器观看前置条件

用 `sh tools/vpu_browser.sh` 在电脑浏览器看实时画面，板端除编译依赖外还要：

- 有摄像头 `/dev/video0`
- 装了 ffmpeg（含 libx264）和 python3
- 装了 MediaMTX，二进制放在 `~/mtx/mediamtx`；脚本检测到 MediaMTX 未运行时，会从该路径自动拉起，没有它浏览器就连不上画面

MediaMTX 从官方 release 下载 `linux_arm64v8` 版本（例如 `mediamtx_v1.x.x_linux_arm64v8.tar.gz`），解压得到 `mediamtx`，放到 `~/mtx/` 下即可。


| 方式 | 板端命令 | 观看端 |
|---|---|---|
| 局域网窗口 | `sh tools/vpu_udp.sh [default\|720p]` | PC 上 `python tools/udp_view.py` |
| 浏览器 | `sh tools/vpu_browser.sh [default\|720p]` | `http://<板端IP>:8081`（MediaMTX WebRTC） |

| 命令 | 采集 | 输出（含状态栏） | 码率 | 时间戳帧率 |
|---|---|---|---|---|
| `sh tools/vpu_udp.sh` | 640×480 YUYV | 480×592 | 3 Mbps | 30 |
| `sh tools/vpu_udp.sh 720p` | 1280×720 MJPG | 720×832 | 6 Mbps | 25 |

ROI 边长跟随采集短边，两种模式取景一致，仅分辨率不同；`DMS_ROI=0` 输出整幅画面（判定始终用整幅画面，ROI 只影响传输内容）。推流参数可用 `DMS_ROI` / `DMS_BPS` / `DMS_GOP` / `DMS_FPS` / `DMS_PRESET` / `DMS_ENC` / `DMS_DEST` / `DMS_W` / `DMS_H` / `DMS_FMT` 覆盖，`sh tools/vpu_udp.sh help` 查看用法。

默认目标为 `127.0.0.1:5000`，跨机推流须显式指定：

```bash
DMS_DEST=<pc-ip>:5000 DMS_CTRL_BIND=0.0.0.0 sh tools/vpu_udp.sh 720p
python tools/udp_view.py --ctrl-host <board-ip>
```

关键帧间隔 15 帧（25 fps 下约 0.6 秒）；间隔过大会导致丢包后等待 I 帧、画面冻结。

## 性能实测

含 WHENet（`DMS_POSE_EVERY=2`）的板端实测：

| 项 | 数值 | 口径 |
|---|---|---|
| 实时采集帧率 | 28.4–28.5 fps | 640×480 YUYV，live 日志（2026-12-17） |
| 检测（双核分摊） | 11.6 ms/帧 | 同上 |
| 关键点 + WHENet（每 2 帧） | 16.4 ms/帧 | 同上，共用 NPU 核 2 |
| 绘制 | 0.9–1.1 ms/帧 | 同上 |
| 离线 test3 | 30.0 ms/帧（检测 18.5 + 关键点/WHENet 11.5） | 720×1280，1400 帧，ROI 管道 |

检测与后处理分线程并行，各段耗时不能直接相加；实际输出帧率受视频源/相机限制，数值随 CPU 调频策略浮动。

摄像头单独裸采的上限（和判定程序无关）：

| 格式 | 分辨率 | 实测 |
|---|---|---|
| YUYV | 640×480 | 30.0 fps |
| MJPG | 1280×720 | 27.6 fps |
| MJPG | 1920×1080 | 24.0 fps |
| YUYV | 960×544 | 20.8 fps |
| YUYV | 800×480 | 23.4 fps |

## 常见问题

- **启动即退出、日志停在 `[ctrl] listen 127.0.0.1:5001`**：上一个 `dms_geo` 仍占用 `/dev/video0`。先 `pkill -f build/dms_geo`。
- **画面花屏**：多为接收侧缓冲不足或网络丢包。窗口模式已设 `fifo_size=2048`；仍出现时改用 `python tools/udp_view.py --rtsp`（TCP）。
- **延迟数秒**：检查是否残留多个推流实例（`ps -eo pid,args | grep -E 'dms_geo|ffmpeg'`）。
- **校准失败**：`NO_FACE` 有效帧不足；`EYES_NOT_OPEN` 取样期闭眼/过暗；`UNSTABLE` 眼睛或头部关键点抖动过大；`NOT_FORWARD` 基准姿势偏航/俯仰超限。均需重新校准。
- **状态栏显示 `INVALID`**：`invalid_reason=4` 表示眼部关键点几何异常（眼宽过小/左右失衡/EAR 超上限）；眼遮挡先不处理，界面也不再显示 `NO EYES`。
- **角度显示 `--`**：头姿无效，或 2d106det 关键点彻底失败（此时显示 `CANNOT MEASURE`）；WHENet 依赖关键点成功后运行。
- **闭眼时仍显示 `yaw/pitch`**：正常行为；WHENet 头姿与眼睛有效性解耦，分心计时仍按规则冻结。

## 文档

- [`architecture.md`](architecture.md) — 模块分层、数据流与线程模型
- [`rules.md`](rules.md) — 判定公式、阈值、校准质检、限制与文献
- [`dev_notes.md`](dev_notes.md) — 开发过程与实验记录
- [`models/README.md`](../models/README.md) — 模型清单与转换
- [`CONTRIBUTING.md`](../CONTRIBUTING.md) — 目录职责、命名与提交约定