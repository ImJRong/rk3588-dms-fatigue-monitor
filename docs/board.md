# 板端部署（RK3588）

Orange Pi 5 Plus（RK3588），Ubuntu 22.04。以下命令假设仓库位于 `~/dms`。
本文只写板端部署与排障；判定规则与参数推导见 [`geometric_rules.md`](geometric_rules.md) 与 [`guide.md`](guide.md)。

## 环境

| 项 | 值 |
|---|---|
| 系统 | Ubuntu 22.04.5 LTS（Jammy） |
| 内核 | 5.10.160-rockchip-rk3588 / aarch64 |
| 内存 / 磁盘 | 5.8 GB / 56 GB |
| librknnrt.so | 2.5.0 |
| NPU 驱动 | 0.9.6 |
| OpenCV | 4.5.4 |
| 编译器 | gcc 11.4 |
| ffmpeg | 4.4.2（含 libx264） |

## 模型

| 文件 | 用途 | 大小 |
|---|---|---|
| `models/face_detection_yunet_2023mar.rknn` | 人脸检测（INT8，自写后处理） | 0.8 MB |
| `models/2d106det.rknn` | 106 关键点（FP16） | 2.7 MB |
| `models/whenet_int8_hybrid.rknn` | WHENet 头姿回归（混合量化，224×224 RGB） | 7.1 MB |

主程序 `dms_geo` 加载以上三个模型；`dms_demo` / `dms_compare` 旧对照链路另需 `mobilenet_v3_small_224.rknn`。

## 编译

```bash
cd ~/dms
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
```

默认 Release；Debug 不做优化，推理耗时增加数倍。
构建只产出一个 `dms`，并在 `build/` 下生成 `dms_geo`、`dms_demo`、`dms_probe`、`dms_debug`、`dms_compare` 软链。

## 运行

```bash
./build/dms_probe models/face_detection_yunet_2023mar.rknn path/to/photos  # 模型体检
./build/dms_geo path/to/video.mp4 outputs/video_geo.mp4                    # 离线，整帧叠加状态栏
./build/dms_geo 0                                                          # 实时（摄像头）
```

`dms_geo` 参数：`<视频路径|设备号|-> [输出 mp4] [fps]`。输出填 `-` 表示不写视频。

离线 ROI 输出（480×592，含 112px 状态栏）：

```bash
DMS_PIPE=1 DMS_ROI=480 DMS_AUTO_CALIB=1 ./build/dms_geo data/videos/test3.mp4 /tmp/test3.mp4 0 > /dev/null
```

环境变量（可选）：

- `DMS_POSE_EVERY`：WHENet 抽帧间隔，默认 2
- `DMS_CORE_DET` / `DMS_CORE_LM` / `DMS_CORE_POSE`：NPU 绑核，默认 0 / 2 / 2
- `DMS_DET_WORKERS`：检测线程数，默认 2
- `DMS_ROI`：ROI 边长（管道模式且 ≥128 生效）
- `DMS_AUTO_CALIB`：文件/测试用自动校准一次
- `DMS_W` / `DMS_H` / `DMS_FMT`：摄像头采集参数，默认 640×480 YUYV

实时模式需人工校准：按 `C` 或在控制口发送 `calib`；`R` / `reset` 清除校准状态。
离线批量测试可加 `DMS_AUTO_CALIB=1`，实时模式不要自动校准。

## 推流

| 方式 | 板端命令 | 观看端 |
|---|---|---|
| 局域网窗口 | `sh tools/vpu_udp.sh [default\|720p]` | PC 上 `python tools/udp_view.py` |
| 浏览器 | `sh tools/vpu_browser.sh [default\|720p]` | `http://<板端IP>:8081`（MediaMTX WebRTC） |

| 命令 | 采集 | 输出（含状态栏） | 码率 | 时间戳帧率 |
|---|---|---|---|---|
| `sh tools/vpu_udp.sh` | 640×480 YUYV | 480×592 | 3 Mbps | 30 |
| `sh tools/vpu_udp.sh 720p` | 1280×720 MJPG | 720×832 | 6 Mbps | 25 |

编码为 libx264 zerolatency，单进程内完成编码与封装；`DMS_ENC=mpp` 可切回 MPP 硬编链路。
板端默认发往 `127.0.0.1:5000`，跨机推流需指定上位机地址：

```bash
DMS_DEST=<pc-ip>:5000 sh tools/vpu_udp.sh 720p
```

详细参数见脚本头部注释或 `sh tools/vpu_udp.sh help`。

## 控制口

TCP 5001，单行文本，一次连接一条命令：

```bash
echo calib  | nc <板端IP> 5001
echo reset  | nc <板端IP> 5001
echo status | nc <板端IP> 5001
```

## 性能

当前版本（含 WHENet，`DMS_POSE_EVERY=2`）板端实测：

| 项 | 耗时 / 帧率 | 口径 |
|---|---|---|
| 实时采集帧率 | 28.4–28.5 fps | 640×480 YUYV，live 日志（2026-12-17） |
| 人脸检测（双核分摊） | 11.6 ms | 同上 |
| 关键点 + WHENet（每 2 帧） | 16.4 ms | 同上，共用 NPU 核 2 |
| 绘制 | 0.9–1.1 ms | 同上 |
| 离线 test3 | 30.0 ms/帧（检测 18.5 + 关键点/WHENet 11.5） | 720×1280，1400 帧，ROI 管道 |

两路检测分别绑 NPU 核 0、核 1；2d106det 与 WHENet 绑核 2 顺序执行。
实际输出受相机帧率限制：640×480 YUYV 约 30 fps、1280×720 MJPG 约 26–28 fps。
检测与关键点/WHENet 分线程并行，单帧耗时不能直接相加；数值随 CPU 调频策略浮动。

## 常见问题

- **启动即退出、日志停在 `[ctrl] listen 5001`**：上一个 `dms_geo` 仍占用 `/dev/video0`。摄像头仅支持单进程打开，先 `pkill -f build/dms_geo`。
- **画面花屏**：多为接收侧环形缓冲不足或网络丢包。窗口模式已设 `fifo_size=2048`；仍出现时改用 `python tools/udp_view.py --rtsp`（TCP，零丢包）。
- **延迟数秒**：检查是否残留多个推流实例（`ps -eo pid,args | grep -E 'dms_geo|ffmpeg'`），多实例会争用摄像头与设备。
- **校准失败**：`NO_FACE` 表示有效帧不足；`EYES_NOT_OPEN` 表示取样期闭眼/过暗；`UNSTABLE` 表示眼睛或头部关键点抖动过大；`NOT_FORWARD` 表示基准姿势偏航/俯仰超限。均需重新校准。
- **状态栏显示 `INVALID`**：`invalid_reason=4` 表示眼部关键点几何异常（眼宽过小/左右比例失衡/EAR 超上限）；眼遮挡检测已暂时移除，不再显示 `NO EYES`。
- **角度显示 `--`**：未校准、无有效头姿，或 2d106det 关键点彻底失败（此时显示 `CANNOT MEASURE`）。WHENet 依赖关键点成功后运行。
- **画面里眼睛闭着时仍能看到 `yaw/pitch`**：正常行为；WHENet 头姿与眼睛有效性解耦，闭眼不再暂停角度显示（分心计时仍按规则冻结）。