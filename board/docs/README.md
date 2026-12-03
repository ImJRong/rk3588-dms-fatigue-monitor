# 板端部署（RK3588）

Orange Pi 5 Plus / RK3588 / Ubuntu 22.04。工程目录 `~/dms`，与 PC 端 `D:\driver-dms\board` 同步。
判定规则与参数推导见项目根目录 `README.md`，本文只写板端部署。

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
| `models/face_detection_yunet_2023mar.rknn` | 人脸检测（int8，自写后处理） | 0.76 MB |
| `models/2d106det.rknn` | 106 关键点（FP16） | 2.7 MB |

主程序只加载这两个模型；`dms_demo` / `dms_compare` 另需 `mobilenet_v3_small_224.rknn`。

## 编译

```
cd ~/dms
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
```

默认 Release；Debug 不做优化，推理耗时增加数倍。

## 运行

```
./build/dms_probe models/face_detection_yunet_2023mar.rknn path/to/photos  # 模型体检
./build/dms_geo path/to/video.mp4 outputs/video_geo.mp4                    # 离线处理
./build/dms_geo 0                                                          # 实时（摄像头）
```

`dms_geo` 参数：`<视频路径|设备号|-> [输出 mp4] [fps]`。输出填 `-` 表示不写视频。
实时模式需人工校准：按 `C` 或在控制口发送 `calib`；`R` / `reset` 清除校准状态。

## 推流

| 方式 | 板端命令 | 观看端 |
|---|---|---|
| 局域网窗口 | `sh vpu_udp.sh [720p]` | PC 上 `python tools\udp_view.py` |
| 浏览器 | `sh vpu_browser.sh [720p]` | `http://<板端IP>:8081`（MediaMTX WebRTC） |

编码为 libx264 zerolatency，单进程内完成编码与封装；`DMS_ENC=mpp` 可切回 MPP 硬编链路。
板端默认发往 `127.0.0.1:5000`，跨机推流需指定上位机地址：

```bash
DMS_DEST=<pc-ip>:5000 sh vpu_udp.sh 720p
```
输出尺寸 = ROI 边长 ×（ROI 边长 + 96），96 px 为顶部状态栏。
详细参数见脚本头部注释或 `sh vpu_udp.sh help`。

## 控制口

TCP 5001，单行文本，一次连接一条命令：

```
echo calib  | nc <板端IP> 5001
echo reset  | nc <板端IP> 5001
echo status | nc <板端IP> 5001
```

## 性能（640×480 YUYV）

| 项 | 耗时 |
|---|---|
| 人脸检测 | 16.8–21.6 ms |
| 106 关键点 | 5.1–6.5 ms |
| 单帧合计 | 22–28 ms（约 35–45 fps） |

两级流水线（检测线程 + 主线程）下吞吐上限约 60 fps，实际受相机帧率限制。

## 常见问题

- **启动即退出、日志停在 `[ctrl] listen 5001`**：上一个 `dms_geo` 仍占用 `/dev/video0`。摄像头仅支持单进程打开，先 `pkill -f build/dms_geo`。
- **画面花屏**：多为接收侧环形缓冲不足或网络丢包。窗口模式已设 `fifo_size=2048`；仍出现时改用 `python tools\udp_view.py --rtsp`（TCP，零丢包）。
- **延迟数秒**：检查是否残留多个推流实例（`ps -eo pid,args | grep -E 'dms_geo|ffmpeg'`），多实例会争用摄像头与设备。
- **校准失败**：`NO_FACE` 表示画面中无有效人脸；`EYES_NOT_OPEN` 表示取样期闭眼帧超过 20%；`UNSTABLE` 表示关键点抖动过大。均需重新校准。
