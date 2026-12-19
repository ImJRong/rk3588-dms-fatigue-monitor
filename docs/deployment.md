# 部署参数

## 1 环境与版本

| 项 | 版本 |
|---|---|
| 板子 / 系统 | Orange Pi 5 Plus（RK3588），Orange Pi Jammy（Ubuntu 22.04，aarch64） |
| 内核 | `5.10.160-rockchip-rk3588` |
| g++ / CMake | 11.4.0 / 3.22.1 |
| OpenCV | 4.5.4 |
| librknnrt | 2.5.0 |
| NPU 驱动 | 0.9.6 |
| rknn-toolkit2 | 2.5.0，WSL，Python 3.8.20，仅转模型用 |
| ffmpeg | 4.4.2，需含 libx264 |
| librga | im2d 1.10.6，仅 `tools/rga_ab.cpp` 使用 |

## 2 权重清单与许可

| 文件 | 任务 / 量化 | 字节数 | sha256 | 许可 |
|---|---|---|---|---|
| `face_detection_yunet_2023mar.rknn` | 人脸检测 / INT8 w8a8 | 792,332 | `45eaaa474ae5b3c09dfd59ea60a847689afd8d93e05550c1b7bd11b4d0beef48` | Apache-2.0 |
| `2d106det.rknn` | 106 关键点 / FP16 | 2,811,500 | `c69e97b24649802976eb86d022307ef74133abfbd3aed1ae8173277961f22733` | InsightFace，仅限非商业研究 |
| `whenet_int8_hybrid.rknn` | 头姿 / W8A8 + 敏感层 FP16 | 7,466,499 | `49e6a1f569ea9678be4e8cb91e8da71825f8e34f135c1082fea5c241e0902695` | WHENet 公开权重，商用前确认上游 |
| `mobilenet_v3_small_224.rknn` | 旧三分类对照，不加载 | 2,460,859 | `f5b118c55840bb723d9558f8af4094834f7bfd98062f2f613dd639b7cb8af68e` | PyTorch 预训练权重 |

代码为 MIT。商业使用前需将 `2d106det` 换成可商用模型或取得授权。同配方重转产物字节数一致、sha256 不同，校验以 sha256 为准。

## 3 算子落点

| 模型 | 算子行数 | NPU | CPU 行 | CPU 行内容 |
|---|---|---|---|---|
| YuNet，INT8 | 92 | 78 | 14 | InputOperator、12 个 OutputOperator、1 个 Reshape |
| 2d106det，FP16 | 39 | 36 | 3 | InputOperator、Reshape、OutputOperator |
| WHENet，hybrid | 189 | 140 INT8 + 46 FLOAT16 | 3 | InputOperator、Reshape、OutputOperator |

三个模型没有计算算子回退到 CPU。

## 4 调度与状态码

- 检测：2 个线程各绑 NPU 核 0、1；关键点与 WHENet 绑核 2；WHENet 默认每 2 帧运行一次。
- 摄像头模式检测队列容量 1，满时丢最旧帧，结果只取最新；文件模式按帧号保序，不丢帧。
- WHENet 推理失败时退回 2D 关键点几何姿态。
- `invalid_reason`：0 有效，1 几何或关键点缺失，2 置信度不足，4 眼部几何异常，5 姿态不可信。
- `DMS_JSON` 逐帧 JSONL 字段见 `dms_geo.cpp` 中 `DMS_JSON` 处的注释。