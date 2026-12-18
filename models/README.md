# 模型文件

仓库包含程序实际加载的权重，克隆后可直接运行，无需自行转换。变体权重（普通 INT8 / FP16 实验版）与训练
产物（`*.pt`、`result.json`）不入库。

## 文件

| 文件 | 大小 | 用途 |
|---|---|---|
| `face_detection_yunet_2023mar.onnx` | 0.2 MB | YuNet 原始模型（转换与诊断脚本输入） |
| `face_detection_yunet_2023mar.rknn` | 0.8 MB | 人脸检测，NPU 运行（INT8） |
| `2d106det.onnx` | 4.8 MB | 106 关键点原始模型，动态输入 |
| `2d106det_fixed.onnx` | 4.8 MB | 输入固定为 `[1,3,192,192]`，转换与逐点比对脚本使用 |
| `2d106det.rknn` | 2.7 MB | 106 关键点，NPU 运行（FP16） |
| `whenet_int8_hybrid.rknn` | 7.1 MB | WHENet 头姿回归，NPU 运行（混合量化：W8A8 + 敏感层 FP16；输入 224×224 RGB） |
| `mobilenet_v3_small_224.onnx` | 5.8 MB | 三分类模型原始模型，`dms_demo` / `dms_compare` 旧对照链路使用 |
| `mobilenet_v3_small_224.rknn` | 2.3 MB | 三分类模型，`dms_demo` / `dms_compare` 对照链路使用 |

主程序 `dms_geo` 加载 YuNet、2d106det、WHENet 三个 RKNN；MobilenetV3 分类模型只保留给旧对照链路。

## 重新生成

YuNet：从 [opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) 取得
`face_detection_yunet_2023mar.onnx`，用 rknn-toolkit2 2.5.0 转 RKNN（int8，量化校准图清单
可用 `tools/convert_rknn.py` 生成到 `outputs/calib_list.txt`，或用 `DMS_CALIB_LIST` 指定）。转换后需自行实现后处理，原因见 `board/src/core/face_detector.hpp` 文件头。

关键点模型：在装有 rknn-toolkit2 2.5.0 的 Linux 环境中执行

```bash
python tools/convert_landmark.py
```

脚本默认读取 `outputs/calib_list.txt`（可由 `tools/convert_rknn.py` 生成，FL3D 数据目录默认
`data/fl3d`，也可用 `DMS_FL3D_ROOT` 指定），筛出人脸裁图做量化校准，并逐点比较 ONNX 与 RKNN
的输出误差；也可用 `--calib-list` 指定自己的清单。

WHENet 头姿模型：使用 WHENet 原权重导出输入固定为 224×224 RGB 的 ONNX，再在 rknn-toolkit2 2.5.0 中
做混合量化（`quantized_hybrid_level=1`、`auto_hybrid_cos_thresh=0.98`）生成
`whenet_int8_hybrid.rknn`。普通 INT8 量化在离线验证中误差偏大，未采用；仓库直接收录验证过的
混合量化权重。模型输出顺序为 `[yaw, roll, pitch]`，程序内转换为项目符号约定（见
`board/src/core/head_pose_whenet.cpp`）。

## 许可

`2d106det` 权重源自 [InsightFace](https://github.com/deepinsight/insightface)，其模型许可为
**仅限非商业研究用途**。本仓库收录该权重只为复现论文与实验，不构成对原始许可的扩展；
商业使用需自行向权利方取得授权。

YuNet 来自 OpenCV Zoo（Apache-2.0）；分类模型来自 PyTorch 预训练权重；WHENet 来自
Zhou & Gregson, *WHENet: Real-time Fine-Grained Estimation for Wide Range Head Pose* (BMVC 2020)
及其公开权重，商业使用前请确认上游项目许可。
