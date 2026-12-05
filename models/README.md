# 模型文件

仓库包含程序实际加载的权重，克隆后可直接运行，无需自行转换。变体权重（INT8 / FP16 实验版）与训练
产物（`*.pt`、`result.json`）不入库。

## 文件

| 文件 | 大小 | 用途 |
|---|---|---|
| `face_detection_yunet_2023mar.onnx` | 0.2 MB | YuNet 原始模型（转换与诊断脚本输入） |
| `face_detection_yunet_2023mar.rknn` | 0.8 MB | 人脸检测，NPU 运行 |
| `2d106det.onnx` | 4.8 MB | 106 关键点原始模型，动态输入 |
| `2d106det_fixed.onnx` | 4.8 MB | 输入固定为 `[1,3,192,192]`，转换与逐点比对脚本使用 |
| `2d106det.rknn` | 2.7 MB | 106 关键点，NPU 运行（FP16） |
| `mobilenet_v3_small_224.onnx` | 5.8 MB | 分类模型原始模型，`dms_demo` / `dms_compare` 对照用 |
| `mobilenet_v3_small_224.rknn` | 2.3 MB | 分类模型，NPU 运行 |

主程序 `dms_geo` 只加载 YuNet 与 2d106det 两个 RKNN；分类模型的 ONNX 与 RKNN 仅供对照链路使用。

## 重新生成

YuNet：从 [opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) 取得
`face_detection_yunet_2023mar.onnx`，用 rknn-toolkit2 2.5.0 转 RKNN（int8，量化校准图用
`tools/calib_list.txt`）。转换后需自行实现后处理，原因见 `board/src/core/face_detector.hpp` 文件头。

关键点模型：在装有 rknn-toolkit2 2.5.0 的 Linux 环境中执行

```bash
python tools/convert_landmark.py
```

脚本从 `tools/calib_list.txt` 筛出人脸裁图做量化校准，并逐点比较 ONNX 与 RKNN 的输出误差。

## 许可

`2d106det` 权重源自 [InsightFace](https://github.com/deepinsight/insightface)，其模型许可为
**仅限非商业研究用途**。本仓库收录该权重只为复现论文与实验，不构成对原始许可的扩展；
商业使用需自行向权利方取得授权。YuNet 来自 OpenCV Zoo（Apache-2.0），分类模型来自 PyTorch 预训练权重。
