# 模型文件

仓库里放的是主程序实际加载的权重，克隆后可直接跑。变体权重（普通 INT8 / FP16 实验版）和训练产物未入库。`dms_geo` 加载 YuNet、2d106det、WHENet 三个 RKNN；MobileNetV3 只给旧对照链路（`dms_demo` / `dms_compare`）。

## 文件

| 文件 | 大小 | 用途 |
|---|---|---|
| `face_detection_yunet_2023mar.onnx` | 0.2 MB | YuNet 原始模型（转换脚本输入） |
| `face_detection_yunet_2023mar.rknn` | 0.8 MB | 人脸检测，NPU 运行（INT8） |
| `2d106det.onnx` | 4.8 MB | 106 关键点原始模型，动态 batch |
| `2d106det_fixed.onnx` | 4.8 MB | 输入固定 `[1,3,192,192]`，转换与逐点比对使用 |
| `2d106det.rknn` | 2.7 MB | 106 关键点，NPU 运行（FP16） |
| `whenet_int8_hybrid.rknn` | 7.1 MB | WHENet 头姿回归，NPU 运行（W8A8 + 敏感层 FP16；输入 224×224 RGB） |
| `mobilenet_v3_small_224.onnx` | 5.8 MB | 三分类原始模型，旧对照链路使用 |
| `mobilenet_v3_small_224.rknn` | 2.3 MB | 三分类模型，旧对照链路使用 |

## 转换、校验与许可

- 转换脚本和配方：[`docs/quantization.md`](../docs/quantization.md)
- 权重 sha256、算子落点与许可清单：[`docs/deployment.md`](../docs/deployment.md#2-权重清单sha256-与许可)
- `2d106det` 来自 InsightFace，仅限非商业研究用途；WHENet 商用前需确认上游许可。