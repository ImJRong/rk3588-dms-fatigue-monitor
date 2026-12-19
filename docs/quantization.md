# 量化与模型对照数据

## 1 目的与方法

目的：为 YuNet、2d106det、WHENet 三个模型选择量化方式。

方法：rknn-toolkit2 转换，板端 librknnrt 运行。对照指标包括：

- 关键点像素误差、EAR 偏差、眼宽误差
- 板端 `dms_geo` 逐帧判定的状态不一致、等级不一致、PERCLOS 偏差、闭眼段碎片化
- 离线判定模拟器回放的分段统计
- 单模型纯推理延迟
- 模拟器逐层输出余弦相似度

校准集：YuNet 用 FL3D 400 张；2d106det INT8 用 FL3D 300 张 192×192 脸裁图，hybrid 用本地视频抽的 300 张；WHENet 校准 400 张、验证 60 张 224×224 脸裁图。

## 2 选型结论

| 模型 | 交付权重 | 量化方式 | 大小 | 说明 |
|---|---|---|---|---|
| YuNet | `face_detection_yunet_2023mar.rknn` | INT8 w8a8 | 0.8 MB | 后处理自写，见 `face_detector.hpp` 文件头 |
| 2d106det | `2d106det.rknn` | FP16 | 2.7 MB | INT8 坐标落在 0.533 px 网格上，闭眼段被打碎；hybrid 未追平 FP16 |
| WHENet | `whenet_int8_hybrid.rknn` | W8A8 + 敏感层 FP16 | 7.1 MB | 纯 INT8 误差偏大；混合量化后整体 MAE 0.868° |
| MobileNetV3（旧对照） | `mobilenet_v3_small_224.rknn` | 混合量化 | 2.3 MB | 纯 INT8 下 SE 模块失效，见第 6 节 |

## 3 2d106det

### 3.1 INT8 坐标量化步长

192×192 输入、输出坐标范围 [-1, 1]，换算回像素后 INT8 坐标步长为 0.533 px。眼宽 19–20 px 时该步长约合眼宽的 2.7%，EAR 呈阶梯跳变；闭眼时 EAR 贴近阈值，台阶会把连续闭眼切成碎片。眼宽最大偏差 0.535 px，与步长一致。

同帧对比（rec 视频 1812 帧，比较 106 点派生的 EAR 与眼宽，FP16 为参考）：

| 变体 | 有效帧 | \|ΔEAR\| 均值 | p95 | 最大 | 眼宽误差 均值 | p95 | 最大 |
|---|---|---|---|---|---|---|---|
| INT8 | 1574 | 0.0051 | 0.0125 | 0.0238 | 0.14 px | 0.34 px | 0.535 px |
| hybrid，conv_14/15 + fc1 留 FP16 | 1737 | 0.0030 | 0.0067 | 0.0107 | 0.04 px | 0.10 px | 0.17 px |
| hybrid v2，再加 conv_13 | 1738 | 0.0030 | 0.0065 | 0.0100 | 0.05 px | 0.11 px | 0.18 px |

hybrid 结构：conv_14、conv_15 和 fc1 一组层保留 FP16，其余 INT8；v2 在此基础上加 conv_13。权重体积分别为 hybrid 2.0 MB、v2 2.4 MB、FP16 2.7 MB。

### 3.2 板端端到端：FP16 vs INT8

`DMS_AUTO_CALIB=1`，`dms_geo` 依次跑 rec、test4，逐帧按帧号对齐：

| 视频 | 帧数 | 状态不一致 | 等级不一致 | \|ΔEAR\| 均值 / 最大 | \|ΔPERCLOS\| 最大 | 闭眼帧 / 段数 / 最长段，FP16 → INT8 | 碎片段（<5 帧） |
|---|---|---|---|---|---|---|---|
| rec | 1812 | 218（12.0%） | 1144 | 0.0046 / 0.048 | 13.6 pp | 850/61/82 → 701/138/34 | 22 → 90 |
| test4 | 1486 | 195（13.1%） | 198 | 0.0053 / 0.212 | 13.3 pp | 569/50/125 → 416/81/75 | 24 → 63 |

rec 上 FP16 有 847 帧落在 L3，INT8 只有 55 帧；闭眼段被切碎后连续闭眼时长达不到 2 s、3 s、5 s 的门槛。

### 3.3 模拟器对照

离线判定模拟器 `judge_sim` 回放关键点，结果与板端 3.2 独立：

| 视频 | 变体 | CLOSED 帧 | 段数 | 最长段 | 碎片段（<5 帧） | 无效帧 | 末帧 PERCLOS |
|---|---|---|---|---|---|---|---|
| rec | FP16 | 850 | 61 | 82 | 22 | 156 | 0.470 |
| rec | INT8 | 701 | 138 | 34 | 90 | 311 | 0.343 |
| rec | hybrid | 801 | 80 | 65 | 38 | 219 | 0.421 |
| rec | v2 | 807 | 73 | 65 | 31 | 208 | 0.443 |
| test4 | FP16 | 569 | 50 | 125 | 24 | 134 | 0.299 |
| test4 | INT8 | 416 | 81 | 75 | 63 | 291 | 0.166 |
| test4 | hybrid | 552 | 53 | 99 | 25 | 157 | 0.255 |
| test4 | v2 | 555 | 53 | 99 | 25 | 154 | 0.257 |

hybrid 把 rec 的碎片段从 90 压到 38、最长闭眼段从 34 拉到 65，仍不及 FP16 的 22 和 82；v2 只把段数从 80 改到 73。结论是交付 FP16。

## 4 WHENet

输入 224×224 RGB，输出 `[yaw, roll, pitch]`，单位为度。

| 方案 | 配置 | 体积 | 结果 |
|---|---|---|---|
| 纯 INT8 | w8a8，`quantized_algorithm="normal"`，`quantized_method="channel"` | 6.2 MB | 误差偏大，未采用 |
| 混合 | w8a8，`quantized_hybrid_level=1`，`auto_hybrid_cos_thresh=0.98` | 7.1 MB | 采用 |

离线验证（RKNN 模拟器对比 ONNX，60 张）：整体 MAE 0.868°；yaw、roll、pitch 最大误差分别为 2.928°、3.952°、3.713°。头姿用于 45°、30° 分心阈值，1° 级误差可接受。

## 5 YuNet

输入 640×640 letterbox，BGR 原值不归一化，INT8 w8a8，0.8 MB。3.2 的 FP16 列使用的就是 INT8 YuNet。转换与后处理要点见 `board/src/core/face_detector.hpp` 文件头。

## 6 MobileNetV3 旧对照链路

- 校准集 FL3D 400 张，按 alert、microsleep、yawning 三类均衡抽取。
- 纯 w8a8 量化后 SE 模块内两层 ReLU 被压成 `f_zero`，逐层余弦相似度降到 0，准确率从 98.3% 降到 69%。
- 加 `quantized_hybrid_level=1`、`auto_hybrid_cos_thresh=0.98` 后准确率 99.5%。
- 该模型只用于 `dms_demo`、`dms_compare` 旧链路。

## 7 单模型推理延迟

librknnrt 直接推理，输入为合成常量，绑 cpu4–7，n = 400，热身 30，不含预处理和后处理：

| 模型变体 | 大小 | 延迟 mean / p50 / p99 (ms) | 精度 | 采用 |
|---|---|---|---|---|
| `2d106det.rknn`，FP16 | 2.7 MB | 3.18 / 3.11 / 4.91 | 基准 | 是 |
| `2d106det_int8.rknn` | 1.5 MB | 1.31 / 1.31 / 1.92 | 0.533 px 网格，闭眼段碎片化 | 否 |
| `2d106det_hybrid.rknn` | 2.0 MB | 1.36 / 1.29 / 3.19 | \|ΔEAR\| 0.0030 | 否 |
| `2d106det_hybrid_v2.rknn` | 2.4 MB | 1.41 / 1.41 / 1.87 | \|ΔEAR\| 0.0030，眼宽 max 0.18 px | 否 |
| `whenet_int8_hybrid.rknn` | 7.1 MB | 10.61 / 10.45 / 11.99 | MAE 0.868°，max 3.95° | 是 |
| `whenet_int8.rknn` | 6.2 MB | 6.70 / 6.59 / 9.56 | 误差偏大 | 否 |

关键点 INT8 或 hybrid 比 FP16 快约 2.3 倍，每帧省 1.8–1.9 ms；WHENet 混合量化比纯 INT8 多 3.9 ms，抽帧后摊薄约 2 ms。两条链路都选择了精度优先。

## 8 逐层量化敏感度

rknn-toolkit2 的 `accuracy_analysis(target=None)` 在 x86 模拟器上逐层对比 FP32 基准与纯 INT8 输出。`single` 为单层孤立误差，`entire` 为从输入累积到该层的误差。两个模型各用一张脸裁图输入。

### 8.1 2d106det，INT8，66 层

| 层，按 single cos 升序取前 6 | single cos | single euc | entire cos |
|---|---|---|---|
| PRelu `conv_2_relu` | 0.99955 | 2.97 | 0.99758 |
| Conv `conv_3_dw_batchnorm` | 0.99960 | 1.25 | 0.99747 |
| Conv `conv_2_dw_batchnorm` | 0.99964 | 4.26 | 0.99949 |
| PRelu `conv_2_dw_relu` | 0.99969 | 2.98 | 0.99911 |
| PRelu `conv_15_relu` | 0.99969 | 0.20 | 0.99934 |
| Conv `conv_2_batchnorm` | 0.99973 | 4.74 | 0.99920 |

66 层 single cos 均不低于 0.9995，累积 cos 最低 0.9957（`conv_3_batchnorm`），输出层 `fc1` entire cos 0.99998。最敏感的是前段 conv_2、conv_3 一组；hybrid 保留 FP16 的 conv_13/14/15 与 fc1 在单层 cos 上不突出（0.99969–0.99999）。INT8 关键点的误差来源是输出量化步长，不是中间层特征；层选择以 3.1 的 |ΔEAR| 与眼宽误差为准。单层 euc 中 `_minusscalar0` 为 166，是输入减均值后的量纲变化，不参与比较。

### 8.2 WHENet，纯 INT8，204 层

| 层，按 single cos 升序取前 8 | single cos | single euc | entire cos |
|---|---|---|---|
| Conv `Conv__282:0` | 0.93582 | 939.4 | 0.93569 |
| exSwish `…/tf.nn.silu_7/mul:0` | 0.97922 | 188.7 | 0.61875 |
| Conv `Conv__330:0` | 0.98051 | 210.8 | 0.69434 |
| Mul `…/tf.math.multiply_2/Mul:0` | 0.98556 | 108.0 | 0.64909 |
| Conv `Conv__317:0` | 0.98573 | 190.2 | 0.84111 |
| Conv `Conv__354:0` | 0.98647 | 106.1 | 0.79751 |
| Conv `Conv__415:0` | 0.99141 | 39.1 | 0.90945 |
| Conv `…/tf.math.reduce_mean_2/Mean_2conv0` | 0.99189 | 36.9 | 0.79960 |

WHENet 纯 INT8 有多层 single cos 落在 0.93–0.98。混合量化的 `auto_hybrid_cos_thresh=0.98` 即按单层 cos 低于 0.98 的层保留 FP16，其余保持 INT8；对应 hybrid 权重离线 MAE 0.868°。

模拟器数值与板端 NPU 不保证逐位一致，该表用于判断各层对 INT8 的敏感程度，绝对误差以板端实测为准。

## 9 局限

- 关键点同帧探针对比只覆盖 rec 一条视频。
- 延迟只测单模型纯推理，合成输入、单核无并发；多模型并发的端到端数据见 `benchmark.md`。
- 逐层敏感度只取单张输入图，未做多图平均。
- 逐层敏感度与最终任务误差之间没有建立定量关系。