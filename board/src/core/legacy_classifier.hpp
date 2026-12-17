// 旧 MobileNetV3 三分类推理（对照链路，legacy）
//
// 对应 PC 侧 research/03_pipeline.py 的 classify_face()。主链路已改用几何判据，
// 本模块只服务 dms_demo / dms_compare / dms_debug 旧对照流程。
//
// 预处理须与训练一致，否则精度由 98% 降至 96%（PC 实测）：
//   训练：BGR → RGB → /255 → (x-mean)/std
//   此处：BGR → RGB → 送入 RKNN
//   mean/std 已写入 .rknn config（且已乘 255），外部不得再减均值。

#pragma once

#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

namespace dms {

// 三个类别，顺序必须和训练时 dataset.py 的 CLASSES 一致
static const char* CLASS_NAMES[3] = {"alert", "microsleep", "yawning"};
static const char* CLASS_NAMES_CN[3] = {"清醒", "微睡", "打哈欠"};

// 画框用的颜色（BGR）：绿=清醒，橙=微睡，红=打哈欠
static const cv::Scalar CLASS_COLORS[3] = {
    cv::Scalar(80, 200, 80), cv::Scalar(0, 165, 255), cv::Scalar(60, 60, 230)};

enum class State { ALERT = 0, MICROSLEEP = 1, YAWNING = 2 };

struct ClassResult {
  int cls = 0;      // 0/1/2
  float prob[3] = {0.f, 0.f, 0.f};  // softmax 后的概率（在 CPU 上算的）
  float ms = 0.f;   // 这一帧推理耗时
};

// 把任意尺寸的人脸图变成正方形输入的方式
enum class ResizeMode {
  Stretch,  // 直接拉伸到输入尺寸。训练脚本用的是 cv2.resize，与之一致（默认）
  Pad,      // 等比缩放后补黑边。训练时从未出现黑边，仅保留用于对照实验
};

class LegacyClassifier {
 public:
  explicit LegacyClassifier(const std::string& model_path);
  ~LegacyClassifier();

  LegacyClassifier(const LegacyClassifier&) = delete;
  LegacyClassifier& operator=(const LegacyClassifier&) = delete;

  // 输入人脸图（任意尺寸、BGR），内部顺序：变正方形（见 mode）→ 缩放 → BGR 转 RGB。
  // 归一化已内置在 .rknn 中，此处不做。
  //
  // mode：
  //   Stretch（默认）：直接拉伸，与训练时 cv2.resize 一致；裁剪框宽高比与训练集一致时不引入分布差异。
  //   Pad：等比缩放补黑边；训练时无黑边，仅用于对照实验。
  //
  // 返回 false 表示模型未加载或推理失败，此时 out 不可用。
  bool infer(const cv::Mat& face_bgr, ClassResult& out,
             ResizeMode mode = ResizeMode::Stretch);

  // 指定使用哪个 NPU 核心，返回 false 表示设置失败。
  // core_id: 0/1/2 对应 RK3588 的三个 NPU 核；其他值（如 -1）交由驱动自动调度。
  // 单路推理用不上；多路并发时每路分一个核可避免互相抢占（当前主链路未调用）。
  bool set_core(int core_id);

  // 模型要求的输入尺寸（一般就是 224×224）
  int input_w() const;
  int input_h() const;

 private:
  struct Impl;
  Impl* impl_;  // 隐藏 rknn_api.h，头文件不污染调用方
};

}  // namespace dms
