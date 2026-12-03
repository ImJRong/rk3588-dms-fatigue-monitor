// 人脸检测与裁脸（YuNet，NPU 推理）
//
// 不使用 cv::FaceDetectorYN：板端 OpenCV 4.5.4 仅支持 2021 版 YuNet（3 输出），
// 2023mar 为 12 张量输出，调用 create() 会抛出
//   Layer with requested id=-1 not found
// 故将模型转为 .rknn（2.5.0，w8a8，0.76 MB）并自行实现后处理，逻辑对照
// OpenCV 4.10 face_detect.cpp。检测因此运行在 NPU 上，优于 CPU dnn。
//
// 模型输入固定 640×640，采用 letterbox：等比缩放至 640 以内，右下补黑边。
// 等比缩放避免人脸形变影响关键点精度。

#pragma once

#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

namespace dms {

// 检测出来的一张脸
struct Face {
  cv::Rect box;              // 在**原图**坐标系里的框
  float score = 0.f;         // 置信度
  cv::Point2f landmarks[5];  // 右眼、左眼、鼻尖、右嘴角、左嘴角（YuNet 原生顺序）
};

class FaceDetector {
 public:
  // model_path 指向 face_detection_yunet_2023mar.rknn
  // score_threshold: 0.5 —— 先调低看效果。特写画面（脸占满画面）分数天然低，
  //   实测自拍 0.638~0.655、FL3D 微睡帧中位 0.50，0.7 会漏检一大片。
  //   代价是可能有零星误检，实际跑下来再往上调。
  explicit FaceDetector(const std::string& model_path, float score_threshold = 0.5f,
                        float nms_threshold = 0.3f, int top_k = 5000);
  ~FaceDetector();

  FaceDetector(const FaceDetector&) = delete;
  FaceDetector& operator=(const FaceDetector&) = delete;

  // 指定 NPU 核：0/1/2 绑单核，-1 回到默认（三核自动）。
  // 检测与关键点分别绑不同核，可以并行执行而互不抢占，
  // 也是多线程流水线的前提。须在首次 infer 前调用。
  void set_core(int core_id);

  // 检测一张图上所有的脸，按面积从大到小排序。
  // 没检到任何脸时返回空 vector，不抛异常（模型加载失败才抛）。
  std::vector<Face> detect(const cv::Mat& frame);

  // 从原图裁出一张脸。
  //
  // pad 为外扩倍数（非像素）：每边外扩 框宽/高 × pad，pad=0.35 即宽高各放大 1.7 倍。
  //
  // 注意：固定倍数外扩在两种场景下均不可靠。实测 YuNet 的框已覆盖整张脸
  // （上边在眼睛上方 0.80~1.19 D，下边在嘴角下方 0.61~0.79 D，D 为眼中心到嘴中心
  // 的纵向距离），且框的松紧随图像尺度变化：
  //   · 小图上外扩部分被边界截断，pad≥0.2 后参数失效；
  //   · 大图/半身照上会把大量背景裁入。
  // 主链路请使用 crop_by_landmarks()。
  //
  // 返回空 Mat 表示裁剪区域完全落在画面之外。
  static cv::Mat crop(const cv::Mat& frame, const Face& face, float pad = 0.35f);

  // 按 5 个关键点裁出标准人脸区域（推荐方案，主链路使用）。
  //
  // 裁剪框尺寸以 D（眼中心到嘴中心的纵向距离）为尺度：
  //   宽 = 1.94 D，高 = 2.71 D，眼睛位于横向 0.531、纵向 0.382 处。
  // 这组比例来自 FL3D 训练集 600 张标注的统计（标准差 6%~10%），
  // 用它可以复现训练数据的裁剪规范，使送进分类器的图与训练时同分布。
  //
  // 相比 crop() 的固定倍数外扩，这里的好处是裁框随人脸大小自适应：
  // 脸大框大、脸小框小，不会因为图像分辨率变化而裁进过量背景。
  //
  // 出画部分补黑以保持 1.94:2.71 的比例；关键点纵向间距 < 4 px
  // （人脸过远或检测异常）时返回空 Mat，调用方需自行兜底。
  static cv::Mat crop_by_landmarks(const cv::Mat& frame, const Face& face);

  // 只取面积最大的那张脸（司机位）。没检到返回 false。
  static bool pick_main(const std::vector<Face>& faces, Face& out);

 private:
  struct Impl;
  Impl* impl_;
};

}  // namespace dms
