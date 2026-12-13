// 106 点人脸关键点（InsightFace 2d106det）
//
// 输入原图与 YuNet 的 bbox，输出 106 个关键点，作为 EAR / MAR 计算的输入。
// 本模块只负责关键点定位，不做任何状态判断。
//
// 网络输入约定（不可修改）：
//   · 192×192、RGB、NHWC、uint8
//   · 归一化 (x-127.5)/128 已内置在 .rknn 图中（前两个节点为 Sub / Mul），
//     外部重复归一化会使精度显著下降
//   · 输入内容为以 bbox 中心为中心、边长 max(w,h)×1.5 的正方形缩放而来，
//     取景方式取自 InsightFace 官方实现（loose crop），非 5 点对齐

#ifndef DMS_FACE_LANDMARK_HPP
#define DMS_FACE_LANDMARK_HPP

#include <string>

#include <opencv2/core.hpp>

#include "face_detector.hpp"

namespace dms {

// 106 点总数
constexpr int kLandmarkNum = 106;

class FaceLandmark {
 public:
  // model_path 指向 2d106det.rknn
  // 模型加载失败抛 std::runtime_error
  explicit FaceLandmark(const std::string& model_path);
  ~FaceLandmark();

  FaceLandmark(const FaceLandmark&) = delete;
  FaceLandmark& operator=(const FaceLandmark&) = delete;

  // 指定 NPU 核：0/1/2 绑单核，-1 回到默认。须在首次 infer 前调用。
  void set_core(int core_id);

  // 对一张脸推理关键点。
  //
  // frame : 原图（BGR，imread 读进来的那种）
  // face  : YuNet 的检测结果，只用其中的 box
  // pts   : 输出，[106][2]，坐标在 192×192 的裁剪图坐标系内
  //         （即 0~192，不是归一化值，也不是原图坐标）
  //
  // 返回 false 表示裁剪区域无效或 RKNN 推理失败，此时 pts 内容不可用。
  bool infer(const cv::Mat& frame, const Face& face, float pts[kLandmarkNum][2]);

  // 网络输入边长（当前固定 192），供调用方做坐标换算
  int input_size() const;

  // 最近一次推理耗时（毫秒），用于性能统计
  float last_ms() const;

 private:
  struct Impl;
  Impl* impl_;
};

}  // namespace dms

#endif  // DMS_FACE_LANDMARK_HPP

