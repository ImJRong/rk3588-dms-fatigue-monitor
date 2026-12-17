// WHENet 224x224 头部姿态回归（RKNN RK3588）
//
// 输入：YuNet 人脸框裁出的正方形 RGB 224x224（模型图内已包含 0~255 归一化）
// 输出：pitch/yaw/roll（度），已转换成与 DMS 项目一致的符号约定：
//       正 pitch = 低头，正 yaw = 脸朝画面右转，正 roll = 画面右侧脸下沉。
// WHENet 原始输出为 [yaw, roll, pitch]，其中 yaw/pitch 符号与本项目相反，内部已取反。

#ifndef DMS_HEAD_POSE_WHENET_HPP
#define DMS_HEAD_POSE_WHENET_HPP

#include <string>
#include <opencv2/core.hpp>
#include "face_detector.hpp"

namespace dms {

class HeadPoseWhenet {
 public:
  explicit HeadPoseWhenet(const std::string& model_path);
  ~HeadPoseWhenet();

  HeadPoseWhenet(const HeadPoseWhenet&) = delete;
  HeadPoseWhenet& operator=(const HeadPoseWhenet&) = delete;

  void set_core(int core_id);
  bool infer(const cv::Mat& frame, const Face& face,
             float& pitch, float& yaw, float& roll);
  float last_ms() const;

 private:
  struct Impl;
  Impl* impl_;
};

}  // namespace dms

#endif  // DMS_HEAD_POSE_WHENET_HPP