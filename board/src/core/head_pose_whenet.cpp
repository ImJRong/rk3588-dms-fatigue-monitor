// 实现 head_pose_whenet.hpp：WHENet RKNN 加载、裁脸与头姿角度换算。

#include "head_pose_whenet.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "rknn_api.h"
#include "stage_prof.hpp"

namespace dms {

namespace {
constexpr int kInputSize = 224;
// 与离线校准/验证脚本一致：正方形人脸框外再扩 10%（总边长 = max(w,h) * 1.2）
constexpr float kCropMargin = 0.10f;

void check_rknn(int ret, const char* what) {
  if (ret != 0) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "%s 失败，返回码 %d", what, ret);
    throw std::runtime_error(buf);
  }
}
}  // namespace

struct HeadPoseWhenet::Impl {
  rknn_context ctx = 0;
  std::vector<unsigned char> model;
  int n_output = 1;
  int in_w = kInputSize, in_h = kInputSize, in_c = 3;
  bool in_nchw = false;
  float ms = 0.f;
};

HeadPoseWhenet::HeadPoseWhenet(const std::string& model_path) : impl_(new Impl()) {
  std::ifstream ifs(model_path, std::ios::binary);
  if (!ifs) throw std::runtime_error("打不开模型: " + model_path);
  impl_->model.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
  if (impl_->model.empty()) throw std::runtime_error("模型文件是空的: " + model_path);

  check_rknn(rknn_init(&impl_->ctx, impl_->model.data(), impl_->model.size(), 0, nullptr),
             "rknn_init(WHENet)");
  rknn_input_output_num io_num;
  std::memset(&io_num, 0, sizeof(io_num));
  check_rknn(rknn_query(impl_->ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num)),
             "查询 WHENet 输入输出个数");
  impl_->n_output = io_num.n_output;

  rknn_tensor_attr in_attr;
  std::memset(&in_attr, 0, sizeof(in_attr));
  in_attr.index = 0;
  check_rknn(rknn_query(impl_->ctx, RKNN_QUERY_INPUT_ATTR, &in_attr, sizeof(in_attr)),
             "查询 WHENet 输入属性");
  int h = in_attr.dims[1], w = in_attr.dims[2], c = in_attr.dims[3];
  if (c > 4 || in_attr.fmt == RKNN_TENSOR_NCHW) {
    impl_->in_nchw = true;
    c = in_attr.dims[1];
    h = in_attr.dims[2];
    w = in_attr.dims[3];
  }
  impl_->in_w = w;
  impl_->in_h = h;
  impl_->in_c = c;
}

HeadPoseWhenet::~HeadPoseWhenet() {
  if (impl_) {
    if (impl_->ctx) rknn_destroy(impl_->ctx);
    delete impl_;
    impl_ = nullptr;
  }
}

float HeadPoseWhenet::last_ms() const { return impl_ ? impl_->ms : 0.f; }

void HeadPoseWhenet::set_core(int core_id) {
  if (core_id < 0) return;
  const rknn_core_mask mask = (core_id == 0)   ? RKNN_NPU_CORE_0
                              : (core_id == 1) ? RKNN_NPU_CORE_1
                                               : RKNN_NPU_CORE_2;
  check_rknn(rknn_set_core_mask(impl_->ctx, mask), "rknn_set_core_mask(WHENet)");
}

bool HeadPoseWhenet::infer(const cv::Mat& frame, const Face& face,
                           float& pitch, float& yaw, float& roll) {
  if (!impl_ || !impl_->ctx || frame.empty()) return false;
  if (face.box.width <= 0 || face.box.height <= 0) return false;
  const auto t0 = std::chrono::steady_clock::now();

  const float side = static_cast<float>(std::max(face.box.width, face.box.height)) *
                     (1.0f + 2.0f * kCropMargin);
  if (side < 8.f) return false;
  const float cx = face.box.x + face.box.width * 0.5f;
  const float cy = face.box.y + face.box.height * 0.5f;

  // 只裁脸周围的小方块再做缩放，避免每帧对整幅 720p/竖屏画面做重采样。
  const int x0 = static_cast<int>(std::floor(cx - side * 0.5f));
  const int y0 = static_cast<int>(std::floor(cy - side * 0.5f));
  const int x1 = static_cast<int>(std::ceil(cx + side * 0.5f));
  const int y1 = static_cast<int>(std::ceil(cy + side * 0.5f));
  const int rx0 = std::max(0, x0), ry0 = std::max(0, y0);
  const int rx1 = std::min(frame.cols, x1), ry1 = std::min(frame.rows, y1);
  if (rx1 <= rx0 || ry1 <= ry0) return false;
  cv::Mat src;
  if (rx0 == x0 && ry0 == y0 && rx1 == x1 && ry1 == y1) {
    src = frame(cv::Rect(rx0, ry0, rx1 - rx0, ry1 - ry0));
  } else {
    // 人脸贴边时用小黑底补齐，保持裁剪区域居中不越界。
    src.create(y1 - y0, x1 - x0, frame.type());
    src.setTo(cv::Scalar(0, 0, 0));
    frame(cv::Rect(rx0, ry0, rx1 - rx0, ry1 - ry0))
        .copyTo(src(cv::Rect(rx0 - x0, ry0 - y0, rx1 - rx0, ry1 - ry0)));
  }
  // 只有等比缩放，直接 resize 比通用 warpAffine 快（板端实测省约 1~4ms）。
  cv::Mat crop;
  cv::resize(src, crop, cv::Size(impl_->in_w, impl_->in_h), 0, 0, cv::INTER_LINEAR);
  if (crop.empty()) return false;

  cv::Mat rgb;
  cv::cvtColor(crop, rgb, cv::COLOR_BGR2RGB);
  if (!rgb.isContinuous()) rgb = rgb.clone();
  DMS_STAGE_MARK(POSE_PRE);   // 预处理结束（未启用计时时为空操作）

  rknn_input inputs[1];
  std::memset(inputs, 0, sizeof(inputs));
  inputs[0].index = 0;
  inputs[0].type = RKNN_TENSOR_UINT8;
  inputs[0].size = static_cast<uint32_t>(impl_->in_w * impl_->in_h * impl_->in_c);
  inputs[0].fmt = impl_->in_nchw ? RKNN_TENSOR_NCHW : RKNN_TENSOR_NHWC;
  inputs[0].buf = rgb.data;
  inputs[0].pass_through = 0;
  if (rknn_inputs_set(impl_->ctx, 1, inputs) != 0) return false;
  if (rknn_run(impl_->ctx, nullptr) != 0) return false;

  std::vector<rknn_output> outputs(impl_->n_output);
  std::memset(outputs.data(), 0, sizeof(rknn_output) * impl_->n_output);
  for (int i = 0; i < impl_->n_output; ++i) {
    outputs[i].index = i;
    outputs[i].want_float = 1;
  }
  if (rknn_outputs_get(impl_->ctx, impl_->n_output, outputs.data(), nullptr) != 0) return false;
  if (outputs[0].size < 3 * sizeof(float)) {
    rknn_outputs_release(impl_->ctx, impl_->n_output, outputs.data());
    return false;
  }
  DMS_STAGE_MARK(POSE_RUN);   // NPU 推理结束
  const float* raw = static_cast<const float*>(outputs[0].buf);
  // ONNX/RKNN 模型输出顺序固定为 [yaw, roll, pitch]
  const float wh_yaw = raw[0];
  const float wh_roll = raw[1];
  const float wh_pitch = raw[2];
  rknn_outputs_release(impl_->ctx, impl_->n_output, outputs.data());

  if (!std::isfinite(wh_yaw) || !std::isfinite(wh_pitch) || !std::isfinite(wh_roll)) return false;
  // 转成项目约定：WHENet 正 yaw = 脸朝画面左，正 pitch = 抬头
  yaw = -wh_yaw;
  pitch = -wh_pitch;
  roll = wh_roll;

  const auto t1 = std::chrono::steady_clock::now();
  impl_->ms = static_cast<float>(std::chrono::duration<double, std::milli>(t1 - t0).count());
  DMS_STAGE_MARK(POSE_POST);   // 后处理结束
  return true;
}

}  // namespace dms