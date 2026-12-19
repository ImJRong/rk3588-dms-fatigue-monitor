// 实现 face_landmark.hpp：2d106det RKNN 推理与 106 点坐标反变换。

#include "face_landmark.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "rknn_api.h"
#include "stage_prof.hpp"

namespace dms {

namespace {

// 输入边长固定 192（模型要求，写在 .rknn 里）
constexpr int kInputSize = 192;
// 取景系数：裁正方形边长 = max(bbox宽, bbox高) * kCropScale
// 1.5 来自 InsightFace 官方 Landmark.get()，不是随手定的
constexpr float kCropScale = 1.5f;

void check(int ret, const char* what) {
  if (ret != 0) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "%s 失败，返回码 %d", what, ret);
    throw std::runtime_error(buf);
  }
}

}  // namespace

struct FaceLandmark::Impl {
  rknn_context ctx = 0;
  std::vector<unsigned char> model;  // rknn_init 之后这块内存不能释放
  int n_output = 1;
  int in_w = kInputSize;
  int in_h = kInputSize;
  int in_c = 3;
  bool in_nchw = false;
  float ms = 0.f;
};

FaceLandmark::FaceLandmark(const std::string& model_path) : impl_(new Impl()) {
  std::ifstream ifs(model_path, std::ios::binary);
  if (!ifs) throw std::runtime_error("打不开模型: " + model_path);
  impl_->model.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
  if (impl_->model.empty()) throw std::runtime_error("模型文件是空的: " + model_path);

  check(rknn_init(&impl_->ctx, impl_->model.data(), impl_->model.size(), 0, nullptr),
        "rknn_init(2d106det)");

  rknn_input_output_num io_num;
  std::memset(&io_num, 0, sizeof(io_num));
  check(rknn_query(impl_->ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num)),
        "查询输入输出个数");
  impl_->n_output = io_num.n_output;

  rknn_tensor_attr in_attr;
  std::memset(&in_attr, 0, sizeof(in_attr));
  in_attr.index = 0;
  check(rknn_query(impl_->ctx, RKNN_QUERY_INPUT_ATTR, &in_attr, sizeof(in_attr)),
        "查询输入属性");

  // 正常报 [1,192,192,3]（NHWC）；若报 [1,3,192,192] 则按 NCHW 处理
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

FaceLandmark::~FaceLandmark() {
  if (impl_) {
    if (impl_->ctx) rknn_destroy(impl_->ctx);
    delete impl_;
    impl_ = nullptr;
  }
}

int FaceLandmark::input_size() const { return impl_ ? impl_->in_w : kInputSize; }

float FaceLandmark::last_ms() const { return impl_ ? impl_->ms : 0.f; }

bool FaceLandmark::infer(const cv::Mat& frame, const Face& face,
                         float pts[kLandmarkNum][2]) {
  if (!impl_ || !impl_->ctx || frame.empty()) return false;
  if (face.box.width <= 0 || face.box.height <= 0) return false;

  const auto t0 = std::chrono::steady_clock::now();

  // ---- 取景：以 bbox 中心为中心，边长 max(w,h)*1.5 的正方形 ----
  // 不做旋转对齐：官方 2d106det 的输入就是"摆正的宽松裁剪"，
  // 侧脸时靠这个框自然包含整张脸，加旋转反而与训练分布不符。
  const float side = static_cast<float>(std::max(face.box.width, face.box.height)) *
                     kCropScale;
  if (side < 8.f) return false;

  const float scale = static_cast<float>(impl_->in_w) / side;
  const float cx = face.box.x + face.box.width * 0.5f;
  const float cy = face.box.y + face.box.height * 0.5f;
  const float half = static_cast<float>(impl_->in_w) * 0.5f;

  const cv::Mat m = (cv::Mat_<float>(2, 3) << scale, 0.f, half - scale * cx,
                     0.f, scale, half - scale * cy);

  cv::Mat crop;
  cv::warpAffine(frame, crop, m, cv::Size(impl_->in_w, impl_->in_h), cv::INTER_LINEAR,
                 cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
  if (crop.empty()) return false;

  // 模型内部做 (x-127.5)/128，这里只转 RGB，不做任何数值归一化
  cv::Mat rgb;
  cv::cvtColor(crop, rgb, cv::COLOR_BGR2RGB);
  if (!rgb.isContinuous()) rgb = rgb.clone();
  DMS_STAGE_MARK(LM_PRE);   // 预处理结束（未启用计时时为空操作）

  // ---- 推理 ----
  rknn_input inputs[1];
  std::memset(inputs, 0, sizeof(inputs));
  inputs[0].index = 0;
  inputs[0].type = RKNN_TENSOR_UINT8;  // 0~255 原值
  inputs[0].size = static_cast<uint32_t>(impl_->in_w * impl_->in_h * impl_->in_c);
  inputs[0].fmt = impl_->in_nchw ? RKNN_TENSOR_NCHW : RKNN_TENSOR_NHWC;
  inputs[0].buf = rgb.data;
  inputs[0].pass_through = 0;  // 交给 RKNN 处理格式，模型自带归一化

  if (rknn_inputs_set(impl_->ctx, 1, inputs) != 0) return false;
  if (rknn_run(impl_->ctx, nullptr) != 0) return false;

  std::vector<rknn_output> outputs(impl_->n_output);
  std::memset(outputs.data(), 0, sizeof(rknn_output) * impl_->n_output);
  for (int i = 0; i < impl_->n_output; ++i) {
    outputs[i].index = i;
    outputs[i].want_float = 1;  // 要 float，RKNN 自动反量化
  }
  if (rknn_outputs_get(impl_->ctx, impl_->n_output, outputs.data(), nullptr) != 0) {
    return false;
  }
  DMS_STAGE_MARK(LM_RUN);   // NPU 推理结束

  // ---- 解码 ----
  // 输出 [1,212]，布局为 (x0,y0,x1,y1,...)，取值范围 [-1,1]
  // 换算到 192 像素坐标：v_px = (v + 1) * 96
  const int need = kLandmarkNum * 2;
  if (outputs[0].size < static_cast<uint32_t>(need * sizeof(float))) {
    rknn_outputs_release(impl_->ctx, impl_->n_output, outputs.data());
    return false;
  }
  const float* raw = static_cast<const float*>(outputs[0].buf);
  const float kHalf = static_cast<float>(impl_->in_w) * 0.5f;
  for (int i = 0; i < kLandmarkNum; ++i) {
    pts[i][0] = (raw[i * 2 + 0] + 1.0f) * kHalf;
    pts[i][1] = (raw[i * 2 + 1] + 1.0f) * kHalf;
  }

  rknn_outputs_release(impl_->ctx, impl_->n_output, outputs.data());

  const auto t1 = std::chrono::steady_clock::now();
  impl_->ms = static_cast<float>(std::chrono::duration<double, std::milli>(t1 - t0).count());
  DMS_STAGE_MARK(LM_POST);   // 后处理结束
  return true;
}

void FaceLandmark::set_core(int core_id) {
  if (core_id < 0) return;
  const rknn_core_mask mask = (core_id == 0)   ? RKNN_NPU_CORE_0
                              : (core_id == 1) ? RKNN_NPU_CORE_1
                                               : RKNN_NPU_CORE_2;
  check(rknn_set_core_mask(impl_->ctx, mask), "rknn_set_core_mask(关键点)");
}

}  // namespace dms

