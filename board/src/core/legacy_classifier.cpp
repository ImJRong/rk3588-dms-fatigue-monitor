// 实现 legacy_classifier.hpp：旧 MobileNetV3 三分类 RKNN 推理（对照链路）。

#include "legacy_classifier.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "rknn_api.h"

namespace dms {

namespace {

void check(int ret, const char* what) {
  if (ret != 0) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "%s 失败，返回码 %d", what, ret);
    throw std::runtime_error(buf);
  }
}

}  // namespace

struct LegacyClassifier::Impl {
  rknn_context ctx = 0;
  std::vector<unsigned char> model;  // rknn_init 之后这块内存不能释放
  int n_output = 1;
  int input_w = 224;
  int input_h = 224;
  int input_c = 3;
  bool input_nchw = false;
};

LegacyClassifier::LegacyClassifier(const std::string& model_path) : impl_(new Impl()) {
  // ---- 读模型文件 ----
  std::ifstream ifs(model_path, std::ios::binary);
  if (!ifs) throw std::runtime_error("打不开模型: " + model_path);
  impl_->model.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
  if (impl_->model.empty()) throw std::runtime_error("模型文件是空的: " + model_path);

  check(rknn_init(&impl_->ctx, impl_->model.data(), impl_->model.size(), 0, nullptr),
        "rknn_init");

  // ---- 查输入输出形状 ----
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

  // 一般报 [1,224,224,3]（NHWC）。若报 [1,3,224,224]，按 NCHW 解析。
  int h = in_attr.dims[1], w = in_attr.dims[2], c = in_attr.dims[3];
  if (c > 4 || in_attr.fmt == RKNN_TENSOR_NCHW) {
    impl_->input_nchw = true;
    c = in_attr.dims[1];
    h = in_attr.dims[2];
    w = in_attr.dims[3];
  }
  impl_->input_h = h;
  impl_->input_w = w;
  impl_->input_c = c;

  std::printf("[分类器] %s  输入 %dx%d×%d  输出 %d 个\n", model_path.c_str(), w, h, c,
              io_num.n_output);
}

LegacyClassifier::~LegacyClassifier() {
  if (impl_) {
    if (impl_->ctx) rknn_destroy(impl_->ctx);
    delete impl_;
  }
}

int LegacyClassifier::input_w() const { return impl_ ? impl_->input_w : 0; }

int LegacyClassifier::input_h() const { return impl_ ? impl_->input_h : 0; }

bool LegacyClassifier::set_core(int core_id) {
  if (!impl_ || !impl_->ctx) return false;
  rknn_core_mask mask;
  switch (core_id) {
    case 0: mask = RKNN_NPU_CORE_0; break;
    case 1: mask = RKNN_NPU_CORE_1; break;
    case 2: mask = RKNN_NPU_CORE_2; break;
    default: mask = RKNN_NPU_CORE_AUTO; break;  // -1 表示三核共用
  }
  return rknn_set_core_mask(impl_->ctx, mask) == 0;
}

bool LegacyClassifier::infer(const cv::Mat& face_bgr, ClassResult& out, ResizeMode mode) {
  if (!impl_ || !impl_->ctx || face_bgr.empty()) return false;
  const auto t0 = std::chrono::steady_clock::now();

  // ---- 预处理：变正方形 → 缩放到输入尺寸 → BGR 转 RGB ----
  // mode 决定「变正方形」这一步怎么做，默认 Stretch，与训练脚本的 cv2.resize 一致。
  // 为什么默认拉伸：训练时喂的就是拉伸图，推理也拉伸才能与训练分布对齐；
  // 补边会引入训练中不存在的黑边，还会放大裁剪框过大的问题。
  cv::Mat resized;
  if (mode == ResizeMode::Pad) {
    const int side = std::max(face_bgr.cols, face_bgr.rows);
    cv::Mat square(side, side, CV_8UC3, cv::Scalar(0, 0, 0));
    const int dx = (side - face_bgr.cols) / 2;
    const int dy = (side - face_bgr.rows) / 2;
    face_bgr.copyTo(square(cv::Rect(dx, dy, face_bgr.cols, face_bgr.rows)));
    cv::resize(square, resized, cv::Size(impl_->input_w, impl_->input_h), 0, 0,
               cv::INTER_AREA);
  } else {
    cv::resize(face_bgr, resized, cv::Size(impl_->input_w, impl_->input_h), 0, 0,
               cv::INTER_AREA);
  }
  cv::Mat rgb;
  cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
  if (!rgb.isContinuous()) rgb = rgb.clone();

  rknn_input inputs[1];
  std::memset(inputs, 0, sizeof(inputs));
  inputs[0].index = 0;
  inputs[0].type = RKNN_TENSOR_UINT8;
  inputs[0].size = static_cast<uint32_t>(impl_->input_w * impl_->input_h * impl_->input_c);
  inputs[0].fmt = RKNN_TENSOR_NHWC;
  inputs[0].buf = rgb.data;
  inputs[0].pass_through = 0;  // 让 RKNN 做 mean/std 归一化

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

  // ---- 输出是 logits [1,3]，softmax 在 CPU 上算 ----
  // 模型最后一层故意不接 softmax：分数范围 0~1 会被 int8 量化压成 1/256 的格子。
  const float* logits = static_cast<const float*>(outputs[0].buf);
  float max_logit = logits[0];
  for (int i = 1; i < 3; ++i) {
    if (logits[i] > max_logit) max_logit = logits[i];
  }
  float sum = 0.f;
  for (int i = 0; i < 3; ++i) {
    out.prob[i] = std::exp(logits[i] - max_logit);
    sum += out.prob[i];
  }
  out.cls = 0;
  float best = out.prob[0];
  for (int i = 0; i < 3; ++i) {
    out.prob[i] /= sum;
    if (out.prob[i] > best) {
      best = out.prob[i];
      out.cls = i;
    }
  }

  rknn_outputs_release(impl_->ctx, impl_->n_output, outputs.data());

  const auto t1 = std::chrono::steady_clock::now();
  out.ms = static_cast<float>(std::chrono::duration<double, std::milli>(t1 - t0).count());
  return true;
}

}  // namespace dms
