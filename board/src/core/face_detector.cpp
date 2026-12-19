// 实现 face_detector.hpp：YuNet RKNN 推理、letterbox 预处理与检测框后处理。

#include "face_detector.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "rknn_api.h"
#include "stage_prof.hpp"

namespace dms {

namespace {

constexpr int SZ = 640;  // 模型固定输入 640x640

// 【预处理：先补黑边成 1:1，再整体缩放到 640x640】
// 做法：长边缩到 640，短边按比例，左上角对齐，右边/下边补黑。
// 等价于"补成正方形再缩放"，只是补边和缩放一次做完。
//
// 为什么必须让长边顶满 640：若先把长边缩到 224 再放进 640 画布，
// 有效画面只剩画布的 1/9，脸特别小，远景人脸直接漏检。
// 长边顶满、整块 640 都用上，才能保住远处的小目标。
//
// 代价是特写画面里脸会偏大、检测分偏低（实测约 0.59），
// 所以 score_threshold 默认值相应调低来适配特写场景。
constexpr int STRIDES[3] = {8, 16, 32};
// 每个 stride 上的网格数（640/8=80 → 80×80=6400 个格子）
constexpr int GRID[3] = {SZ / 8, SZ / 16, SZ / 32};
// RKNN 输出顺序：cls_8, cls_16, cls_32, obj_8, obj_16, obj_32,
//               bbox_8, bbox_16, bbox_32, kps_8, kps_16, kps_32
constexpr int N_OUT = 12;

// ---- 关键点裁剪规范（FL3D 600 张标注统计，详见 crop_by_landmarks()）----
// D 为眼中心到嘴中心的纵向距离，用作与人脸大小无关的尺度基准。
constexpr float KP_W_RATIO = 1.94f;  // 裁剪框宽 = 1.94 D
constexpr float KP_H_RATIO = 2.71f;  // 裁剪框高 = 2.71 D
constexpr float KP_EYE_X = 0.531f;   // 眼睛中心在裁剪框内的横向相对位置
constexpr float KP_EYE_Y = 0.382f;   // 眼睛中心在裁剪框内的纵向相对位置
constexpr float KP_MIN_D = 4.0f;     // D 小于该值视为检测异常（像素）

void check(int ret, const char* what) {
  if (ret != 0) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "%s 失败，返回码 %d", what, ret);
    throw std::runtime_error(buf);
  }
}

}  // namespace

struct FaceDetector::Impl {
  rknn_context ctx = 0;
  std::vector<unsigned char> model;
  cv::Mat canvas;      // 预处理画布，复用避免每帧重新分配
  float score_th;
  float nms_th;
  int top_k;
};

FaceDetector::FaceDetector(const std::string& model_path, float score_threshold,
                           float nms_threshold, int top_k)
    : impl_(new Impl()) {
  impl_->score_th = score_threshold;
  impl_->nms_th = nms_threshold;
  impl_->top_k = top_k;

  std::ifstream ifs(model_path, std::ios::binary);
  if (!ifs) throw std::runtime_error("打不开检测模型: " + model_path);
  impl_->model.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
  if (impl_->model.empty()) throw std::runtime_error("检测模型是空的: " + model_path);

  check(rknn_init(&impl_->ctx, impl_->model.data(), impl_->model.size(), 0, nullptr),
        "rknn_init(检测)");

  // 检查输出个数，对不上就别往下跑了（模型换过、转错都会在这里暴露）
  rknn_input_output_num io_num;
  std::memset(&io_num, 0, sizeof(io_num));
  check(rknn_query(impl_->ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num)),
        "查询检测模型输入输出");
  if (io_num.n_output != N_OUT) {
    char buf[200];
    std::snprintf(buf, sizeof(buf),
                  "检测模型输出 %d 个，期望 %d 个。这个 .rknn 不是 YuNet 2023mar 转出来的？",
                  io_num.n_output, N_OUT);
    throw std::runtime_error(buf);
  }
  std::printf("[检测器] %s  输入 640x640  输出 %d 个\n", model_path.c_str(), io_num.n_output);
}

FaceDetector::~FaceDetector() {
  if (impl_) {
    if (impl_->ctx) rknn_destroy(impl_->ctx);
    delete impl_;
  }
}

std::vector<Face> FaceDetector::detect(const cv::Mat& frame) {
  std::vector<Face> result;
  if (frame.empty()) return std::vector<Face>();

  // ---- 预处理：长边缩到 640，短边按比例，右下补黑（等价于先补 1:1 再缩放）----
  const double ratio = static_cast<double>(SZ) / std::max(frame.cols, frame.rows);
  const int nw = std::max(1, static_cast<int>(frame.cols * ratio));
  const int nh = std::max(1, static_cast<int>(frame.rows * ratio));

  // 画布复用、只清补边区：每帧新建 1.2 MB Mat 会触发缺页，白白多几毫秒。
  if (impl_->canvas.empty()) impl_->canvas.create(SZ, SZ, CV_8UC3);
  cv::Mat& canvas = impl_->canvas;
  if (nh < SZ) canvas(cv::Rect(0, nh, SZ, SZ - nh)).setTo(0);
  if (nw < SZ) canvas(cv::Rect(nw, 0, SZ - nw, nh)).setTo(0);
  if (nw == frame.cols && nh == frame.rows) {
    frame.copyTo(canvas(cv::Rect(0, 0, nw, nh)));   // 同尺寸时 resize 只是白拷贝
  } else {
    cv::Mat resized;
    cv::resize(frame, resized, cv::Size(nw, nh), 0, 0, cv::INTER_AREA);
    resized.copyTo(canvas(cv::Rect(0, 0, nw, nh)));
  }

  DMS_STAGE_MARK(DET_PRE);   // 预处理结束（未启用计时时为空操作）

  // YuNet 不做归一化：blobFromImage 默认 scale=1、mean=0，直接喂 BGR 原值
  rknn_input in;
  std::memset(&in, 0, sizeof(in));
  in.index = 0;
  in.type = RKNN_TENSOR_UINT8;
  in.size = SZ * SZ * 3;
  in.fmt = RKNN_TENSOR_NHWC;
  in.buf = canvas.data;
  in.pass_through = 0;

  if (rknn_inputs_set(impl_->ctx, 1, &in) != 0) return result;
  if (rknn_run(impl_->ctx, nullptr) != 0) return result;

  std::vector<rknn_output> outs(N_OUT);
  std::memset(outs.data(), 0, sizeof(rknn_output) * N_OUT);
  for (int i = 0; i < N_OUT; ++i) {
    outs[i].index = i;
    outs[i].want_float = 1;
  }
  if (rknn_outputs_get(impl_->ctx, N_OUT, outs.data(), nullptr) != 0) return result;
  DMS_STAGE_MARK(DET_RUN);   // NPU 推理结束

  // ---- 解码：照 OpenCV 4.10 face_detect.cpp 的 postProcess ----
  std::vector<cv::Rect> boxes;
  std::vector<float> scores;
  std::vector<cv::Point2f> kps_all;  // 每张脸 5 个点，连续存

  for (int s = 0; s < 3; ++s) {
    const int stride = STRIDES[s];
    const int cols = GRID[s];
    const int rows = GRID[s];
    const float* cls_v = static_cast<const float*>(outs[s].buf);
    const float* obj_v = static_cast<const float*>(outs[s + 3].buf);
    const float* bbox_v = static_cast<const float*>(outs[s + 6].buf);
    const float* kps_v = static_cast<const float*>(outs[s + 9].buf);

    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < cols; ++c) {
        const size_t idx = static_cast<size_t>(r) * cols + c;

        // 分数 = sqrt(cls * obj)，两个都先夹到 [0,1]
        float cls_score = std::min(1.f, std::max(0.f, cls_v[idx]));
        float obj_score = std::min(1.f, std::max(0.f, obj_v[idx]));
        const float score = std::sqrt(cls_score * obj_score);
        if (score < impl_->score_th) continue;

        // 框：网格中心 + 偏移 × stride，宽高是 exp() 乘 stride
        const float cx = (c + bbox_v[idx * 4 + 0]) * stride;
        const float cy = (r + bbox_v[idx * 4 + 1]) * stride;
        const float w = std::exp(bbox_v[idx * 4 + 2]) * stride;
        const float h = std::exp(bbox_v[idx * 4 + 3]) * stride;

        // 关键点：相对网格的偏移 × stride
        for (int n = 0; n < 5; ++n) {
          kps_all.push_back(cv::Point2f(
              (kps_v[idx * 10 + 2 * n] + c) * stride,
              (kps_v[idx * 10 + 2 * n + 1] + r) * stride));
        }
        boxes.push_back(cv::Rect(static_cast<int>(cx - w / 2.f), static_cast<int>(cy - h / 2.f),
                                 static_cast<int>(w), static_cast<int>(h)));
        scores.push_back(score);
      }
    }
  }

  std::vector<int> keep;
  if (!boxes.empty()) {
    cv::dnn::NMSBoxes(boxes, scores, impl_->score_th, impl_->nms_th, keep, 1.f, impl_->top_k);
  }

  // letterbox 坐标 → 原图坐标
  const double inv = 1.0 / ratio;
  for (int k : keep) {
    Face f;
    const cv::Rect& b = boxes[k];
    f.box = cv::Rect(static_cast<int>(b.x * inv), static_cast<int>(b.y * inv),
                     static_cast<int>(b.width * inv), static_cast<int>(b.height * inv));
    f.score = scores[k];
    for (int n = 0; n < 5; ++n) {
      const cv::Point2f& p = kps_all[static_cast<size_t>(k) * 5 + n];
      f.landmarks[n] = cv::Point2f(static_cast<float>(p.x * inv),
                                   static_cast<float>(p.y * inv));
    }
    // 框可能超出图像边界，裁一下；裁完太小就丢掉
    f.box &= cv::Rect(0, 0, frame.cols, frame.rows);
    if (f.box.width > 4 && f.box.height > 4) result.push_back(f);
  }

  rknn_outputs_release(impl_->ctx, N_OUT, outs.data());

  // 面积大的排前面（多人同框时司机位取最大的）
  std::sort(result.begin(), result.end(),
            [](const Face& a, const Face& b) { return a.box.area() > b.box.area(); });
  DMS_STAGE_MARK(DET_POST);   // 后处理结束
  return result;
}

cv::Mat FaceDetector::crop(const cv::Mat& frame, const Face& face, float pad) {
  const int pad_w = static_cast<int>(face.box.width * pad);
  const int pad_h = static_cast<int>(face.box.height * pad);
  cv::Rect r(face.box.x - pad_w, face.box.y - pad_h, face.box.width + pad_w * 2,
             face.box.height + pad_h * 2);
  r &= cv::Rect(0, 0, frame.cols, frame.rows);
  if (r.width <= 0 || r.height <= 0) return cv::Mat();
  return frame(r).clone();
}

cv::Mat FaceDetector::crop_by_landmarks(const cv::Mat& frame, const Face& face) {
  if (frame.empty()) return cv::Mat();

  // 眼中心与嘴中心的纵向距离作为尺度基准
  const float eye_x = (face.landmarks[0].x + face.landmarks[1].x) * 0.5f;
  const float eye_y = (face.landmarks[0].y + face.landmarks[1].y) * 0.5f;
  const float mouth_y = (face.landmarks[3].y + face.landmarks[4].y) * 0.5f;
  const float D = mouth_y - eye_y;
  if (D < KP_MIN_D) return cv::Mat();  // 脸太远或关键点异常

  const int w = std::max(8, static_cast<int>(std::lround(KP_W_RATIO * D)));
  const int h = std::max(8, static_cast<int>(std::lround(KP_H_RATIO * D)));
  const int x0 = static_cast<int>(std::lround(eye_x - KP_EYE_X * w));
  const int y0 = static_cast<int>(std::lround(eye_y - KP_EYE_Y * h));

  // 出画部分留黑，保证裁剪框比例恒为 1.94:2.71
  cv::Mat out(h, w, CV_8UC3, cv::Scalar(0, 0, 0));
  const cv::Rect want(x0, y0, w, h);
  const cv::Rect valid = want & cv::Rect(0, 0, frame.cols, frame.rows);
  if (valid.width <= 0 || valid.height <= 0) return cv::Mat();
  frame(valid).copyTo(
      out(cv::Rect(valid.x - want.x, valid.y - want.y, valid.width, valid.height)));
  return out;
}

bool FaceDetector::pick_main(const std::vector<Face>& faces, Face& out) {
  if (faces.empty()) return false;
  out = faces[0];  // detect 里已按面积排序
  return true;
}

void FaceDetector::set_core(int core_id) {
  if (core_id < 0) return;
  const rknn_core_mask mask = (core_id == 0)   ? RKNN_NPU_CORE_0
                              : (core_id == 1) ? RKNN_NPU_CORE_1
                                               : RKNN_NPU_CORE_2;
  check(rknn_set_core_mask(impl_->ctx, mask), "rknn_set_core_mask(检测)");
}

}  // namespace dms











