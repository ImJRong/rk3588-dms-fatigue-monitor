// 旧三分类对照（legacy）：单张图三种裁脸方案对比
//
//             1 输入   2 检测   3 裁剪   4 送进网络   5 结果
//   OLD pad0.35  ┐
//   NEW pad0.10  ├ 三种方案上下三行，其余步骤完全一致
//   KP  自适应   ┘
//
// 三种方案的区别只在「怎么从原图裁出脸」和「怎么变成 224」：
//   OLD : 框外扩 35%，补黑边成正方形
//   NEW : 框外扩 10%，补黑边成正方形
//   KP  : 用 YuNet 的 5 个关键点算出脸的真实范围，裁成 1.94D x 2.71D 再拉伸
//         （D = 眼到嘴的距离；1.94 / 2.71 / 眼睛位置 0.531,0.382 是从训练集
//          600 张标注统计出来的，等于复现训练数据的裁剪规范）
//
// 用法（在 ~/dms 下）:
//   ./build/dms_compare 某张图.jpg
// 产出：output/compare/<图片名>_compare.jpg

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "legacy_classifier.hpp"
#include "face_detector.hpp"

namespace fs = std::filesystem;

namespace {

const char* kModelFace = "models/face_detection_yunet_2023mar.rknn";
const char* kModelCls = "models/mobilenet_v3_small_224.rknn";

const float kScoreTh = 0.5f;
const float kNmsTh = 0.3f;

const int CELL_H = 280;
const int CAP_H = 28;
const int LABEL_W = 165;

cv::Mat to_h(const cv::Mat& src, int h) {
  if (src.empty()) return cv::Mat(h, h, CV_8UC3, cv::Scalar(45, 45, 45));
  const double s = static_cast<double>(h) / src.rows;
  const int w = std::max(1, static_cast<int>(std::lround(src.cols * s)));
  cv::Mat out;
  cv::resize(src, out, cv::Size(w, h), 0, 0, cv::INTER_AREA);
  return out;
}

cv::Mat with_cap(const cv::Mat& img, const std::string& text) {
  cv::Mat body = to_h(img, CELL_H);
  cv::Mat out;
  cv::copyMakeBorder(body, out, CAP_H, 0, 0, 0, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
  cv::putText(out, text, cv::Point(5, CAP_H - 8), cv::FONT_HERSHEY_SIMPLEX, 0.44,
              cv::Scalar(240, 240, 240), 1, cv::LINE_AA);
  return out;
}

cv::Mat label_col(const std::string& l1, const std::string& l2, cv::Scalar c) {
  cv::Mat m(CELL_H + CAP_H, LABEL_W, CV_8UC3, cv::Scalar(22, 22, 22));
  cv::putText(m, l1, cv::Point(8, CELL_H / 2 + 8), cv::FONT_HERSHEY_SIMPLEX, 0.52, c, 2,
              cv::LINE_AA);
  cv::putText(m, l2, cv::Point(8, CELL_H / 2 + 36), cv::FONT_HERSHEY_SIMPLEX, 0.46,
              cv::Scalar(190, 190, 190), 1, cv::LINE_AA);
  return m;
}

struct Run {
  int cls = 0;
  float prob = 0.f;
  float probs[3] = {0.f, 0.f, 0.f};
  float ms = 0.f;
  bool ok = false;
  float face_ratio = 0.f;
  cv::Mat crop, pre224, vis_res;
};

// 用指定方案跑一遍「裁脸 → 变正方形 → 分类」，返回裁剪图、送网输入和判定结果。
//   kp=false：按 pad 外扩裁脸，再补黑边成正方形（对应主链路的裁法）
//   kp=true ：按关键点自适应裁脸，直接拉伸到 224（与训练时的裁剪规范对齐）
// kp=true 时 pad 参数被忽略。裁剪失败或推理失败时返回值的 ok 为 false。
Run run_one(const cv::Mat& frame, const dms::Face& main, dms::LegacyClassifier& clf, float pad,
            bool kp) {
  Run r;

  r.crop = kp ? dms::FaceDetector::crop_by_landmarks(frame, main)
              : dms::FaceDetector::crop(frame, main, pad);
  if (r.crop.empty()) return r;

  r.face_ratio = (static_cast<float>(main.box.width) * main.box.height) /
                 (static_cast<float>(r.crop.cols) * r.crop.rows);

  if (kp) {
    // 直接拉伸到 224，等价于训练时的 cv2.resize。
    // 裁剪比例已是 1.94:2.71，拉成 1:1 后的压缩量和训练一致。
    cv::resize(r.crop, r.pre224, cv::Size(clf.input_w(), clf.input_h()), 0, 0, cv::INTER_AREA);
  } else {
    const int side = std::max(r.crop.cols, r.crop.rows);
    cv::Mat square(side, side, CV_8UC3, cv::Scalar(0, 0, 0));
    const int dx = (side - r.crop.cols) / 2;
    const int dy = (side - r.crop.rows) / 2;
    r.crop.copyTo(square(cv::Rect(dx, dy, r.crop.cols, r.crop.rows)));
    cv::resize(square, r.pre224, cv::Size(clf.input_w(), clf.input_h()), 0, 0, cv::INTER_AREA);
  }

  dms::ClassResult cr;
  // 推理交给 LegacyClassifier 内部统一预处理；pre224 只是用于出图展示
  r.ok = clf.infer(r.crop, cr,
                   kp ? dms::ResizeMode::Stretch : dms::ResizeMode::Pad);
  if (!r.ok) return r;
  r.cls = cr.cls;
  r.prob = cr.prob[cr.cls];
  r.probs[0] = cr.prob[0];
  r.probs[1] = cr.prob[1];
  r.probs[2] = cr.prob[2];
  r.ms = cr.ms;

  r.vis_res = frame.clone();
  cv::rectangle(r.vis_res, main.box, dms::CLASS_COLORS[r.cls], 3);
  for (int n = 0; n < 5; ++n) {
    cv::circle(r.vis_res, main.landmarks[n], 4, cv::Scalar(0, 0, 255), -1);
  }
  {
    char l1[128], l2[128];
    std::snprintf(l1, sizeof(l1), "%s %.2f", dms::CLASS_NAMES[r.cls], r.prob);
    std::snprintf(l2, sizeof(l2), "a%.2f m%.2f y%.2f", cr.prob[0], cr.prob[1], cr.prob[2]);
    const int by = std::max(42, main.box.y - 14);
    cv::putText(r.vis_res, l1, cv::Point(std::max(4, main.box.x), by), cv::FONT_HERSHEY_SIMPLEX,
                1.2, dms::CLASS_COLORS[r.cls], 3, cv::LINE_AA);
    cv::putText(r.vis_res, l2, cv::Point(std::max(4, main.box.x), by + 32),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, dms::CLASS_COLORS[r.cls], 2, cv::LINE_AA);
  }
  return r;
}

}  // namespace

int dms_compare_main(int argc, char** argv) {
  if (argc < 2) {
    std::printf("用法: %s <单张图片>\n", argv[0]);
    std::printf("  三行对比: OLD pad0.35 / NEW pad0.10 / KP 关键点自适应\n");
    return 1;
  }
  const std::string path = argv[1];

  cv::Mat frame = cv::imread(path, cv::IMREAD_COLOR);
  if (frame.empty()) {
    std::printf("[错误] 读不到图片: %s\n", path.c_str());
    return 1;
  }

  std::error_code ec;
  fs::create_directories("output/compare", ec);

  try {
    dms::FaceDetector det(kModelFace, kScoreTh, kNmsTh);
    dms::LegacyClassifier clf(kModelCls);

    std::vector<dms::Face> faces = det.detect(frame);
    dms::Face main;
    if (!dms::FaceDetector::pick_main(faces, main)) {
      std::printf("[结果] 这张图没检出人脸。\n");
      return 2;
    }

    cv::Mat vis_det = frame.clone();
    cv::rectangle(vis_det, main.box, cv::Scalar(0, 220, 0), 3);
    for (int n = 0; n < 5; ++n) {
      cv::circle(vis_det, main.landmarks[n], 4, cv::Scalar(0, 0, 255), -1);
    }

    const float eye_y = (main.landmarks[0].y + main.landmarks[1].y) * 0.5f;
    const float mouth_y = (main.landmarks[3].y + main.landmarks[4].y) * 0.5f;
    const float D = mouth_y - eye_y;

    std::printf("图片 %s  %dx%d\n", path.c_str(), frame.cols, frame.rows);
    std::printf("检测 score=%.3f  box=(%d,%d,%dx%d)\n", main.score, main.box.x, main.box.y,
                main.box.width, main.box.height);
    std::printf("眼到嘴 D=%.0f px（关键点裁剪规范：1.94D x 2.71D）\n\n", D);

    struct Cfg {
      const char* tag;
      const char* sub;
      float pad;
      bool kp;
      cv::Scalar color;
    };
    const Cfg cfgs[3] = {
        {"OLD", "pad 0.35", 0.35f, false, cv::Scalar(150, 150, 150)},
        {"NEW", "pad 0.10", 0.10f, false, cv::Scalar(80, 200, 255)},
        {"KP", "auto", 0.f, true, cv::Scalar(120, 255, 120)},
    };

    std::vector<cv::Mat> rows;
    for (int k = 0; k < 3; ++k) {
      Run r = run_one(frame, main, clf, cfgs[k].pad, cfgs[k].kp);
      std::printf("[%s] %s\n", cfgs[k].tag,
                  cfgs[k].kp ? "按关键点裁 + 拉伸" : "按 pad 裁 + 补黑边");
      if (r.crop.empty()) {
        std::printf("   裁剪失败\n\n");
        continue;
      }
      std::printf("   裁剪 %dx%d (比例 %.3f)  脸占面积 %.0f%%\n", r.crop.cols, r.crop.rows,
                  static_cast<float>(r.crop.cols) / r.crop.rows, r.face_ratio * 100.f);
      std::printf("   判定 %-10s %.2f  (a%.2f m%.2f y%.2f)   %.1f ms\n\n",
                  r.ok ? dms::CLASS_NAMES[r.cls] : "?", r.prob, r.probs[0], r.probs[1],
                  r.probs[2], r.ms);

      std::vector<cv::Mat> row;
      row.push_back(label_col(cfgs[k].tag, cfgs[k].sub, cfgs[k].color));

      char c1[64], c2[64], c3[80], c4[80], c5[80];
      std::snprintf(c1, sizeof(c1), "1 input %dx%d", frame.cols, frame.rows);
      std::snprintf(c2, sizeof(c2), "2 detect %.2f", main.score);
      std::snprintf(c3, sizeof(c3), "3 crop %dx%d r%.2f", r.crop.cols, r.crop.rows,
                    static_cast<float>(r.crop.cols) / r.crop.rows);
      std::snprintf(c4, sizeof(c4), "4 net-in %dx%d", clf.input_w(), clf.input_h());
      std::snprintf(c5, sizeof(c5), "5 result %s %.2f",
                    r.ok ? dms::CLASS_NAMES[r.cls] : "?", r.prob);

      row.push_back(with_cap(frame, c1));
      row.push_back(with_cap(vis_det, c2));
      row.push_back(with_cap(r.crop, c3));
      row.push_back(with_cap(r.pre224, c4));
      row.push_back(with_cap(r.vis_res, c5));

      cv::Mat line;
      cv::hconcat(row, line);
      rows.push_back(line);
      if (k < 2) {
        rows.push_back(cv::Mat(6, line.cols, CV_8UC3, cv::Scalar(0, 0, 0)));
      }
    }

    // 三种裁剪比例不同 -> 每行宽度不一样，vconcat 要求等宽，统一补到最宽
    int maxw = 0;
    for (const auto& r : rows) maxw = std::max(maxw, r.cols);
    for (auto& r : rows) {
      if (r.cols < maxw) {
        cv::Mat padded;
        cv::copyMakeBorder(r, padded, 0, 0, 0, maxw - r.cols, cv::BORDER_CONSTANT,
                           cv::Scalar(0, 0, 0));
        r = padded;
      }
    }

    cv::Mat out;
    cv::vconcat(rows, out);

    const std::string stem = fs::path(path).stem().string();
    const std::string dst = (fs::path("output") / "compare" / (stem + "_compare.jpg")).string();
    cv::imwrite(dst, out);
    std::printf("对比图已存: %s  (%dx%d)\n", dst.c_str(), out.cols, out.rows);
  } catch (const std::exception& e) {
    std::printf("[异常] %s\n", e.what());
    return 1;
  }
  return 0;
}

