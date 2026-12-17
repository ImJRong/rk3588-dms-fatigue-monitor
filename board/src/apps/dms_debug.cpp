// 旧分类链路中间产物导出（legacy 调试工具，不参与主链路）
//
// 目的：把「检测 -> 裁脸 -> 补黑边 -> 缩放 -> 转色 -> 分类 -> 判定」每一步的
//       图像都存下来，用眼睛看是哪一步把脸搞坏了。
//
// 每张输入图会在 output/stages/<图片名>/ 下产出：
//   1_input.jpg     原始输入
//   2_detect.jpg    检测框（所有人脸）+ 关键点 + 检测分数，选中的那张加粗
//   3_crop.jpg      FaceDetector::crop() 裁出来的脸，分类器的输入
//   4_square.jpg    补黑边成正方形（legacy_classifier.cpp 第 110~118 行那一段）
//   5_input224.jpg  缩放到 224x224 再 BGR->RGB，网络真正吃进去的像素
//                   （颜色看着怪是正常的：RGB 数据按 BGR 存盘，红蓝互换）
//   6_x4.jpg        5 放大 4 倍，224 直接看太小
//   7_result.jpg    最终判定（类别 + 三类概率）叠回原图
//   0_pipeline.jpg  以上横向拼成一张，一眼看完
//
// 用法：
//   ./build/dms_debug <图片目录 或 单张图片>
//
// 注意：4/5 两步是照着 legacy_classifier.cpp 复制的一份，只为了能拿到中间图。
//       以后改预处理，两边要一起改，否则这个工具导出的就是假图。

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

// 和 dms_demo.cpp 保持一致：检测阈值 0.5、NMS 0.3、外扩 0.35
const float kScoreTh = 0.5f;
const float kNmsTh = 0.3f;
const float kPad = 0.35f;

const int kThumbH = 320;  // 拼图里每张的高度

// 把图缩到指定高度（宽度按比例），空的就给块灰板，保证 hconcat 不炸
cv::Mat to_h(const cv::Mat& src, int h) {
  if (src.empty()) return cv::Mat(h, h, CV_8UC3, cv::Scalar(40, 40, 40));
  const double s = static_cast<double>(h) / src.rows;
  const int w = std::max(1, static_cast<int>(std::lround(src.cols * s)));
  cv::Mat out;
  cv::resize(src, out, cv::Size(w, h), 0, 0, cv::INTER_AREA);
  return out;
}

// 图上方加一条黑边写标题，拼图用
cv::Mat with_caption(const cv::Mat& img, const std::string& text) {
  const int bar = 26;
  cv::Mat out;
  cv::copyMakeBorder(img, out, bar, 0, 0, 0, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
  cv::putText(out, text, cv::Point(6, bar - 8), cv::FONT_HERSHEY_SIMPLEX, 0.55,
              cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
  return out;
}

// 收集待处理的图片路径。
// path 可以是目录（递归遍历，支持按类别分好子目录的摆法），也可以是单张图片。
// 只认 .jpg/.jpeg/.png/.bmp（大小写不敏感），结果按路径排序，保证多次运行顺序一致。
std::vector<std::string> collect(const std::string& path) {
  std::vector<std::string> out;
  auto is_img = [](const std::string& p) {
    const size_t dot = p.find_last_of('.');
    if (dot == std::string::npos) return false;
    std::string e = p.substr(dot);
    for (auto& c : e) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return e == ".jpg" || e == ".jpeg" || e == ".png" || e == ".bmp";
  };
  std::error_code ec;
  if (fs::is_directory(path, ec)) {
    for (const auto& e : fs::recursive_directory_iterator(path, ec)) {
      if (e.is_regular_file(ec) && is_img(e.path().string())) out.push_back(e.path().string());
    }
  } else if (is_img(path)) {
    out.push_back(path);
  }
  std::sort(out.begin(), out.end());
  return out;
}

}  // namespace

int dms_debug_main(int argc, char** argv) {
  if (argc < 2) {
    std::printf("用法: %s <图片目录 或 单张图片> [pad] [mode] [noimg]\n", argv[0]);
    std::printf("  pad   裁脸外扩倍数，默认 0.35（和 dms_demo 一致），0 表示贴紧人脸框\n");
    std::printf("  mode  0 = 补黑边成正方形（默认，和 legacy_classifier.cpp 一致）\n");
    std::printf("        1 = 直接拉伸成正方形（对照用）\n");
    std::printf("  noimg 只跑统计不存中间图，用于全量评估\n");
    std::printf("  产出: output/stages/<图片名>_p<pad>_m<mode>/1_input.jpg ... 0_pipeline.jpg\n");
    return 1;
  }

  const std::string input = argv[1];
  // 可选参数，用来做对照实验：
  //   argv[2] = pad 倍数（默认 0.35，和 dms_demo 一致）
  //   argv[3] = 0 补黑边（默认，和 legacy_classifier.cpp 一致） / 1 直接拉伸成正方形
  const float pad = argc > 2 ? static_cast<float>(std::atof(argv[2])) : kPad;
  const int mode = argc > 3 ? std::atoi(argv[3]) : 0;
  // argv[4] 传 "noimg" 就只跑统计不存图，用于全量评估
  const bool dump_img = !(argc > 4 && std::string(argv[4]) == "noimg");
  std::vector<std::string> images = collect(input);
  if (images.empty()) {
    std::printf("[错误] 没找到图片: %s\n", input.c_str());
    return 1;
  }
  std::printf("共 %zu 张图\n\n", images.size());

  std::error_code ec;
  fs::create_directories("output/stages", ec);

  try {
    dms::FaceDetector det(kModelFace, kScoreTh, kNmsTh);
    dms::LegacyClassifier clf(kModelCls);
    const int IN_W = clf.input_w();
    const int IN_H = clf.input_h();

    FILE* fsum = std::fopen("output/stages/summary.txt", "w");
    if (fsum) {
      std::fprintf(fsum,
                   "file\tframe\tdet_score\tbox_x\tbox_y\tbox_w\tbox_h\t"
                   "crop_w\tcrop_h\tsquare_side\tdx\tdy\tpred\ta\tm\ty\tms\n");
    }

    // 统计口径：只算「检测到脸 + 真值已知」的图，
    // 无脸帧单独计数，不塞进分母（dms_demo 那里就是混进去了，导致准确率被稀释）
    int tot = 0, corr = 0, noface = 0;
    int cm[3][3] = {{0}};

    for (size_t i = 0; i < images.size(); ++i) {
      const std::string& f = images[i];
      cv::Mat frame = cv::imread(f, cv::IMREAD_COLOR);
      if (frame.empty()) {
        std::printf("[%zu/%zu] 读不进，跳过: %s\n", i + 1, images.size(), f.c_str());
        continue;
      }

      // 真值从路径里找（平铺目录没有类别名，truth = -1，不计入统计）
      int truth = -1;
      for (int k = 0; k < 3; ++k) {
        if (f.find(dms::CLASS_NAMES[k]) != std::string::npos) {
          truth = k;
          break;
        }
      }

      const std::string stem = fs::path(f).stem().string();
      // 目录名带上参数，不同对照组合互不覆盖
      char tag[96];
      std::snprintf(tag, sizeof(tag), "%s_p%03d_m%d", stem.c_str(),
                    static_cast<int>(std::lround(pad * 100)), mode);
      const std::string dir = (fs::path("output") / "stages" / tag).string();
      if (dump_img) fs::create_directories(dir, ec);
      auto save = [&](const cv::Mat& m, const std::string& name) {
        if (dump_img && !m.empty()) cv::imwrite((fs::path(dir) / name).string(), m);
      };

      std::printf("========== [%zu/%zu] %s  %dx%d ==========\n", i + 1, images.size(),
                  fs::path(f).filename().string().c_str(), frame.cols, frame.rows);
      save(frame, "1_input.jpg");

      // ---------- 步骤 1：检测 ----------
      std::vector<dms::Face> faces = det.detect(frame);
      dms::Face main;
      const bool got = dms::FaceDetector::pick_main(faces, main);

      cv::Mat vis_det = frame.clone();
      for (size_t k = 0; k < faces.size(); ++k) {
        const dms::Face& fa = faces[k];
        const bool chosen = got && fa.box == main.box;
        const cv::Scalar col = chosen ? cv::Scalar(0, 200, 0) : cv::Scalar(160, 160, 160);
        cv::rectangle(vis_det, fa.box, col, chosen ? 3 : 1);
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.2f", fa.score);
        cv::putText(vis_det, buf, cv::Point(fa.box.x, std::max(14, fa.box.y - 6)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv::LINE_AA);
        for (int n = 0; n < 5; ++n) {
          cv::circle(vis_det, fa.landmarks[n], 3, chosen ? cv::Scalar(0, 0, 255)
                                                         : cv::Scalar(120, 120, 120),
                     -1);
        }
      }
      if (!got) {
        cv::putText(vis_det, "NO FACE DETECTED", cv::Point(10, 34), cv::FONT_HERSHEY_SIMPLEX,
                    1.0, cv::Scalar(0, 0, 255), 2, cv::LINE_AA);
      }
      save(vis_det, "2_detect.jpg");

      std::printf("  [检测] 找到 %zu 张脸", faces.size());
      if (got) {
        std::printf("，选中最大的一张 score=%.3f box=(%d,%d,%dx%d)", main.score, main.box.x,
                    main.box.y, main.box.width, main.box.height);
      }
      std::printf("\n");

      cv::Mat crop, square, in224, result;
      int side = 0, dx = 0, dy = 0;
      dms::ClassResult res;

      if (!got) {
        // 没脸：只出原图 + 一张写 NO FACE 的结果图，其余步骤留空
        result = frame.clone();
        cv::putText(result, "NO FACE -> no classification", cv::Point(10, 34),
                    cv::FONT_HERSHEY_SIMPLEX, 0.9, cv::Scalar(0, 0, 255), 2, cv::LINE_AA);
        save(result, "7_result.jpg");

        std::vector<cv::Mat> row;
        row.push_back(with_caption(to_h(frame, kThumbH), "1 input"));
        row.push_back(with_caption(to_h(vis_det, kThumbH), "2 detect: NO FACE"));
        row.push_back(with_caption(to_h(cv::Mat(), kThumbH), "3 crop: -"));
        row.push_back(with_caption(to_h(cv::Mat(), kThumbH), "4 square: -"));
        row.push_back(with_caption(to_h(cv::Mat(), kThumbH), "5 input224: -"));
        row.push_back(with_caption(to_h(result, kThumbH), "7 result"));
        cv::Mat pipe;
        cv::hconcat(row, pipe);
        save(pipe, "0_pipeline.jpg");

        if (fsum) {
          std::fprintf(fsum, "%s\t%dx%d\t0\t\t\t\t\t\t\t\t\t\tNO_FACE\t\t\t\t0\n", stem.c_str(),
                       frame.cols, frame.rows);
        }
        if (truth >= 0) ++noface;
        continue;
      }

      // ---------- 步骤 2：裁脸（pad=0.35）----------
      crop = (mode == 2) ? dms::FaceDetector::crop_by_landmarks(frame, main)
                         : dms::FaceDetector::crop(frame, main, pad);
      if (crop.empty()) {
        std::printf("  [裁脸] 失败（框贴边被裁没了）\n");
        continue;
      }
      save(crop, "3_crop.jpg");
      std::printf("  [裁脸] pad=%.2f -> %dx%d（原框 %dx%d 外扩后裁到画面边界内）\n", pad,
                  crop.cols, crop.rows, main.box.width, main.box.height);

      // ---------- 步骤 3：补黑边成正方形 ----------
      // mode=0 和 legacy_classifier.cpp 里 infer() 的预处理逐行一致
      // mode=1 直接拉伸（等价于训练时 cv2.resize(img, (224,224)) 那种做法）
      side = std::max(crop.cols, crop.rows);
      if (mode == 2) {
        // KP 模式：裁剪比例已是 1.94:2.71，直接拉成 224（等价训练时的 cv2.resize）
        cv::resize(crop, square, cv::Size(IN_W, IN_H), 0, 0, cv::INTER_AREA);
        dx = dy = 0;
      } else if (mode == 0) {
        square = cv::Mat(side, side, CV_8UC3, cv::Scalar(0, 0, 0));
        dx = (side - crop.cols) / 2;
        dy = (side - crop.rows) / 2;
        crop.copyTo(square(cv::Rect(dx, dy, crop.cols, crop.rows)));
      } else {
        cv::resize(crop, square, cv::Size(side, side), 0, 0, cv::INTER_AREA);
        dx = dy = 0;
      }
      save(square, "4_square.jpg");
      if (mode == 2) {
        std::printf("  [送网] 关键点裁剪 %dx%d -> 直接拉伸 224x224（无黑边）\n", crop.cols,
                    crop.rows);
      } else if (mode == 0) {
        std::printf("  [补方] %dx%d -> %dx%d，左%d 右%d 上%d 下%d 是黑边（占比 %.0f%%）\n",
                    crop.cols, crop.rows, side, side, dx, side - crop.cols - dx, dy,
                    side - crop.rows - dy,
                    100.0 * (side * side - crop.cols * crop.rows) / (side * side));
      } else {
        std::printf("  [补方] 模式1：直接拉伸 %dx%d -> %dx%d（无黑边）\n", crop.cols, crop.rows,
                    side, side);
      }

      // ---------- 步骤 4：缩放到 224x224 ----------
      cv::resize(square, in224, cv::Size(IN_W, IN_H), 0, 0, cv::INTER_AREA);
      std::printf("  [缩放] %dx%d -> %dx%d  INTER_AREA\n", side, side, IN_W, IN_H);

      // ---------- 步骤 5：BGR -> RGB ----------
      cv::Mat rgb;
      cv::cvtColor(in224, rgb, cv::COLOR_BGR2RGB);
      save(rgb, "5_input224.jpg");  // 这张存出来红蓝是反的，那正是网络看到的样子
      cv::Mat big;
      cv::resize(in224, big, cv::Size(IN_W * 4, IN_H * 4), 0, 0, cv::INTER_NEAREST);
      save(big, "6_x4.jpg");  // 这张用 BGR 存，颜色正常，方便看内容
      std::printf("  [转色] BGR -> RGB（5_input224.jpg 颜色反着是正常的）\n");

      // ---------- 步骤 6：分类 ----------
      std::string pred = "none";
      float a = 0, m = 0, y = 0;
      // 推理走 LegacyClassifier 内部统一的预处理；mode 0 用 Pad（补黑边），其余用 Stretch
      const bool ok = clf.infer(
          crop, res, mode == 0 ? dms::ResizeMode::Pad : dms::ResizeMode::Stretch);
      if (ok) {
        pred = dms::CLASS_NAMES[res.cls];
        a = res.prob[0];
        m = res.prob[1];
        y = res.prob[2];
        std::printf("  [分类] %s  (alert %.2f / microsleep %.2f / yawning %.2f)  %.1f ms\n",
                    pred.c_str(), a, m, y, res.ms);
        if (truth >= 0) {
          ++tot;
          ++cm[truth][res.cls];
          if (truth == res.cls) ++corr;
        }
      } else {
        std::printf("  [分类] 推理失败\n");
      }

      // ---------- 步骤 7：最终结果 ----------
      result = frame.clone();
      cv::rectangle(result, main.box, dms::CLASS_COLORS[res.cls], 3);
      for (int n = 0; n < 5; ++n) {
        cv::circle(result, main.landmarks[n], 4, cv::Scalar(0, 0, 255), -1);
      }
      {
        char l1[160], l2[160];
        std::snprintf(l1, sizeof(l1), "%s %.2f", pred.c_str(), ok ? res.prob[res.cls] : 0.f);
        std::snprintf(l2, sizeof(l2), "a%.2f m%.2f y%.2f", a, m, y);
        const int by = std::max(40, main.box.y - 12);
        cv::putText(result, l1, cv::Point(std::max(4, main.box.x), by),
                    cv::FONT_HERSHEY_SIMPLEX, 1.1, dms::CLASS_COLORS[res.cls], 3, cv::LINE_AA);
        cv::putText(result, l2, cv::Point(std::max(4, main.box.x), by + 30),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, dms::CLASS_COLORS[res.cls], 2, cv::LINE_AA);
      }
      save(result, "7_result.jpg");

      // ---------- 拼图 ----------
      {
        std::vector<cv::Mat> row;
        row.push_back(with_caption(to_h(frame, kThumbH), "1 input"));
        row.push_back(with_caption(to_h(vis_det, kThumbH), "2 detect"));
        row.push_back(with_caption(to_h(crop, kThumbH), "3 crop"));
        row.push_back(with_caption(to_h(square, kThumbH), "4 square(pad)"));
        row.push_back(with_caption(to_h(in224, kThumbH), "5 input224"));
        row.push_back(with_caption(to_h(result, kThumbH), "7 result: " + pred));
        cv::Mat pipe;
        cv::hconcat(row, pipe);
        save(pipe, "0_pipeline.jpg");
      }

      if (fsum) {
        std::fprintf(fsum, "%s\t%dx%d\t%.3f\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%s\t%.3f\t%.3f\t%.3f\t%.1f\n",
                     stem.c_str(), frame.cols, frame.rows, main.score, main.box.x, main.box.y,
                     main.box.width, main.box.height, crop.cols, crop.rows, side, dx, dy,
                     pred.c_str(), a, m, y, res.ms);
      }
      std::printf("  [存图] %s/\n\n", dir.c_str());
    }

    if (fsum) {
      std::fclose(fsum);
      std::printf("汇总: output/stages/summary.txt\n");
    }

    // ---- 准确率汇总（只算有脸 + 真值已知的）----
    if (tot > 0) {
      std::printf("\n===== 汇总  pad=%.2f  mode=%d（%s）=====\n", pad, mode,
                  mode == 0 ? "补黑边" : "直接拉伸");
      std::printf("准确率 %d/%d = %.1f%%    无脸 %d 张（不计入分母）\n", corr, tot,
                  100.0 * corr / tot, noface);
      std::printf("混淆矩阵（行=真值 列=预测）:\n");
      std::printf("  %-11s %6s %6s %6s\n", "", "alert", "micro", "yawn");
      for (int r = 0; r < 3; ++r) {
        std::printf("  %-11s %6d %6d %6d\n", dms::CLASS_NAMES[r], cm[r][0], cm[r][1], cm[r][2]);
      }
    }
    std::printf("全部完成。\n");
  } catch (const std::exception& e) {
    std::printf("[异常] %s\n", e.what());
    return 1;
  }
  return 0;
}

