// 旧分类链路完整演示（legacy，对照用，不参与主链路）
//
// 职责：人脸检测 → MobileNetV3 三分类 → 旧 PERCLOS 时间窗 → 画仪表板。
// 对应早期 research/04_perclos_demo.py 的板端 C++ 版本，当前主链路是 dms_geo。
//
// 用法：
//   ./build/dms_demo <视频> [输出mp4] [fps]
//   ./build/dms_demo <图片目录>
//
//   例：./build/dms_demo data/seq_test.mp4 output/result.mp4 10
//

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "legacy_classifier.hpp"
#include "face_detector.hpp"
#include "perclos.hpp"

namespace {

const char* kModelFace = "models/face_detection_yunet_2023mar.rknn";
const char* kModelCls = "models/mobilenet_v3_small_224.rknn";

// ---- 和 PC 版 04_perclos_demo.py 完全相同的参数 ----
const double WINDOW_SEC = 30.0;
const double PERCLOS_WARN = 0.15;
const double PERCLOS_ALARM = 0.30;
const double YAWN_WARN = 3.0;
const int ALARM_NEED = 3;

// 画一行字，超出 max_w 就自动缩字号。
// 小视频（FL3D 出来的图只有 200 多像素宽）上不这么做文字会顶出面板。
void fit_text(cv::Mat& vis, const std::string& text, int x, int y, int max_w, double fs,
              cv::Scalar color, int thick = 1) {
  double size = std::max(fs, 0.25);
  for (int i = 0; i < 24; ++i) {
    int baseline = 0;
    const cv::Size sz = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, size, thick, &baseline);
    if (sz.width <= max_w || size <= 0.26) break;
    size -= 0.02;
  }
  cv::putText(vis, text, cv::Point(x, y), cv::FONT_HERSHEY_SIMPLEX, size, color, thick,
              cv::LINE_AA);
}

// 左上角仪表板。面板尺寸跟着画面宽度走，否则窄画面会被裁掉。
void draw_dashboard(cv::Mat& vis, const char* state, float conf, const dms::FatigueInfo& info,
                    bool alarm_on, double fps) {
  const int w = vis.cols;
  const int panel_w = std::min(w, 340);
  const double scale = panel_w / 340.0;
  const int panel_h = static_cast<int>(122 * std::max(scale, 0.62));

  // 半透明黑底，避免压住脸
  cv::Mat overlay = vis.clone();
  cv::rectangle(overlay, cv::Rect(0, 0, panel_w, panel_h), cv::Scalar(20, 20, 20), -1);
  cv::addWeighted(overlay, 0.62, vis, 0.38, 0, vis);

  const double fs_big = std::max(0.5, 0.7 * scale);
  const double fs_mid = std::max(0.38, 0.5 * scale);
  const double fs_sml = std::max(0.38, 0.46 * scale);
  const int thick = scale > 0.75 ? 2 : 1;
  const int pad = static_cast<int>(8 * scale);

  int y = static_cast<int>(26 * std::max(scale, 0.7));

  // 第一行：单帧状态。没检到脸就不写"清醒"，免得看起来像模型判出来的
  if (std::strcmp(state, "none") == 0) {
    fit_text(vis, "NO FACE", pad, y, panel_w - 2 * pad, fs_big, cv::Scalar(150, 150, 150),
             thick);
  } else {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s %.2f", state, conf);
    cv::Scalar color(200, 200, 200);
    for (int i = 0; i < 3; ++i) {
      if (std::strcmp(dms::CLASS_NAMES[i], state) == 0) color = dms::CLASS_COLORS[i];
    }
    fit_text(vis, buf, pad, y, panel_w - 2 * pad, fs_big, color, thick);
  }

  // 第二行：PERCLOS 进度条
  y += static_cast<int>(34 * std::max(scale, 0.7));
  cv::putText(vis, "PERCLOS", cv::Point(pad, y), cv::FONT_HERSHEY_SIMPLEX, fs_mid,
              cv::Scalar(220, 220, 220), 1, cv::LINE_AA);
  const int label_w = static_cast<int>(84 * scale);
  const int pct_w = static_cast<int>(44 * scale);
  const int bar_x = label_w;
  const int bar_w = std::max(30, panel_w - bar_x - pct_w);
  const int bar_h = std::max(7, static_cast<int>(14 * scale));
  const int bar_y = y - bar_h + 2;
  cv::rectangle(vis, cv::Rect(bar_x, bar_y, bar_w, bar_h), cv::Scalar(90, 90, 90), 1);
  const int fill = static_cast<int>(bar_w * std::min(1.0, info.perclos));
  cv::Scalar bar_color(110, 210, 110);  // 绿
  if (info.perclos >= PERCLOS_ALARM) {
    bar_color = cv::Scalar(60, 60, 235);  // 红
  } else if (info.perclos >= PERCLOS_WARN) {
    bar_color = cv::Scalar(60, 170, 245);  // 橙
  }
  if (fill > 0) cv::rectangle(vis, cv::Rect(bar_x, bar_y, fill, bar_h), bar_color, -1);
  {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%.0f%%", info.perclos * 100);
    cv::putText(vis, buf, cv::Point(bar_x + bar_w + 4, y), cv::FONT_HERSHEY_SIMPLEX, fs_mid,
                cv::Scalar(230, 230, 230), 1, cv::LINE_AA);
  }

  // 第三行：报警灯 + 等级 + 哈欠次数
  y += static_cast<int>(32 * std::max(scale, 0.7));
  const int r = std::max(5, static_cast<int>(9 * scale));
  const cv::Scalar lamp = alarm_on ? cv::Scalar(60, 60, 235) : cv::Scalar(95, 95, 95);
  const int cx = pad + r;
  cv::circle(vis, cv::Point(cx, y - r / 2), r, lamp, -1);
  cv::circle(vis, cv::Point(cx, y - r / 2), r, cv::Scalar(240, 240, 240), 1);

  // 英文短名
  const char* lev = info.level == dms::LEVEL_ALARM ? "ALARM"
                    : info.level == dms::LEVEL_WARN ? "WARN"
                                                     : "OK";
  char line[96];
  std::snprintf(line, sizeof(line), "%s%s yawn %d", alarm_on ? "! " : "", lev, info.yawns);
  const int tx = cx + r + static_cast<int>(6 * scale);
  fit_text(vis, line, tx, y, panel_w - tx - pad, fs_sml, cv::Scalar(235, 235, 235), 1);

  // 预热期还没满一个窗口时，面板右下角标一句，免得以为程序坏了
  if (info.warmup) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "warm %.0f/%.0fs", info.frames / std::max(fps, 1e-6),
                  WINDOW_SEC);
    fit_text(vis, buf, static_cast<int>(panel_w * 0.55),
             panel_h - static_cast<int>(4 * std::max(scale, 0.7)),
             static_cast<int>(panel_w * 0.45) - pad, fs_sml * 0.9, cv::Scalar(150, 150, 150),
             1);
  }
}

// 一帧的完整处理：检测 → 裁脸 → 分类 → 喂时间窗 → 测耗时。视频和图片目录共用。
//
// detector / clf 是常驻实例，不要在循环里重建：RKNN 上下文的初始化开销远大于单帧推理。
// tracker / alarm 都带内部状态（滑动窗口、连续命中计数），整段视频必须复用同一个，
// 每帧新建会使 PERCLOS 永远填不满窗口。
//
// 关键行为：没检测到人脸时**不喂**时间窗，只读 tracker.status()。
// 若照样喂一个"清醒"进去，等于向窗口塞入假阴性，会把 PERCLOS 稀释掉，
// 会导致应报的警报无法触发，修改前需确认下游逻辑可以接受。
struct FrameOut {
  bool has_face = false;
  dms::ClassResult res;
  dms::Face face;
  dms::FatigueInfo info;
  bool alarm_on = false;
  double ms_total = 0, ms_det = 0, ms_cls = 0;
};

FrameOut process_frame(const cv::Mat& frame, dms::FaceDetector& detector,
                       dms::LegacyClassifier& clf, dms::Perclos& tracker, dms::AlarmFilter& alarm) {
  FrameOut out;
  const auto t0 = std::chrono::steady_clock::now();

  std::vector<dms::Face> faces = detector.detect(frame);
  const bool got = dms::FaceDetector::pick_main(faces, out.face);
  const auto t1 = std::chrono::steady_clock::now();

  bool ok = false;
  if (got) {
    // 按 5 个关键点自适应裁脸，与训练数据的裁剪规范一致（见 README 第 9 节）。
    // 关键点异常（脸过远、检测抖动）时退回温和外扩，避免整帧被判成无脸。
    cv::Mat crop = dms::FaceDetector::crop_by_landmarks(frame, out.face);
    if (crop.empty()) crop = dms::FaceDetector::crop(frame, out.face, 0.15f);
    if (!crop.empty()) ok = clf.infer(crop, out.res);
  }
  const auto t2 = std::chrono::steady_clock::now();

  // 没检测到脸就不喂时间窗。否则等于"假设他还清醒"，
  // 白白把 PERCLOS 稀释低，该报的警报不出来。
  out.has_face = ok;
  if (!ok) {
    out.info = tracker.status();
  } else {
    out.info = tracker.update(out.res.cls);
    out.alarm_on = alarm.feed(out.info.level, dms::LEVEL_WARN);
  }

  out.ms_total = std::chrono::duration<double, std::milli>(t2 - t0).count();
  out.ms_det = std::chrono::duration<double, std::milli>(t1 - t0).count();
  out.ms_cls = std::chrono::duration<double, std::milli>(t2 - t1).count();
  return out;
}

}  // namespace

int dms_demo_main(int argc, char** argv) {
  if (argc < 2) {
    std::printf("用法: %s <视频> [输出mp4] [fps]\n", argv[0]);
    std::printf("      %s <图片目录>\n", argv[0]);
    return 1;
  }
  const std::string input = argv[1];
  const std::string out_video = argc > 2 ? argv[2] : "";
  const double fps_arg = argc > 3 ? std::atof(argv[3]) : 0.0;

  std::error_code ec;
  const bool is_image_dir = std::filesystem::is_directory(input, ec);

  try {
    dms::FaceDetector detector(kModelFace);
    dms::LegacyClassifier clf(kModelCls);
    dms::AlarmFilter alarm(ALARM_NEED);

    // ================= 图片目录模式 =================
    // 两种摆法都认：
    //   data/xxx/01.jpg                    所有图片平铺（没真值，只出图）
    //   data/xxx/{alert,microsleep,yawning}/*.jpg   分子目录（目录名当真值，算准确率）
    // 不管哪种，每张都会画框存到 output/pics/，方便肉眼看。
    if (is_image_dir) {
      dms::Perclos tracker(10.0, WINDOW_SEC, PERCLOS_WARN, PERCLOS_ALARM, YAWN_WARN);

      // 收图：不用 cv::glob（对不存在的目录会抛异常、对平铺目录行为不一致），
      // 直接走 std::filesystem 遍历，行为确定。
      auto is_img = [](const std::string& p) {
        const size_t dot = p.find_last_of('.');
        if (dot == std::string::npos) return false;
        std::string e = p.substr(dot);
        for (auto& c : e) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return e == ".jpg" || e == ".jpeg" || e == ".png" || e == ".bmp";
      };

      bool has_cls_dir = false;
      for (const char* cls : dms::CLASS_NAMES) {
        if (std::filesystem::is_directory(std::string(input) + "/" + cls, ec)) {
          has_cls_dir = true;
          break;
        }
      }

      std::vector<std::string> images;
      if (has_cls_dir) {
        for (const char* cls : dms::CLASS_NAMES) {
          const std::string d = std::string(input) + "/" + cls;
          if (!std::filesystem::is_directory(d, ec)) continue;
          for (const auto& e : std::filesystem::directory_iterator(d, ec)) {
            if (e.is_regular_file(ec) && is_img(e.path().string())) {
              images.push_back(e.path().string());
            }
          }
        }
      } else {
        for (const auto& e : std::filesystem::directory_iterator(input, ec)) {
          if (e.is_regular_file(ec) && is_img(e.path().string())) {
            images.push_back(e.path().string());
          }
        }
      }
      std::sort(images.begin(), images.end());
      std::printf("图片目录 %s  共 %zu 张\n", input.c_str(), images.size());

      std::filesystem::create_directories("output/pics", ec);

      // idx    处理过的图片总数（含无脸、含无真值的）
      // n_eval 参与评估的图片数（检出人脸 且 真值已知），准确率以它为分母
      // n_face 检出人脸的图片数，平均耗时以它为分母
      int idx = 0, corr = 0, no_face = 0, n_eval = 0, n_face = 0;
      int conf_mat[3][3] = {{0}};
      double ms_sum = 0;
      for (const auto& f : images) {
        cv::Mat frame = cv::imread(f, cv::IMREAD_COLOR);
        if (frame.empty()) continue;
        FrameOut o = process_frame(frame, detector, clf, tracker, alarm);
        // 真值从路径里找（平铺的图片找不到真值，truth = -1）
        int truth = -1;
        for (int i = 0; i < 3; ++i) {
          if (f.find(dms::CLASS_NAMES[i]) != std::string::npos) { truth = i; break; }
        }

        // ---- 每张都画框 + 大字标签，存图 ----
        cv::Mat vis = frame.clone();
        if (o.has_face) {
          const cv::Scalar color = dms::CLASS_COLORS[o.res.cls];
          cv::rectangle(vis, o.face.box, color, 3);
          for (int n = 0; n < 5; ++n) {
            cv::circle(vis, o.face.landmarks[n], 4, cv::Scalar(0, 0, 255), -1);
          }
          // 顶部大字：预测类别 + 置信度
          char line[128];
          std::snprintf(line, sizeof(line), "%s %.2f", dms::CLASS_NAMES[o.res.cls],
                        o.res.prob[o.res.cls]);
          const int base_y = std::max(38, o.face.box.y - 12);
          cv::putText(vis, line, cv::Point(std::max(4, o.face.box.x), base_y),
                      cv::FONT_HERSHEY_SIMPLEX, 1.3, color, 3, cv::LINE_AA);
          // 第二行小字：三类概率，便于判断是不是临界
          char line2[128];
          std::snprintf(line2, sizeof(line2), "a%.2f m%.2f y%.2f", o.res.prob[0], o.res.prob[1],
                        o.res.prob[2]);
          cv::putText(vis, line2, cv::Point(std::max(4, o.face.box.x), base_y + 26),
                      cv::FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv::LINE_AA);
          if (truth >= 0) {
            char line3[64];
            std::snprintf(line3, sizeof(line3), "truth: %s", dms::CLASS_NAMES[truth]);
            cv::putText(vis, line3, cv::Point(std::max(4, o.face.box.x), base_y + 52),
                        cv::FONT_HERSHEY_SIMPLEX, 0.7,
                        truth == o.res.cls ? cv::Scalar(0, 220, 0) : cv::Scalar(0, 0, 255), 2,
                        cv::LINE_AA);
          }
        } else {
          cv::putText(vis, "NO FACE", cv::Point(10, 40), cv::FONT_HERSHEY_SIMPLEX, 1.3,
                      cv::Scalar(150, 150, 150), 3, cv::LINE_AA);
        }
        {
          std::filesystem::path p(f);
          cv::imwrite((std::filesystem::path("output") / "pics" /
                       (std::to_string(idx) + "_" + p.stem().string() + ".jpg"))
                          .string(),
                      vis);
        }
        std::printf("  %2d  %-40s -> %-10s %.2f", idx,
                    std::filesystem::path(f).filename().string().c_str(),
                    o.has_face ? dms::CLASS_NAMES[o.res.cls] : "NO FACE",
                    o.has_face ? o.res.prob[o.res.cls] : 0.0);
        if (truth >= 0) std::printf("  %s", truth == o.res.cls ? "对" : "错");
        std::printf("\n");

        if (!o.has_face) { ++no_face; ++idx; continue; }
        ++n_face;
        if (truth >= 0) {
          ++conf_mat[truth][o.res.cls];
          if (truth == o.res.cls) ++corr;
          ++n_eval;
        }
        ms_sum += o.ms_total;
        ++idx;
      }

      const bool has_truth = (conf_mat[0][0] + conf_mat[0][1] + conf_mat[0][2] + conf_mat[1][0] +
                              conf_mat[1][1] + conf_mat[1][2] + conf_mat[2][0] + conf_mat[2][1] +
                              conf_mat[2][2]) > 0;
      if (has_truth) {
        std::printf("\n准确率 %d/%d = %.2f%%   无脸 %d 张   平均 %.1f ms/张\n", corr, n_eval,
                    n_eval > 0 ? 100.0 * corr / n_eval : 0.0, no_face,
                    n_face > 0 ? ms_sum / n_face : 0.0);
        std::printf("混淆矩阵（行=真值 列=预测）:\n");
        for (int i = 0; i < 3; ++i) {
          std::printf("  %-10s %4d %4d %4d\n", dms::CLASS_NAMES[i], conf_mat[i][0],
                      conf_mat[i][1], conf_mat[i][2]);
        }
      } else {
        std::printf("\n共 %d 张，无脸 %d 张，平均 %.1f ms/张\n", idx, no_face,
                    n_face > 0 ? ms_sum / n_face : 0.0);
        std::printf("（没有分子目录，不算准确率。看 output/pics/ 里的图）\n");
      }
      std::printf("带标注的图已存 output/pics/\n");
      return 0;
    }

    // ================= 视频模式 =================
    cv::VideoCapture cap(input);
    if (!cap.isOpened()) {
      std::printf("[错误] 打不开视频: %s\n", input.c_str());
      return 1;
    }
    const int w = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    const int h = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    const int n_total = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT));
    double fps = fps_arg > 0 ? fps_arg : cap.get(cv::CAP_PROP_FPS);
    if (fps < 1.0) fps = 25.0;

    dms::Perclos tracker(fps, WINDOW_SEC, PERCLOS_WARN, PERCLOS_ALARM, YAWN_WARN);
    cv::VideoWriter writer;
    if (!out_video.empty()) {
      writer.open(out_video, cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps,
                  cv::Size(w, h));
      if (!writer.isOpened()) std::printf("[警告] 视频写入器打不开，只跑不存\n");
    }

    std::printf("视频 %s  %dx%d  %d 帧  %.0f fps  窗口 %.0f 秒\n", input.c_str(), w, h,
                n_total, fps, WINDOW_SEC);
    std::printf("PERCLOS 阈值: 警告 %.0f%%  报警 %.0f%%\n\n", PERCLOS_WARN * 100,
                PERCLOS_ALARM * 100);

    int idx = 0, alarm_frames = 0, no_face_frames = 0;
    int state_count[3] = {0, 0, 0};
    double first_alarm_sec = -1.0;
    double ms_total = 0, ms_det = 0, ms_cls = 0;
    dms::FatigueInfo info;

    // 逐帧 CSV，列和 PC 版 04_perclos_demo.py 完全一致，
    // 这样两边结果可以直接 diff（哪一帧判得不一样，一眼能看出来）。
    std::string csv_path;
    {
      std::filesystem::path p(out_video.empty() ? input : out_video);
      csv_path = (std::filesystem::path("output") / (p.stem().string() + ".csv")).string();
      std::filesystem::create_directories("output", ec);
    }
    std::FILE* fcsv = std::fopen(csv_path.c_str(), "w");
    if (fcsv) {
      std::fprintf(fcsv,
                   "frame,time_sec,state,conf,perclos,yawn_per_min,level,alarm,yawns,warmup\n");
    }

    cv::Mat frame;
    while (cap.read(frame) && !frame.empty()) {
      FrameOut o = process_frame(frame, detector, clf, tracker, alarm);
      info = o.info;

      if (!o.has_face) {
        ++no_face_frames;
      } else {
        ++state_count[o.res.cls];
        if (o.alarm_on) {
          ++alarm_frames;
          if (first_alarm_sec < 0) first_alarm_sec = idx / fps;
        }
      }

      cv::Mat vis = frame.clone();
      if (o.has_face) cv::rectangle(vis, o.face.box, dms::CLASS_COLORS[o.res.cls], 2);
      draw_dashboard(vis, o.has_face ? dms::CLASS_NAMES[o.res.cls] : "none",
                     o.has_face ? o.res.prob[o.res.cls] : 0.f, info, o.alarm_on, fps);
      if (writer.isOpened()) writer.write(vis);

      if (fcsv) {
        std::fprintf(fcsv, "%d,%.2f,%s,%.3f,%.4f,%.2f,%d,%d,%d,%d\n", idx, idx / fps,
                     o.has_face ? dms::CLASS_NAMES[o.res.cls] : "none",
                     o.has_face ? o.res.prob[o.res.cls] : 0.0, info.perclos,
                     info.yawn_per_min, info.level, o.alarm_on ? 1 : 0, info.yawns,
                     info.warmup ? 1 : 0);
      }

      ms_total += o.ms_total;
      ms_det += o.ms_det;
      ms_cls += o.ms_cls;
      ++idx;

      if (idx % 50 == 0) {
        std::printf("  %d/%d 帧  PERCLOS %.0f%%  %s\n", idx, n_total, info.perclos * 100,
                    dms::LEVEL_NAME[info.level]);
        std::fflush(stdout);
      }
    }
    cap.release();
    if (writer.isOpened()) writer.release();
    if (fcsv) {
      std::fclose(fcsv);
      std::printf("逐帧结果已存 %s\n", csv_path.c_str());
    }

    std::printf("\n处理完成: %d 帧，平均 %.1f ms/帧（检测 %.1f + 分类 %.1f）\n", idx,
                idx > 0 ? ms_total / idx : 0.0, idx > 0 ? ms_det / idx : 0.0,
                idx > 0 ? ms_cls / idx : 0.0);
    std::printf("窗口内最终 PERCLOS %.1f%%（%d 帧）\n", info.perclos * 100, info.frames);
    std::printf("单帧状态分布: %s %d  %s %d  %s %d\n", dms::CLASS_NAMES[0], state_count[0],
                dms::CLASS_NAMES[1], state_count[1], dms::CLASS_NAMES[2], state_count[2]);
    if (no_face_frames) {
      std::printf("未检测到人脸 %d 帧（%.1f%%），这些帧不参与统计\n", no_face_frames,
                  100.0 * no_face_frames / std::max(1, idx));
    }
    std::printf("报警帧数 %d（%.1f%%）\n", alarm_frames,
                100.0 * alarm_frames / std::max(1, idx));
    if (first_alarm_sec >= 0) std::printf("首次报警在 %.1f 秒\n", first_alarm_sec);
    if (!out_video.empty()) std::printf("视频已存 %s\n", out_video.c_str());
  } catch (const std::exception& e) {
    std::printf("[异常] %s\n", e.what());
    return 1;
  }
  return 0;
}

