// rga_ab — RGA 预处理与 OpenCV CPU 预处理的 A/B 计时（1080p 输入）
//
// 量主链路里最贵的预处理动作（输入 rec 是摄像头实拍 1280×720）：
//   A) YuNet letterbox 1920×1080 → 640×640 画布（缩到 640×360 贴左上，其余补 0）——1080p 摄像头口径
//   C) YuNet letterbox 原视频分辨率 → 640×640 画布——当前摄像头口径
//   B) WHENet 裁脸：400×400 人脸框 → 224×224 RGB（resize + BGR→RGB）
// CPU 版本照抄 face_detector.cpp / head_pose_whenet.cpp 的写法；RGA 版本走 librga im2d。
// 每一路同时核对输出像素差（CPU 结果 vs RGA 结果），最后打印 mean / p50 / p95 / p99。
//
// 板端编一次（librga 的 include 与 librga.so 放到 third_party/rga 下，不入库）：
//   g++ -O2 -std=c++17 tools/rga_ab.cpp -I third_party/rga/include \
//       -L third_party/rga/lib -Wl,-rpath,$PWD/third_party/rga/lib -lrga \
//       $(pkg-config --cflags --libs opencv4) -o build/rga_ab
// 跑：
//   ./build/rga_ab data/videos/rec_20261208_123420.mp4

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "im2d.h"
#include "rga.h"

namespace {

using Clock = std::chrono::steady_clock;

double ms_between(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

struct Stat {
  std::vector<double> v;
  double mean() const {
    double s = 0;
    for (double x : v) s += x;
    return v.empty() ? 0 : s / v.size();
  }
  double pct(double p) const {
    if (v.empty()) return 0;
    std::vector<double> s = v;
    std::sort(s.begin(), s.end());
    const double pos = p * (s.size() - 1);
    const size_t i = static_cast<size_t>(pos);
    const double f = pos - i;
    return (i + 1 < s.size()) ? s[i] * (1 - f) + s[i + 1] * f : s[i];
  }
};

// 两幅同尺寸 8UC3 图的像素平均绝对差 / 最大差（0–255）
void pixel_diff(const cv::Mat& a, const cv::Mat& b, double& mean_abs, int& max_abs) {
  cv::Mat d;
  cv::absdiff(a, b, d);
  mean_abs = cv::mean(d)[0] + cv::mean(d)[1] + cv::mean(d)[2];
  mean_abs /= 3.0;
  double mn = 0, mx = 0;
  cv::minMaxLoc(d.reshape(1), &mn, &mx);
  max_abs = static_cast<int>(mx);
}

void report(const char* title, const Stat& cpu, const Stat& rga, double mean_abs, int max_abs,
            int n_diff) {
  std::printf("\n[%s]\n", title);
  std::printf("  CPU OpenCV   : mean %6.2f  p50 %6.2f  p95 %6.2f  p99 %6.2f ms  (n=%zu)\n",
              cpu.mean(), cpu.pct(0.5), cpu.pct(0.95), cpu.pct(0.99), cpu.v.size());
  std::printf("  RGA im2d     : mean %6.2f  p50 %6.2f  p95 %6.2f  p99 %6.2f ms  (n=%zu)\n",
              rga.mean(), rga.pct(0.5), rga.pct(0.95), rga.pct(0.99), rga.v.size());
  std::printf("  像素差        : mean %.2f / max %d（0–255，含插值差异；核对 %d 帧）\n", mean_abs,
              max_abs, n_diff);
}

}  // namespace

int main(int argc, char** argv) {
  std::string video = "data/videos/rec_20261208_123420.mp4";
  int want_frames = 300;
  int warmup = 20;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--frames" && i + 1 < argc) {
      want_frames = std::atoi(argv[++i]);
    } else if (!a.empty() && a[0] != '-') {
      video = a;
    }
  }

  cv::VideoCapture cap(video);
  if (!cap.isOpened()) {
    std::printf("[错误] 打不开视频: %s\n", video.c_str());
    return 1;
  }

  // 1080p 假想输入：把源帧放大到 1920×1080（不计时，只是为了得到 1080p 的像素量）
  const int W = 1920, H = 1080;
  cv::Mat big;
  Stat cpu_a, rga_a, cpu_b, rga_b, cpu_c, rga_c;
  double diff_a = 0, diff_c = 0;
  int maxdiff_a = 0, maxdiff_c = 0;
  double diff_b = 0;
  int maxdiff_b = 0;
  int n_diff_a = 0, n_diff_b = 0, n_diff_c = 0;

  // RGA 目标缓冲：letterbox 画布（BGR888 640×640）、裁脸输出（RGB888 224×224）
  std::vector<unsigned char> canvas_rga(640 * 640 * 3);
  std::vector<unsigned char> face_rga(224 * 224 * 3);
  std::vector<unsigned char> canvas_rga_c(640 * 640 * 3);
  cv::Mat canvas_cpu_c(640, 640, CV_8UC3, cv::Scalar(0, 0, 0));   // 对应 face_detector 的复用画布

  int n = 0;
  for (int fi = 0; fi < want_frames + warmup; ++fi) {
    cv::Mat src;
    if (!cap.read(src) || src.empty()) break;
    cv::resize(src, big, cv::Size(W, H), 0, 0, cv::INTER_LINEAR);   // 准备 1080p 输入，不计时

    // ---------------- 测试 A：YuNet letterbox ----------------
    cv::Mat canvas_cpu, resized;
    const auto a0 = Clock::now();
    canvas_cpu = cv::Mat(640, 640, CV_8UC3, cv::Scalar(0, 0, 0));
    cv::resize(big, resized, cv::Size(640, 360), 0, 0, cv::INTER_AREA);
    resized.copyTo(canvas_cpu(cv::Rect(0, 0, 640, 360)));
    const auto a1 = Clock::now();

    const auto a2 = Clock::now();
    std::memset(canvas_rga.data(), 0, canvas_rga.size());
    rga_buffer_t s_a = wrapbuffer_virtualaddr(big.data, W, H, RK_FORMAT_BGR_888);
    rga_buffer_t d_a = wrapbuffer_virtualaddr(canvas_rga.data(), 640, 640, RK_FORMAT_BGR_888);
    im_rect drect_a = {0, 0, 640, 360};
    const IM_STATUS st_a = improcess(s_a, d_a, {}, {}, drect_a, {}, IM_SYNC);
    const auto a3 = Clock::now();
    if (st_a != IM_STATUS_SUCCESS && fi == 0) {
      std::printf("[错误] RGA letterbox 失败: %s\n", imStrError(st_a));
    }

    // ---------------- 测试 B：WHENet 裁脸 → 224×224 RGB ----------------
    // 取画面中间偏上的 400×400 区域（模拟人脸框），两条路径同一个起点
    const int bw = 400, bh = 400;
    const cv::Rect roi((W - bw) / 2, (H - bh) / 2 - 80, bw, bh);
    cv::Mat crop = big(roi);   // 不复制，只改 ROI（和 head_pose_whenet 的输入一致）

    cv::Mat tmp, rgb_cpu;
    const auto b0 = Clock::now();
    cv::resize(crop, tmp, cv::Size(224, 224), 0, 0, cv::INTER_LINEAR);
    cv::cvtColor(tmp, rgb_cpu, cv::COLOR_BGR2RGB);
    const auto b1 = Clock::now();

    const auto b2 = Clock::now();
    // 踩坑：ROI 步长 wrap 在这块板子上输出会错位（wstride 按文档传像素数 1920，结果实际按
    // 字节解，画面整体偏一个通道）。可靠写法是整帧 wrap，再用 src_rect 让 RGA 自己裁 ROI。
    rga_buffer_t s_b = wrapbuffer_virtualaddr(big.data, W, H, RK_FORMAT_BGR_888);
    rga_buffer_t d_b = wrapbuffer_virtualaddr(face_rga.data(), 224, 224, RK_FORMAT_RGB_888);
    im_rect srect_b = {roi.x, roi.y, bw, bh};
    im_rect drect_b = {0, 0, 224, 224};
    const IM_STATUS st_b = improcess(s_b, d_b, {}, srect_b, drect_b, {}, IM_SYNC);
    const auto b3 = Clock::now();
    if (st_b != IM_STATUS_SUCCESS && fi == 0) {
      std::printf("[错误] RGA 裁脸失败: %s\n", imStrError(st_b));
    }

    // ---------------- 测试 C：真实口径 letterbox（720×1280 → 360×640 贴左上） ----------------
    const double ratio_c = 640.0 / std::max(src.cols, src.rows);
    const int nw_c = static_cast<int>(src.cols * ratio_c);
    const int nh_c = static_cast<int>(src.rows * ratio_c);
    const auto c0 = Clock::now();
    if (nh_c < 640) canvas_cpu_c(cv::Rect(0, nh_c, 640, 640 - nh_c)).setTo(0);
    if (nw_c < 640) canvas_cpu_c(cv::Rect(nw_c, 0, 640 - nw_c, nh_c)).setTo(0);
    {
      cv::Mat resized;
      cv::resize(src, resized, cv::Size(nw_c, nh_c), 0, 0, cv::INTER_AREA);
      resized.copyTo(canvas_cpu_c(cv::Rect(0, 0, nw_c, nh_c)));
    }
    const auto c1 = Clock::now();

    const auto c2 = Clock::now();
    std::memset(canvas_rga_c.data(), 0, canvas_rga_c.size());
    rga_buffer_t s_c = wrapbuffer_virtualaddr(src.data, src.cols, src.rows, RK_FORMAT_BGR_888);
    rga_buffer_t d_c = wrapbuffer_virtualaddr(canvas_rga_c.data(), 640, 640, RK_FORMAT_BGR_888);
    im_rect drect_c = {0, 0, nw_c, nh_c};
    const IM_STATUS st_c = improcess(s_c, d_c, {}, {}, drect_c, {}, IM_SYNC);
    const auto c3 = Clock::now();
    if (st_c != IM_STATUS_SUCCESS && fi == 0) {
      std::printf("[错误] RGA letterbox(720p) 失败: %s\n", imStrError(st_c));
    }

    if (fi >= warmup) {
      cpu_a.v.push_back(ms_between(a0, a1));
      rga_a.v.push_back(ms_between(a2, a3));
      cpu_b.v.push_back(ms_between(b0, b1));
      rga_b.v.push_back(ms_between(b2, b3));
      cpu_c.v.push_back(ms_between(c0, c1));
      rga_c.v.push_back(ms_between(c2, c3));

      if (st_a == IM_STATUS_SUCCESS) {
        cv::Mat rga_view(640, 640, CV_8UC3, canvas_rga.data());
        double m = 0;
        int mx = 0;
        pixel_diff(canvas_cpu, rga_view, m, mx);
        diff_a += m;
        maxdiff_a = std::max(maxdiff_a, mx);
        ++n_diff_a;
      }
      if (st_b == IM_STATUS_SUCCESS) {
        cv::Mat rga_view(224, 224, CV_8UC3, face_rga.data());
        double m = 0;
        int mx = 0;
        pixel_diff(rgb_cpu, rga_view, m, mx);
        diff_b += m;
        maxdiff_b = std::max(maxdiff_b, mx);
        ++n_diff_b;
      }
      if (st_c == IM_STATUS_SUCCESS) {
        cv::Mat rga_view(640, 640, CV_8UC3, canvas_rga_c.data());
        double m = 0;
        int mx = 0;
        pixel_diff(canvas_cpu_c, rga_view, m, mx);
        diff_c += m;
        maxdiff_c = std::max(maxdiff_c, mx);
        ++n_diff_c;
      }
      ++n;
    }
  }

  std::printf("== RGA 预处理 A/B（%s；A/B 先放大到 1920×1080，C 用原始分辨率） ==\n", video.c_str());
  std::printf("统计 %d 帧（热身 %d 帧不计），RGA 为同步调用（IM_SYNC，含等待）\n", n, warmup);
  report("A) YuNet letterbox 1920×1080 → 640×640 画布（BGR）", cpu_a, rga_a,
         n_diff_a ? diff_a / n_diff_a : 0.0, maxdiff_a, n_diff_a);
  report("B) WHENet 裁脸 400×400 → 224×224 RGB（resize + BGR→RGB）", cpu_b, rga_b,
         n_diff_b ? diff_b / n_diff_b : 0.0, maxdiff_b, n_diff_b);
  report("C) YuNet letterbox 原始分辨率 → 640×640 画布（BGR）", cpu_c, rga_c,
         n_diff_c ? diff_c / n_diff_c : 0.0, maxdiff_c, n_diff_c);

  // 异步流水对照：同一组操作每批连续提交 IM_ASYNC，最后 imsync(-1) 统一等待。
  // 计时从第一帧提交到 imsync 返回，均摊到每帧；源帧准备不计时。
  for (char group : {'A', 'B', 'C'}) {
    constexpr int kBatch = 2;
    cv::VideoCapture cap2(video);
    if (!cap2.isOpened()) break;
    const int bw = 400, bh = 400;
    const cv::Rect roi((W - bw) / 2, (H - bh) / 2 - 80, bw, bh);
    const int out_pixels = (group == 'B') ? 224 * 224 : 640 * 640;
    std::vector<std::vector<unsigned char>> outs(kBatch);
    for (auto& o : outs) o.assign(out_pixels * 3, 0);

    int frames_done = 0, counted = 0, errors = 0;
    double total_ms = 0;
    bool have_diff = false;
    double async_diff = 0;
    int async_maxdiff = 0;
    while (frames_done < want_frames + warmup) {
      std::vector<cv::Mat> srcs;
      bool eof = false;
      for (int j = 0; j < kBatch; ++j) {
        cv::Mat src;
        if (!cap2.read(src) || src.empty()) { eof = true; break; }
        if (group == 'A' || group == 'B') {
          cv::Mat big;
          cv::resize(src, big, cv::Size(W, H), 0, 0, cv::INTER_LINEAR);
          srcs.push_back(big);
        } else {
          srcs.push_back(src);
        }
      }
      if (srcs.empty()) break;
      const int nb = static_cast<int>(srcs.size());
      const bool is_counted = frames_done >= warmup;
      int fds[kBatch];
      for (int j = 0; j < kBatch; ++j) fds[j] = -1;
      const auto t0 = Clock::now();
      for (int j = 0; j < nb; ++j) {
        rga_buffer_t s, d;
        im_rect srect{}, drect{};
        if (group == 'A') {
          std::memset(outs[j].data(), 0, outs[j].size());
          s = wrapbuffer_virtualaddr(srcs[j].data, W, H, RK_FORMAT_BGR_888);
          d = wrapbuffer_virtualaddr(outs[j].data(), 640, 640, RK_FORMAT_BGR_888);
          drect = {0, 0, 640, 360};
        } else if (group == 'B') {
          s = wrapbuffer_virtualaddr(srcs[j].data, W, H, RK_FORMAT_BGR_888);
          d = wrapbuffer_virtualaddr(outs[j].data(), 224, 224, RK_FORMAT_RGB_888);
          srect = {roi.x, roi.y, bw, bh};
          drect = {0, 0, 224, 224};
        } else {
          std::memset(outs[j].data(), 0, outs[j].size());
          s = wrapbuffer_virtualaddr(srcs[j].data, srcs[j].cols, srcs[j].rows, RK_FORMAT_BGR_888);
          d = wrapbuffer_virtualaddr(outs[j].data(), 640, 640, RK_FORMAT_BGR_888);
          const double ratio = 640.0 / std::max(srcs[j].cols, srcs[j].rows);
          drect = {0, 0, static_cast<int>(srcs[j].cols * ratio),
                   static_cast<int>(srcs[j].rows * ratio)};
        }
        const IM_STATUS st = improcessOpt(s, d, {}, srect, drect, {}, -1, &fds[j], nullptr, IM_ASYNC);
        if (st != IM_STATUS_SUCCESS) ++errors;
      }
      for (int j = 0; j < nb; ++j) {
        if (fds[j] < 0) continue;
        const IM_STATUS sy = imsync(fds[j]);
        if (sy != IM_STATUS_SUCCESS) ++errors;
      }
      const auto t1 = Clock::now();
      if (is_counted) {
        total_ms += ms_between(t0, t1);
        counted += nb;
      }
      // 第一批统计帧做完后，用同帧 CPU 结果核对一次异步输出
      if (is_counted && !have_diff && !srcs.empty()) {
        cv::Mat ref;
        if (group == 'A') {
          ref = cv::Mat(640, 640, CV_8UC3, cv::Scalar(0, 0, 0));
          cv::Mat resized;
          cv::resize(srcs[0], resized, cv::Size(640, 360), 0, 0, cv::INTER_AREA);
          resized.copyTo(ref(cv::Rect(0, 0, 640, 360)));
        } else if (group == 'B') {
          cv::Mat tmp;
          cv::resize(srcs[0](roi), tmp, cv::Size(224, 224), 0, 0, cv::INTER_LINEAR);
          cv::cvtColor(tmp, ref, cv::COLOR_BGR2RGB);
        } else {
          ref = cv::Mat(640, 640, CV_8UC3, cv::Scalar(0, 0, 0));
          cv::Mat resized;
          cv::resize(srcs[0], resized, cv::Size(640, 360), 0, 0, cv::INTER_AREA);
          resized.copyTo(ref(cv::Rect(0, 0, 640, 360)));
        }
        const int rw = ref.cols, rh = ref.rows;
        cv::Mat view(rh, rw, CV_8UC3, outs[0].data());
        pixel_diff(ref, view, async_diff, async_maxdiff);
        have_diff = true;
      }
      frames_done += nb;
      if (eof) break;
    }
    std::printf("[%c async] 每批 %d 帧提交后 imsync，统计 %d 帧，均摊 %.2f ms/帧，像素差 %.2f / %d，错误 %d\n",
                group, kBatch, counted, counted ? total_ms / counted : 0.0,
                have_diff ? async_diff : 0.0, async_maxdiff, errors);
  }
  if (n_diff_a == 0 || n_diff_b == 0 || n_diff_c == 0) {
    std::printf("\n[警告] 有测试的 RGA 调用失败，对应耗时没有参考意义\n");
  }
  return 0;
}