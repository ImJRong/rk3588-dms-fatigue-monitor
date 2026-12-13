// dms_geo — 板端主程序（几何判据）
//
// 职责：采集或读入视频，完成人脸检测、关键点、疲劳判定、画面绘制与结果输出。
// 链路：YuNet → 2d106det → EAR / MAR / 头姿 → 规则分级 L0~L3
//
// 用法：
//   ./build/dms_geo <视频路径> [输出 mp4] [fps]
//   ./build/dms_geo 0                          实时，读 /dev/video0，需先校准
//
// 输入：models/face_detection_yunet_2023mar.rknn
//       models/2d106det.rknn
//       configs/dms.conf（可选，缺失时使用内置默认值，与发布配置一致）
// 输出：mp4（左上角状态面板）、逐帧 CSV、等级上升时的截图 outputs/events/
// 控制：TCP 5001，单行文本协议 calib / reset / status
//
// 判据推导见 docs/geometric_rules.md。

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <map>
#include <memory>
#include <cstring>
#include <unistd.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "face_detector.hpp"
#include "face_landmark.hpp"
#include "geo_judge.hpp"

namespace {

const char* kModelFace = "models/face_detection_yunet_2023mar.rknn";
const char* kModelLandmark = "models/2d106det.rknn";
const char* kConfigPath = "configs/dms.conf";

// 从 configs/dms.conf 读取判定阈值；文件不存在时保留默认值，不报错。
//
// 格式：每行 "key = value"，# 之后为注释。
void load_params(const char* path, dms::JudgeParams& p, bool& loaded) {
  loaded = false;
  std::ifstream ifs(path);
  if (!ifs.is_open()) return;

  // 建一张 key → 目标地址 的表，循环里按名字找，避免一长串 if-else
  struct Item { const char* k; float* dst; };
  const Item items[] = {
      {"ear_close_ratio", &p.ear_close_ratio},
      {"ear_open_ratio", &p.ear_open_ratio},
      {"ear_min", &p.ear_min},
      {"ear_max", &p.ear_max},
      {"mar_thr", &p.mar_thr},
      {"mar_min_sec", &p.mar_min_sec},
      {"microsleep_sec", &p.microsleep_sec},
      {"level2_sec", &p.level2_sec},
      {"level3_sec", &p.level3_sec},
      {"perclos_warn", &p.perclos_warn},
      {"perclos_alarm", &p.perclos_alarm},
      {"perclos_warn_hold_sec", &p.perclos_warn_hold_sec},
      {"perclos_alarm_hold_sec", &p.perclos_alarm_hold_sec},
      {"window_sec", &p.window_sec},
      {"blink_window_sec", &p.blink_window_sec},
      {"blink_min_sec", &p.blink_min_sec},
      {"blink_max_sec", &p.blink_max_sec},
      {"close_min_sec", &p.close_min_sec},
      {"yaw_max", &p.yaw_max},
      {"pitch_max", &p.pitch_max},
      {"hold_l1_sec", &p.hold_sec[1]},
      {"hold_l2_sec", &p.hold_sec[2]},
      {"hold_l3_sec", &p.hold_sec[3]},
  };

  std::string line;
  int applied = 0;
  while (std::getline(ifs, line)) {
    const auto hash = line.find('#');
    if (hash != std::string::npos) line.resize(hash);
    const auto eq = line.find('=');
    if (eq == std::string::npos) continue;
    std::string key = line.substr(0, eq);
    std::string val = line.substr(eq + 1);
    // 去掉首尾空白
    auto trim = [](std::string& s) {
      const char* ws = " \t\r\n";
      s.erase(0, s.find_first_not_of(ws) == std::string::npos ? s.size()
                                                              : s.find_first_not_of(ws));
      s.erase(s.find_last_not_of(ws) == std::string::npos ? 0
                                                          : s.find_last_not_of(ws) + 1);
    };
    trim(key);
    trim(val);
    if (key.empty() || val.empty()) continue;
    for (const auto& it : items) {
      if (key == it.k) {
        *it.dst = static_cast<float>(std::atof(val.c_str()));
        ++applied;
        break;
      }
    }
  }
  loaded = applied > 0;
}

// 面板状态去抖。
//
// 直接显示每帧判定会使文字在阈值附近逐帧跳变（ALERT / CLOSED 交替），
// 内部 PERCLOS 与连续闭眼时长不受影响，问题仅存在于显示层。
//
// 两条规则，均不修改内部统计：
//   1) 最短驻留：状态切换后至少显示 kDwellSec 秒
//   2) 严重度优先：更严重的状态（闭眼、哈欠）可立即覆盖较轻状态，
//      反方向须走完驻留时间
class DisplayFilter {
 public:
  // 返回这一帧应该显示的状态
  int update(int raw, float t_sec) {
    if (cur_ < 0) {          // 首帧直接接受
      cur_ = raw;
      since_ = t_sec;
      return cur_;
    }
    if (raw == cur_) return cur_;

    const float elapsed = t_sec - since_;
    const bool more_severe = severity(raw) > severity(cur_);
    if (more_severe || elapsed >= kDwellSec) {
      cur_ = raw;
      since_ = t_sec;
    }
    return cur_;
  }

 private:
  // 数字越大越"需要被看到"
  static int severity(int s) {
    switch (s) {
      case dms::GEO_CLOSED: return 3;
      case dms::GEO_YAWN: return 2;
      case dms::GEO_INVALID: return 1;
      default: return 0;     // ALERT
    }
  }
  static constexpr float kDwellSec = 0.25f;   // 约 6 帧 @24fps
  int cur_ = -1;
  float since_ = 0.f;
};

// 面板配色：按瞬时状态区分
cv::Scalar state_color(int state) {
  switch (state) {
    case dms::GEO_ALERT: return cv::Scalar(120, 220, 120);   // 绿
    case dms::GEO_CLOSED: return cv::Scalar(60, 170, 245);   // 橙
    case dms::GEO_YAWN: return cv::Scalar(60, 60, 235);      // 红
    case dms::GEO_CALIB: return cv::Scalar(200, 200, 120);   // 青
    default: return cv::Scalar(150, 150, 150);               // 灰
  }
}

const char* state_name(int state) {
  switch (state) {
    case dms::GEO_ALERT: return "ALERT";
    case dms::GEO_CLOSED: return "CLOSED";
    case dms::GEO_YAWN: return "YAWN";
    case dms::GEO_CALIB: return "CALIB";
    default: return "INVALID";
  }
}

cv::Scalar level_color(int level) {
  switch (level) {
    case 3: return cv::Scalar(60, 60, 235);
    case 2: return cv::Scalar(60, 170, 245);
    case 1: return cv::Scalar(60, 200, 240);
    default: return cv::Scalar(110, 210, 110);
  }
}

// 顶部数据栏：把原左上角面板的全部内容横向铺开，占满宽度、高度固定 96 px。
// 布局为三行，与画面完全分离，不遮挡人脸。
constexpr int kBarH = 96;

void draw_status_bar(cv::Mat& bar, const dms::FrameVerdict& v, bool has_face, float ear_base,
                     float mar_thr, const std::string& note) {
  bar.setTo(cv::Scalar(26, 26, 26));
  const double sc = bar.cols / 480.0;
  const int pad = static_cast<int>(12 * sc);
  const double fs_mid = 0.42 * sc;
  const double fs_big = 0.52 * sc;

  // ---- 第一行：报警灯 + 瞬时状态 + EAR/MAR，右侧等级 ----
  {
    const int r = std::max(5, static_cast<int>(7 * sc));
    const int cy = static_cast<int>(22 * sc);
    cv::circle(bar, cv::Point(pad + r, cy), r, level_color(v.level), -1);
    cv::circle(bar, cv::Point(pad + r, cy), r, cv::Scalar(240, 240, 240), 1);

    char buf[128];
    int x = pad + 2 * r + static_cast<int>(8 * sc);
    if (!has_face) {
      std::snprintf(buf, sizeof(buf), "NO FACE");
      cv::putText(bar, buf, cv::Point(x, cy + static_cast<int>(7 * sc)),
                  cv::FONT_HERSHEY_SIMPLEX, fs_big, cv::Scalar(150, 150, 150), 1,
                  cv::LINE_AA);
    } else {
      std::snprintf(buf, sizeof(buf), "%s   EAR %.2f   MAR %.2f%s", state_name(v.state),
                    v.ear, v.mar, v.mar > mar_thr ? " !" : "");
      cv::putText(bar, buf, cv::Point(x, cy + static_cast<int>(7 * sc)),
                  cv::FONT_HERSHEY_SIMPLEX, fs_big, state_color(v.state), 1, cv::LINE_AA);
    }

    const char* lvl = v.level >= 3   ? "L3 STOP"
                      : v.level == 2 ? "L2 REST"
                      : v.level == 1 ? "L1 TIRED"
                                     : "L0 OK";
    int base = 0;
    const cv::Size ts = cv::getTextSize(lvl, cv::FONT_HERSHEY_SIMPLEX, fs_big, 1, &base);
    cv::putText(bar, lvl, cv::Point(bar.cols - ts.width - pad, cy + static_cast<int>(7 * sc)),
                cv::FONT_HERSHEY_SIMPLEX, fs_big, level_color(v.level), 1, cv::LINE_AA);
  }

  // ---- 第二行：PERCLOS 进度条 + 百分比 + 闭眼/哈欠/眨眼 ----
  {
    const int y = static_cast<int>(56 * sc);
    const int bar_h = std::max(8, static_cast<int>(12 * sc));
    const int bar_w = static_cast<int>(120 * sc);
    cv::putText(bar, "PERCLOS", cv::Point(pad, y - static_cast<int>(3 * sc)),
                cv::FONT_HERSHEY_SIMPLEX, fs_mid, cv::Scalar(200, 200, 200), 1, cv::LINE_AA);
    const int bx = pad + static_cast<int>(64 * sc);
    const int by = y - bar_h;
    cv::rectangle(bar, cv::Rect(bx, by, bar_w, bar_h), cv::Scalar(90, 90, 90), 1);
    const double p = std::min(1.0, static_cast<double>(v.perclos));
    if (p > 0.0) {
      cv::rectangle(bar, cv::Rect(bx, by, static_cast<int>(bar_w * p), bar_h),
                    level_color(v.level), -1);
    }
    char buf[128];
    std::snprintf(buf, sizeof(buf), "%.0f%%", p * 100.0);
    cv::putText(bar, buf, cv::Point(bx + bar_w + static_cast<int>(6 * sc), y),
                cv::FONT_HERSHEY_SIMPLEX, fs_mid, cv::Scalar(230, 230, 230), 1, cv::LINE_AA);

    // 右对齐，避免在窄画面上被裁掉尾部
    std::snprintf(buf, sizeof(buf), "closed %.1fs  yawn %d  blink %.0f/m",
                  v.closed_sec, v.yawn_count, v.blink_per_min);
    int b2 = 0;
    const cv::Size t2 = cv::getTextSize(buf, cv::FONT_HERSHEY_SIMPLEX, fs_mid, 1, &b2);
    cv::putText(bar, buf, cv::Point(bar.cols - t2.width - pad, y),
                cv::FONT_HERSHEY_SIMPLEX, fs_mid, cv::Scalar(215, 215, 215), 1, cv::LINE_AA);
  }

  // ---- 第三行：结论 + 排查信息 ----
  {
    const int y = static_cast<int>(86 * sc);
    cv::putText(bar, v.conclusion, cv::Point(pad, y), cv::FONT_HERSHEY_SIMPLEX,
                fs_big, level_color(v.level), 2, cv::LINE_AA);

    char buf[128];
    std::snprintf(buf, sizeof(buf), "pitch %.0f  yaw %.0f  base %.2f%s", v.pitch, v.yaw,
                  ear_base, v.window_full ? "" : "   warm-up");
    int base = 0;
    const cv::Size ts = cv::getTextSize(buf, cv::FONT_HERSHEY_SIMPLEX, fs_mid * 0.92, 1, &base);
    cv::putText(bar, buf, cv::Point(bar.cols - ts.width - pad, y), cv::FONT_HERSHEY_SIMPLEX,
                fs_mid * 0.92, cv::Scalar(170, 170, 170), 1, cv::LINE_AA);

    if (!note.empty()) {
      cv::putText(bar, note, cv::Point(pad + static_cast<int>(200 * sc), y),
                  cv::FONT_HERSHEY_SIMPLEX, fs_mid * 0.95, cv::Scalar(90, 230, 90), 1,
                  cv::LINE_AA);
    }
  }
}

// 左上角面板。尺寸随画面宽度收缩，窄画面也能完整显示。
void draw_panel(cv::Mat& vis, const dms::FrameVerdict& v, bool has_face, float ear_base,
                float mar_thr, const std::string& note) {
  const int w = vis.cols;
  const int panel_w = std::min(w, 360);
  const double sc = panel_w / 360.0;
  const int panel_h = static_cast<int>(176 * std::max(sc, 0.65));

  cv::Mat overlay = vis.clone();
  cv::rectangle(overlay, cv::Rect(0, 0, panel_w, panel_h), cv::Scalar(20, 20, 20), -1);
  cv::addWeighted(overlay, 0.62, vis, 0.38, 0, vis);

  const double fs_big = std::max(0.45, 0.62 * sc);
  const double fs_mid = std::max(0.35, 0.46 * sc);
  const int pad = static_cast<int>(10 * sc);
  int y = static_cast<int>(28 * std::max(sc, 0.72));

  // 第一行：瞬时状态 + 两个测量值
  {
    char buf[96];
    if (!has_face) {
      std::snprintf(buf, sizeof(buf), "NO FACE");
      cv::putText(vis, buf, cv::Point(pad, y), cv::FONT_HERSHEY_SIMPLEX, fs_big,
                  cv::Scalar(150, 150, 150), 2, cv::LINE_AA);
    } else {
      std::snprintf(buf, sizeof(buf), "%s  EAR %.2f  MAR %.2f%s", state_name(v.state),
                    v.ear, v.mar, v.mar > mar_thr ? "!" : "");
      cv::putText(vis, buf, cv::Point(pad, y), cv::FONT_HERSHEY_SIMPLEX, fs_big,
                  state_color(v.state), 2, cv::LINE_AA);
    }
  }

  // 第二行：PERCLOS 进度条
  y += static_cast<int>(32 * std::max(sc, 0.72));
  cv::putText(vis, "PERCLOS", cv::Point(pad, y), cv::FONT_HERSHEY_SIMPLEX, fs_mid,
              cv::Scalar(220, 220, 220), 1, cv::LINE_AA);
  const int bar_x = static_cast<int>(88 * sc);
  const int bar_w = std::max(40, panel_w - bar_x - static_cast<int>(52 * sc));
  const int bar_h = std::max(8, static_cast<int>(13 * sc));
  const int bar_y = y - bar_h;
  cv::rectangle(vis, cv::Rect(bar_x, bar_y, bar_w, bar_h), cv::Scalar(90, 90, 90), 1);
  const double p = std::min(1.0, static_cast<double>(v.perclos));
  if (p > 0.0) {
    cv::rectangle(vis, cv::Rect(bar_x, bar_y, static_cast<int>(bar_w * p), bar_h),
                  level_color(v.level), -1);
  }
  {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%.0f%%", p * 100);
    cv::putText(vis, buf, cv::Point(bar_x + bar_w + 5, y), cv::FONT_HERSHEY_SIMPLEX, fs_mid,
                cv::Scalar(230, 230, 230), 1, cv::LINE_AA);
  }

  // 第三行：报警灯 + 等级 + 闭眼时长 + 哈欠次数 + 眨眼频率
  y += static_cast<int>(30 * std::max(sc, 0.72));
  const int r = std::max(6, static_cast<int>(9 * sc));
  cv::circle(vis, cv::Point(pad + r, y - r / 2), r, level_color(v.level), -1);
  cv::circle(vis, cv::Point(pad + r, y - r / 2), r, cv::Scalar(240, 240, 240), 1);
  {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "L%d  closed %.1fs  yawn %d  blink %.0f/m", v.level,
                  v.closed_sec, v.yawn_count, v.blink_per_min);
    cv::putText(vis, buf, cv::Point(pad + 2 * r + 8, y), cv::FONT_HERSHEY_SIMPLEX, fs_mid,
                cv::Scalar(235, 235, 235), 1, cv::LINE_AA);
  }

  // 第四行：头部角度与校准基线，便于排查
  y += static_cast<int>(26 * std::max(sc, 0.72));
  {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "pitch %.0f  yaw %.0f  base EAR %.2f", v.pitch, v.yaw,
                  ear_base);
    cv::putText(vis, buf, cv::Point(pad, y), cv::FONT_HERSHEY_SIMPLEX, fs_mid * 0.92,
                cv::Scalar(185, 185, 185), 1, cv::LINE_AA);
  }

  // 结论
  y += static_cast<int>(30 * std::max(sc, 0.72));
  cv::putText(vis, v.conclusion, cv::Point(pad, y), cv::FONT_HERSHEY_SIMPLEX,
              fs_big * 1.1, level_color(v.level), 2, cv::LINE_AA);

  if (!v.window_full) {
    cv::putText(vis, "warm-up", cv::Point(panel_w - static_cast<int>(72 * sc), panel_h - 8),
                cv::FONT_HERSHEY_SIMPLEX, fs_mid * 0.9, cv::Scalar(150, 150, 150), 1,
                cv::LINE_AA);
  }

  // 控制命令回执（校准结果等），几秒后自动消失
  if (!note.empty()) {
    cv::putText(vis, note, cv::Point(pad, panel_h - 8), cv::FONT_HERSHEY_SIMPLEX,
                fs_mid * 0.95, cv::Scalar(90, 230, 90), 1, cv::LINE_AA);
  }
}

}  // namespace

// 输入是摄像头还是文件：
//   纯数字 "0"       → 第 0 号摄像头（USB 免驱相机一般就是 0）
//   "/dev/videoN"    → 指定设备节点
//   其余             → 当视频文件处理
bool is_camera(const std::string& s) {
  if (s.rfind("/dev/video", 0) == 0) return true;
  if (s.empty()) return false;
  return s.find_first_not_of("0123456789") == std::string::npos;
}

// 采集线程：持续从摄像头取帧，仅保留最新一帧。
//
// 必要性：cap.read() 阻塞至下一帧到达（30 fps 约 33 ms）。与检测串行时总耗时为
// 等待 + 处理，实测 34.7 + 32 = 67 ms（15 fps）。拆开后等待与推理重叠，
// 吞吐只受较慢一侧限制（约 30 fps）。
class FrameGrabber {
 public:
  explicit FrameGrabber(cv::VideoCapture& cap) : cap_(cap) {}
  ~FrameGrabber() { stop(); }

  void start() {
    running_ = true;
    th_ = std::thread([this] {
      while (running_) {
        cv::Mat f;
        if (!cap_.read(f) || f.empty()) {
          std::this_thread::sleep_for(std::chrono::milliseconds(2));
          continue;
        }
        {
          std::lock_guard<std::mutex> lk(mu_);
          buf_ = f;            // 直接覆盖旧帧：实时场景宁可丢帧，也不要延迟堆积
          fresh_ = true;
          produced_.fetch_add(1);
        }
        cv_.notify_one();
      }
    });
  }

  void stop() {
    running_ = false;
    cv_.notify_all();
    if (th_.joinable()) th_.join();
  }

  // 阻塞等一张「还没被取走」的帧；返回 false 表示线程已停
  int produced() const { return produced_.load(); }

  bool get(cv::Mat& out) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [this] { return fresh_ || !running_; });
    if (!fresh_) return false;
    out = buf_;
    fresh_ = false;
    return true;
  }

 private:
  cv::VideoCapture& cap_;
  std::mutex mu_;
  std::condition_variable cv_;
  cv::Mat buf_;
  bool fresh_ = false;
  std::atomic<bool> running_{false};
  std::atomic<int> produced_{0};
  std::thread th_;
};

// 控制口：单行文本协议，一次连接处理一条命令。
//
//   echo calib  | nc <ip> 5001   ->  OK base=0.213 thr=0.128
//   echo reset  | nc <ip> 5001   ->  OK reset
//   echo status | nc <ip> 5001   ->  STATUS calib=1 base=0.213
//
// 命令的「执行」放在主循环里做（poll），服务线程只负责收发。
// 这样校准读到的帧缓存和判定用的完全同源，不会出现两份状态。
class CtrlServer {
 public:
  CtrlServer(int port, dms::GeoJudge& judge) : judge_(judge) {
    fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd_ < 0) return;
    int on = 1;
    ::setsockopt(fd_, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (::bind(fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
        ::listen(fd_, 4) != 0) {
      ::close(fd_);
      fd_ = -1;
      return;
    }
    th_ = std::thread([this] { loop(); });
  }

  ~CtrlServer() {
    stop_ = true;
    if (fd_ >= 0) {
      ::shutdown(fd_, SHUT_RDWR);
      ::close(fd_);
    }
    {
      // accept 与 recv 都会被上面关 fd 或这里 shutdown 打断，线程才能退出；
      // 只关监听 fd 不能唤醒阻塞在 recv 的线程。
      std::lock_guard<std::mutex> lk(mu_);
      if (cli_fd_ >= 0) ::shutdown(cli_fd_, SHUT_RDWR);
    }
    cv_.notify_all();
    if (th_.joinable()) th_.join();
  }

  bool ok() const { return fd_ >= 0; }

  // 最近一次命令的回执，用于在画面上提示（超过 keep 秒不再显示）
  const std::string& last_msg(float t_sec, float keep = 3.0f) const {
    static const std::string kEmpty;
    return (msg_t_ >= 0.f && t_sec - msg_t_ <= keep) ? msg_ : kEmpty;
  }

  // 主循环每帧调用一次：执行挂起的命令并回填结果
  void poll(float t_sec) {
    std::unique_lock<std::mutex> lk(mu_);
    if (!has_cmd_) return;
    has_cmd_ = false;
    const std::string cmd = cmd_;
    lk.unlock();

    std::string reply;
    if (cmd == "calib") {
      switch (judge_.calibrate_now()) {
        case dms::GeoJudge::CALIB_OK:
          reply = "OK base=" + std::to_string(judge_.ear_base()) +
                  " thr=" + std::to_string(judge_.ear_close_thr());
          break;
        case dms::GeoJudge::CALIB_NO_FACE: reply = "FAIL NO_FACE"; break;
        case dms::GeoJudge::CALIB_EYES_NOT_OPEN:
          reply = "FAIL EYES_NOT_OPEN p90=" + std::to_string(judge_.last_calib_p90());
          break;
        default:
          reply = "FAIL UNSTABLE p90=" + std::to_string(judge_.last_calib_p90());
          break;
      }
    } else if (cmd == "reset") {
      judge_.reset_calib();
      reply = "OK reset";
    } else if (cmd == "status") {
      reply = std::string("STATUS calib=") + (judge_.calibrated() ? "1" : "0") +
              " base=" + std::to_string(judge_.ear_base()) +
              " recent=" + std::to_string(judge_.recent_frames());
    } else {
      reply = "ERR unknown";
    }

    lk.lock();
    reply_ = reply;
    has_reply_ = true;
    msg_ = reply;
    msg_t_ = t_sec;
    lk.unlock();
    cv_.notify_all();
  }

 private:
  void loop() {
    while (!stop_) {
      pollfd pfd{fd_, POLLIN, 0};
      if (::poll(&pfd, 1, 200) <= 0) continue;   // 200 ms 一轮，退出时不必等 accept 返回
      const int cli = ::accept(fd_, nullptr, nullptr);
      if (cli < 0) continue;
      timeval tv{2, 0};                          // 客户端不说话时不永久占用线程
      ::setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
      {
        std::lock_guard<std::mutex> lk(mu_);
        cli_fd_ = cli;
      }
      char buf[64] = {0};
      const ssize_t n = ::recv(cli, buf, sizeof(buf) - 1, 0);
      std::string line = (n > 0) ? std::string(buf, static_cast<size_t>(n)) : std::string();
      while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();

      std::unique_lock<std::mutex> lk(mu_);
      cmd_ = line;
      has_cmd_ = true;
      has_reply_ = false;
      cv_.wait_for(lk, std::chrono::seconds(2), [this] { return has_reply_ || stop_; });
      const std::string out = has_reply_ ? reply_ : std::string("TIMEOUT");
      cli_fd_ = -1;
      lk.unlock();

      const std::string resp = out + "\n";
      const char* p = resp.c_str();
      size_t left = resp.size();
      while (left > 0) {
        const ssize_t w = ::send(cli, p, left, 0);
        if (w <= 0) break;                       // 对端断开：丢弃回执，不影响主循环
        p += w;
        left -= static_cast<size_t>(w);
      }
      ::close(cli);
    }
  }

  dms::GeoJudge& judge_;
  int fd_ = -1;
  int cli_fd_ = -1;          // 当前处理中的连接，析构时 shutdown 以便打断 recv
  std::thread th_;
  std::atomic<bool> stop_{false};
  std::mutex mu_;
  std::condition_variable cv_;
  std::string cmd_;
  std::string reply_;
  std::string msg_;
  float msg_t_ = -1.f;
  bool has_cmd_ = false;
  bool has_reply_ = false;
};

int dms_geo_main(int argc, char** argv) {
  if (argc < 2) {
    std::printf("用法: %s <视频|摄像头> [输出mp4| -] [fps] [时长秒]\n", argv[0]);
    std::printf("  文件 : ./build/dms_geo data/videos/test4.mp4 outputs/a.mp4\n");
    std::printf("  实时 : ./build/dms_geo 0                    一直跑，Ctrl+C 停\n");
    std::printf("         ./build/dms_geo 0 - 0 30            跑 30 秒自动结束（- 表示不存视频）\n");
    std::printf("         ./build/dms_geo 0 outputs/live.mp4  实时处理并录像\n");
    std::printf("  链路 : YuNet 检测 -> 2d106 关键点 -> EAR/MAR/头姿 -> 分级\n");
    return 1;
  }
  const std::string input = argv[1];
  // "-" 显式表示「不写视频」，让后面的 fps / 时长参数能占位
  const std::string out_video = (argc > 2 && std::strcmp(argv[2], "-") != 0) ? argv[2] : "";
  const double fps_arg = argc > 3 ? std::atof(argv[3]) : 0.0;
  const double max_sec = argc > 4 ? std::atof(argv[4]) : 0.0;   // 0 = 不限时

  const bool cam_mode = is_camera(input);

  // 管道模式：把「处理后的原始帧」写到标准输出，交给 ffmpeg 编码成 H.264 推流。
  // 做法：先把 stdout 的句柄存下来，再把 stdout 重定向到 stderr，
  // 这样原有的 printf 日志自动走 stderr，不会污染视频数据流。
  // 由环境变量开关，不影响命令行参数，文件模式行为完全不变。
  const bool pipe_mode = (std::getenv("DMS_PIPE") != nullptr);

  // ROI 输出：只把以人脸为中心的正方形区域送出，边长由 DMS_ROI 指定（0 表示关闭）。
  // 判定仍用整幅画面，改变的只是传输内容：
  //   1. 像素总量下降，同码率下人脸获得更高的比特分配，细节明显更清楚；
  //   2. 人脸在画面中的占比变大，观众看到的就是脸部特写。
  int roi_size = 0;
  if (const char* e = std::getenv("DMS_ROI")) roi_size = std::atoi(e);
  int vid_fd = -1;
  if (pipe_mode) {
    vid_fd = ::dup(STDOUT_FILENO);
    ::dup2(STDERR_FILENO, STDOUT_FILENO);
  }

  cv::VideoCapture cap;
  if (cam_mode) {
    int id = 0;
    if (input[0] == '/') {
      const auto pos = input.find_last_not_of("0123456789");
      id = std::atoi(input.substr(pos + 1).c_str());
    } else {
      id = std::atoi(input.c_str());
    }
    // 分辨率优先 640x480：检测耗时随分辨率线性涨，640 宽足够看清眼睑，
    // 再大只是让单帧耗时变长、掉帧更多。
    cap.open(id, cv::CAP_V4L2);
    if (cap.isOpened()) {
      // 优先要 YUYV 裸格式：MJPEG 每帧要在 CPU 上软解一次 JPEG，实测吃掉 34ms，
      // 比整条检测链路还贵；YUYV 由驱动直接给原始数据，OpenCV 只做一次轻量色彩转换。
      // 采集参数可用环境变量覆盖，便于对比不同分辨率下的帧率与精度：
      //   DMS_W / DMS_H  分辨率（默认 640x480）
      //   DMS_FMT        YUYV（默认，免解码）或 MJPG（高分辨率必须用它）
      // 1920x1080 下 YUYV 需要 124 MB/s，超出 USB2 带宽，只能用 MJPG。
      const char* env_w = std::getenv("DMS_W");
      const char* env_h = std::getenv("DMS_H");
      const char* env_fmt = std::getenv("DMS_FMT");
      const int cap_w = env_w ? std::atoi(env_w) : 640;
      const int cap_h = env_h ? std::atoi(env_h) : 480;
      const bool use_mjpg = (env_fmt && std::strcmp(env_fmt, "MJPG") == 0);
      cap.set(cv::CAP_PROP_FOURCC,
              cv::VideoWriter::fourcc(use_mjpg ? 'M' : 'Y', use_mjpg ? 'J' : 'U',
                                      use_mjpg ? 'P' : 'Y', use_mjpg ? 'G' : 'V'));
      cap.set(cv::CAP_PROP_FRAME_WIDTH, cap_w);
      cap.set(cv::CAP_PROP_FRAME_HEIGHT, cap_h);
      cap.set(cv::CAP_PROP_FPS, 30);
      // 驱动缓冲：帧数直接折算成采集延迟（每帧约 33 ms）。
    // 1 帧在部分 UVC 驱动上会退化成同步模式导致掉帧，可用 DMS_BUFS 覆盖后自行验证。
    const char* env_bufs = std::getenv("DMS_BUFS");
    cap.set(cv::CAP_PROP_BUFFERSIZE, env_bufs ? std::atoi(env_bufs) : 2);
    }
  } else {
    cap.open(input);
  }

  if (!cap.isOpened()) {
    std::printf("[错误] 打不开输入: %s\n", input.c_str());
    if (cam_mode) {
      std::printf("  检查：摄像头是否插好、ls /dev/video* 是否存在、当前用户是否在 video 组\n");
    }
    return 1;
  }

  const int W = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
  const int H = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
  const double fps = fps_arg > 0 ? fps_arg : cap.get(cv::CAP_PROP_FPS);
  const double fps_use = fps > 1.0 ? fps : (cam_mode ? 30.0 : 25.0);
  std::printf("输入 %s（%s）  %dx%d  %.1f fps%s\n", input.c_str(),
              cam_mode ? "摄像头" : "文件", W, H, fps_use,
              max_sec > 0 ? "，限时运行" : "");

  // 有没有图形界面：接了 HDMI 显示器才有 DISPLAY，SSH 登录时通常没有。
  // 有就顺便开预览窗口，没有就只走终端输出，互不影响。
  // 管道模式下必须关掉预览：这条路径是给推流用的，任何多余窗口都可能抛异常，
  // 一旦异常整个进程退出，下游 ffmpeg 就收到空输入。
  bool can_show = (!pipe_mode && std::getenv("DISPLAY") != nullptr);
  if (can_show) std::printf("检测到图形界面，开启实时预览（ESC 退出）\n");

  // 摄像头模式启动采集线程；文件模式保持顺序读，结果可复现
  std::unique_ptr<FrameGrabber> grabber;
  if (cam_mode) {
    grabber.reset(new FrameGrabber(cap));
    grabber->start();
  }

  try {
    // 判定阈值：先读配置，读不到就用内置默认值
    dms::JudgeParams params;
    bool cfg_loaded = false;
    load_params(kConfigPath, params, cfg_loaded);
    std::printf("阈值配置 %s%s\n", kConfigPath, cfg_loaded ? "（已加载）" : "（用默认值）");

    // 每个检测器实例独占一个 NPU 核：YuNet 单帧 15–19 ms 是整条链路的最大头，
    // 单核同一时刻只能跑一帧，开两路后检测吞吐翻倍，平均到每帧约减半。
    // 关键点绑到剩下的第三个核，检测与关键点也不会互相排队。
    const char* env_workers = std::getenv("DMS_DET_WORKERS");
    const int n_workers = env_workers ? std::max(1, std::min(2, std::atoi(env_workers))) : 2;
    const char* env_core_det = std::getenv("DMS_CORE_DET");
    const int core_det0 = env_core_det ? std::atoi(env_core_det) : 0;
    std::vector<std::unique_ptr<dms::FaceDetector>> detectors;
    for (int i = 0; i < n_workers; ++i) {
      detectors.emplace_back(new dms::FaceDetector(kModelFace));
      detectors.back()->set_core((core_det0 + i) % 3);
    }
    dms::FaceLandmark landmark(kModelLandmark);
    // 关键点默认用 2 号核：0/1 已被检测占满，挤在一起会互相等
    const char* env_core_lm = std::getenv("DMS_CORE_LM");
    landmark.set_core(env_core_lm ? std::atoi(env_core_lm) : 2);
    dms::GeoJudge judge(static_cast<float>(fps_use), params);

    // 批量测试用：视频文件没有交互界面，允许缓冲满 2 秒后自动校准一次。
    // 实时模式必须人工确认，避免把闭眼帧当基线。
    const bool auto_calib = (std::getenv("DMS_AUTO_CALIB") != nullptr);

    // 控制口：板子无输入设备，校准等操作由观看端通过 TCP 下发
    CtrlServer ctrl(5001, judge);
    std::printf("[ctrl] %s 5001\n", ctrl.ok() ? "listen" : "bind失败");

    // 输出目录必须先建：VideoWriter 打开失败只打印警告、不会中止，
    // 目录缺失时表现为「视频凭空没生成」，只剩一份 CSV，很难察觉。
    try {
      std::filesystem::create_directories("outputs");
    } catch (const std::filesystem::filesystem_error&) {
    }

    cv::VideoWriter writer;
    if (!out_video.empty()) {
      // ROI 模式下写出的不是原画面，而是「侧边 + 96 px 状态栏」的合成图。
      // 必须按实际输出尺寸打开，否则 VideoWriter 会静默丢帧、生成空文件。
      const bool writer_roi = pipe_mode && roi_size >= 128;
      const int side = writer_roi ? std::min(roi_size, std::min(W, H)) : 0;
      const cv::Size out_size = writer_roi ? cv::Size(side, side + kBarH) : cv::Size(W, H);
      writer.open(out_video, cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps_use, out_size);
      if (!writer.isOpened()) {
        std::printf("[错误] 打不开输出视频 %s\n", out_video.c_str());
        return 1;
      }
      std::printf("[out] %s %dx%d\n", out_video.c_str(), out_size.width, out_size.height);
    }

    // 逐帧记录。摄像头模式可能跑几十分钟，全程留在内存里会越吃越多，
    // 所以实时模式改成「边跑边写」，文件模式下仍先在内存拼好再一次性落盘。
    const std::string csv_header =
        "frame,time_sec,state,ear,mar,pitch,yaw,closed_sec,perclos,yawns,blink_per_min,"
        "level,conclusion";
    std::vector<std::string> csv_rows;
    std::ofstream csv_live;
    if (cam_mode) {
      csv_live.open("outputs/live_frames.csv", std::ios::trunc);
      if (!csv_live.is_open()) {
        // 实时模式靠边跑边写控制内存；写不了就退出，不能退回内存累积
        std::printf("[错误] 无法写入 outputs/live_frames.csv\n");
        return 1;
      }
      csv_live << csv_header << "\n";
    } else {
      csv_rows.push_back(csv_header);
    }

    int idx = 0, n_valid = 0, n_closed = 0, n_yawn = 0, max_level = 0;
    double ms_det_sum = 0, ms_lm_sum = 0;
    dms::FrameVerdict last;
    DisplayFilter disp;          // 只作用于面板显示，不影响内部统计
    cv::Rect last_box;           // 最近一次检出的人脸框，ROI 取景用
    int no_face_frames = 0;      // 连续未检出帧数，超过阈值就作废旧框
    float roi_cx = 0.f, roi_cy = 0.f;   // 平滑后的取景中心
    bool roi_init = false;
    // 无效帧原因计数，按 300 帧（约 10 秒）汇总一次并清零
    int inv_cnt[6] = {0, 0, 0, 0, 0, 0};
    // 分段计时：只统计最近 30 帧，定位「时间到底花在哪」
    double ms_cap = 0, ms_draw = 0;
    int n_timing = 0;
    int prev_level = 0;          // 用于检测等级上升，触发出警留证
    int n_events = 0;            // 已保存的报警截帧数

    // ---- 多路检测流水线 ----
    // 每个工作线程独占一个检测器/NPU 核；关键点、判定与绘制留在主线程。
    // 文件模式按下标严格保序消费（结果先放 map，等齐了再取），一帧不丢；
    // 摄像头只取最新结果，避免画面滞后。
    struct DetJob {
      cv::Mat frame;
      int idx = 0;
      double t_sec = 0.0;
    };
    struct DetOut {
      cv::Mat frame;
      std::vector<dms::Face> faces;
      int idx = 0;
      double t_sec = 0.0;
    };
    std::mutex q_mu;
    std::condition_variable q_job_cv, q_out_cv;
    std::deque<DetJob> jobs;
    std::map<int, DetOut> done;          // 帧号 → 结果，乱序到达也能按序消费
    const size_t kJobCap = cam_mode ? 1 : static_cast<size_t>(n_workers + 1);
    bool stop = false;
    int busy = 0;                        // 正在检测的帧数
    int next_idx = 0;                    // 累计提交的帧数
    int next_pop = 0;                    // 文件模式下一次要消费的帧号

    double ms_detect = 0.0;
    double prev_det_total = 0.0;
    int n_detect = 0;

    std::vector<std::thread> workers;
    for (int k = 0; k < n_workers; ++k) {
      workers.emplace_back([&, k] {
        while (true) {
          DetJob job;
          {
            std::unique_lock<std::mutex> lk(q_mu);
            q_job_cv.wait(lk, [&] { return stop || !jobs.empty(); });
            if (stop) return;
            job = std::move(jobs.front());
            jobs.pop_front();
            ++busy;
          }
          const auto d0 = std::chrono::steady_clock::now();
          std::vector<dms::Face> faces = detectors[k]->detect(job.frame);
          const auto d1 = std::chrono::steady_clock::now();
          {
            std::lock_guard<std::mutex> lk(q_mu);
            --busy;
            ms_detect += std::chrono::duration<double, std::milli>(d1 - d0).count();
            ++n_detect;
            done.emplace(job.idx, DetOut{std::move(job.frame), std::move(faces), job.idx, job.t_sec});
          }
          q_out_cv.notify_all();
        }
      });
    }

    const auto t_start = std::chrono::steady_clock::now();
    bool input_end = false;
    while (true) {
      cv::Mat frame;
      double t_sec = 0.0;
      if (!input_end) {
        const auto tc0 = std::chrono::steady_clock::now();
        const bool got_frame = cam_mode ? grabber->get(frame) : cap.read(frame);
        const auto tc1 = std::chrono::steady_clock::now();
        if (!got_frame || frame.empty()) {
          input_end = true;          // 不再提交新帧，把已提交的处理完再退出
        } else {
          // 摄像头模式做水平镜像：画面里的人和镜子里一致，头往左偏画面也往左，
          // 观察时不用反着理解。面板在镜像之后绘制，文字方向不受影响。
          // 镜像只改变左右，EAR 用的是上下睑间距、MAR 是上下唇间距，判定不受影响。
          if (cam_mode) cv::flip(frame, frame, 1);
          ms_cap += std::chrono::duration<double, std::milli>(tc1 - tc0).count();
          // 摄像头模式用真实经过时间：USB 相机实际帧率会漂，
          // 按「帧号 ÷ 标称帧率」算时间会越走越偏，校准窗口和闭眼时长都跟着失真。
          // 文件模式的时间戳在取结果时按帧号补算，见下。
          t_sec =
              cam_mode
                  ? std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start)
                        .count()
                  : 0.0;
          if (cam_mode && max_sec > 0 && t_sec >= max_sec) {
            input_end = true;
          } else {
            // 提交给检测线程。容量满时丢最旧的一帧：文件模式一帧不丢，摄像头只留最新画面。
            {
              std::lock_guard<std::mutex> lk(q_mu);
              if (jobs.size() >= kJobCap) jobs.pop_front();
              jobs.push_back(DetJob{std::move(frame), next_idx++, t_sec});
            }
            q_job_cv.notify_all();
          }
        }
      }

      // 先提交、后取更早一帧的结果：工作线程在算后面的帧时，主线程处理前面的帧。
      // 流水线没蓄满时不取，否则两段仍会串行。
      if (!input_end && next_idx < n_workers + 1) continue;

      DetOut cur;
      {
        std::unique_lock<std::mutex> lk(q_mu);
        if (cam_mode) {
          q_out_cv.wait(lk, [&] { return stop || !done.empty() || (!busy && jobs.empty()); });
          if (done.empty()) break;     // 输入结束且流水线已排空
          auto it = std::prev(done.end());   // 只要最新一帧，旧的不补画
          cur = std::move(it->second);
          done.clear();
        } else {
          q_out_cv.wait(lk, [&] {
            return stop || done.count(next_pop) ||
                   (input_end && done.empty() && busy == 0 && jobs.empty());
          });
          auto it = done.find(next_pop);
          if (it == done.end()) break;       // 输入结束且流水线已排空
          cur = std::move(it->second);
          done.erase(it);
          ++next_pop;
        }
      }
      frame = std::move(cur.frame);
      idx = cur.idx;
      // 文件模式：时间戳 = 帧号 / 帧率。基线就是这个口径，
      // 换算法会让 2 秒校准窗口取到不同的帧，PERCLOS 跟着漂。
      t_sec = cam_mode ? cur.t_sec : idx / fps_use;

      std::vector<dms::Face> faces = std::move(cur.faces);
      dms::Face main_face;
      const bool got = dms::FaceDetector::pick_main(faces, main_face);

      bool lm_ok = false;
      dms::FrameVerdict v;
      const auto t_lm0 = std::chrono::steady_clock::now();
      if (got) {
        float pts[dms::kLandmarkNum][2];
        lm_ok = landmark.infer(frame, main_face, pts);
        if (lm_ok) {
          v = judge.update(static_cast<float>(t_sec), main_face, pts, W, H);
          // 画面做了水平镜像，yaw 的正负含义随之反转；
          // 这里同步取反，保证「头往左偏」在显示与日志里始终是同一个方向。
          if (cam_mode) v.yaw = -v.yaw;
        }
      }
      if (!lm_ok) {
        // 关键点失败（遮挡、侧脸过大、裁切越界）：沿用上一帧累计量，仅将瞬时状态标为 INVALID。
        // 若直接使用默认构造对象，面板会瞬间回到 0% / L0，PERCLOS 曲线出现假归零。
        v = last;
        v.state = dms::GEO_INVALID;
      }
      const auto t2 = std::chrono::steady_clock::now();

      // 检测耗时取自工作线程的累计值差值：本帧的检测可能仍在进行，
      // 用差值统计可以让 30 帧的滑动平均收敛到真实值。
      {
        std::lock_guard<std::mutex> lk(q_mu);
        ms_det_sum += ms_detect - prev_det_total;
        prev_det_total = ms_detect;
      }
      ms_lm_sum += std::chrono::duration<double, std::milli>(t2 - t_lm0).count();

      if (lm_ok) {
        ++n_valid;
        if (v.state == dms::GEO_CLOSED) ++n_closed;
        if (v.state == dms::GEO_YAWN) ++n_yawn;
        max_level = std::max(max_level, v.level);
        last = v;
      }

      // 画框：有效绿、无效灰
      if (got) {
        const cv::Scalar box_col =
            (v.state == dms::GEO_INVALID) ? cv::Scalar(120, 120, 120) : state_color(v.state);
        cv::rectangle(frame, main_face.box, box_col, 2);
        last_box = main_face.box;
        no_face_frames = 0;
      } else if (last_box.width > 0 && ++no_face_frames > 15) {
        // 人脸丢了半秒还继续按旧位置取 ROI，画面会一直对着空处；
        // 清掉框让 ROI 回到画面中心，重新检出后再跟过去。
        last_box = cv::Rect();
        roi_init = false;
        no_face_frames = 0;
      }

      // 等级刚上升：存一帧原图留证，方便事后核对这次报警到底对不对
      // （误报是 DMS 最难查的问题，没有现场图就只能凭 CSV 猜）。
      if (lm_ok && v.level > prev_level) {
        try {
          std::filesystem::create_directories("outputs/events");
          char name[128];
          std::snprintf(name, sizeof(name), "outputs/events/L%d_%05d_%.1fs.jpg", v.level,
                        idx, t_sec);
          cv::imwrite(name, frame);
          ++n_events;
        } catch (const std::exception&) {
          // 建目录或写盘失败（权限、磁盘满）只丢这一张现场图，不终止整个监测任务
        }
      }
      if (lm_ok) prev_level = v.level;

      // 摄像头模式下即使没人看也画面板：快照要带面板才有观察价值
      if (v.invalid_reason >= 1 && v.invalid_reason <= 5) ++inv_cnt[v.invalid_reason];
      if (idx > 0 && idx % 300 == 0) {
        const int tot = inv_cnt[1] + inv_cnt[2] + inv_cnt[3] + inv_cnt[4] + inv_cnt[5];
        if (tot > 0) {
          std::printf("  [invalid] 解算%d 置信%d EAR%d 左右差%d 姿态%d (共%d%%无效)\n",
                      inv_cnt[1], inv_cnt[2], inv_cnt[3], inv_cnt[4], inv_cnt[5],
                      static_cast<int>(100.0 * tot / 300));
        }
        for (int& c : inv_cnt) c = 0;
      }

      ctrl.poll(static_cast<float>(t_sec));
      if (auto_calib && !judge.calibrated() && judge.recent_frames() >= 40) {
        judge.calibrate_now();
      }

      // ROI 裁剪：只在管道模式下启用（录像文件保持原尺寸，便于回放对照）。
      // 以人脸框中心为中心取正方形，越界时向内收，保证输出尺寸固定。
      cv::Mat roi;
      cv::Mat canvas;              // 状态栏 + 画面的合成图，供管道输出
      bool roi_layout = false;
      cv::Mat* vis = &frame;
      if (pipe_mode && roi_size >= 128) {
        const int side = std::min(roi_size, std::min(frame.cols, frame.rows));
        int cx = last_box.width > 0 ? last_box.x + last_box.width / 2 : frame.cols / 2;
        int cy = last_box.height > 0 ? last_box.y + last_box.height / 2 : frame.rows / 2;

        // 取景框中心做一阶低通：检测框逐帧会有几个像素的跳动，
        // 直接用会让画面持续轻微晃动。系数 0.25 表示新值占四分之一，
        // 折合时间常数约 4 帧（130 ms），跟随头部动作基本无感。
        const float k = 0.25f;
        if (!roi_init) {
          roi_cx = static_cast<float>(cx);
          roi_cy = static_cast<float>(cy);
          roi_init = true;
        } else {
          roi_cx = roi_cx * (1.f - k) + static_cast<float>(cx) * k;
          roi_cy = roi_cy * (1.f - k) + static_cast<float>(cy) * k;
        }
        cx = static_cast<int>(roi_cx);
        cy = static_cast<int>(roi_cy);
        int x = std::max(0, std::min(frame.cols - side, cx - side / 2));
        int y = std::max(0, std::min(frame.rows - side, cy - side / 2));
        roi = frame(cv::Rect(x, y, side, side)).clone();
        roi_layout = true;
      }

      if (writer.isOpened() || can_show || cam_mode) {
        // 面板用去抖后的状态，内部统计仍用原始判定（两者互不影响）
        dms::FrameVerdict shown = v;
        shown.state = disp.update(v.state, static_cast<float>(t_sec));

        const auto td0 = std::chrono::steady_clock::now();
        if (roi_layout) {
          // 数据与画面分离：上 96 px 状态栏，下方铺画面，互不遮挡
          canvas.create(roi.rows + kBarH, roi.cols, CV_8UC3);
          // 取 ROI 视图必须落到具名变量：直接传 canvas(rect) 得到的是临时对象，
          // 无法绑定到 cv::Mat&，会编译失败。
          cv::Mat bar = canvas(cv::Rect(0, 0, roi.cols, kBarH));
          draw_status_bar(bar, shown, lm_ok, judge.ear_base(), params.mar_thr,
                          ctrl.last_msg(static_cast<float>(t_sec)));
          roi.copyTo(canvas(cv::Rect(0, kBarH, roi.cols, roi.rows)));
          vis = &canvas;
        } else {
          draw_panel(*vis, shown, lm_ok, judge.ear_base(), params.mar_thr,
                     ctrl.last_msg(static_cast<float>(t_sec)));
        }
        ms_draw += std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - td0).count();
        if (writer.isOpened()) writer.write(*vis);
        if (can_show) {
          // 图形后端缺失时 imshow 会抛异常，兜住并降级为「只看终端」，
          // 不至于让整条处理链路跟着挂掉。
          try {
            cv::imshow("dms_geo", *vis);
            if (cv::waitKey(1) == 27) break;   // ESC 退出
          } catch (const cv::Exception& e) {
            std::fprintf(stderr, "[提示] 无法开预览窗口（%s），改为只输出终端日志\n",
                         e.err.c_str());
            can_show = false;
          }
        }
      }

      // 管道模式：整帧原始 BGR 写出去，大小固定 W*H*3，ffmpeg 按同样参数读
      if (pipe_mode && vid_fd >= 0) {
        cv::Mat pack;
        const cv::Mat* src = vis;
        if (!vis->isContinuous()) {       // 带 padding 的帧先拼成连续内存，否则写出的行序是错的
          pack = vis->clone();
          src = &pack;
        }
        const char* p = reinterpret_cast<const char*>(src->data);
        size_t left = src->total() * src->elemSize();
        while (left > 0) {
          const ssize_t wr = ::write(vid_fd, p, left);
          if (wr > 0) {
            p += wr;
            left -= static_cast<size_t>(wr);
            continue;
          }
          if (wr < 0 && errno == EINTR) continue;
          break;                          // 下游断开：丢弃本帧，不中断检测
        }
      }

      // 摄像头模式每 3 帧导出一张快照。板子通常无显示器，
      // 电脑端按固定路径轮询取图，就能看到实时画面（含面板）。
      if (cam_mode && !pipe_mode && idx % 3 == 0) {
        try {
          std::filesystem::create_directories("outputs/live");
        } catch (const std::filesystem::filesystem_error&) {
        }
        cv::imwrite("outputs/live/last.jpg", frame);
      }

      char row[256];
      std::snprintf(row, sizeof(row),
                    "%d,%.3f,%s,%.4f,%.4f,%.1f,%.1f,%.2f,%.4f,%d,%.0f,%d,%s", idx, t_sec,
                    state_name(v.state), v.ear, v.mar, v.pitch, v.yaw, v.closed_sec,
                    v.perclos, v.yawn_count, v.blink_per_min, v.level,
                    v.conclusion);
      if (csv_live.is_open()) {
        csv_live << row << "\n";
        if (idx % 300 == 0) csv_live.flush();   // 定期落盘，中途 Ctrl+C 也不丢太多
      } else {
        csv_rows.push_back(row);
      }

      ++n_timing;
      if (idx > 0 && idx % 30 == 0) {
        if (n_timing > 1) {
          const double inv = 1.0 / n_timing;
          const int got = grabber ? grabber->produced() : 0;
          const double grab_fps = (got > 0 && t_sec > 0) ? got / t_sec : 0.0;
          // 检测与「关键点+绘制」并行执行，相加没有意义，故只列各段耗时。
          // 除数用 idx：idx 可为 0 的首帧，除零会打出 nan。
          const int div = std::max(idx, 1);
          std::fprintf(stderr,
                       "   [分段] 取帧 %.1f | 检测 %.1f | 关键点 %.1f | 绘制 %.1f ms"
                       "   采集 %.1f fps\n",
                       ms_cap * inv, ms_det_sum / div, ms_lm_sum / div, ms_draw * inv,
                       grab_fps);
        }
        n_timing = 0;
        ms_cap = ms_draw = 0;
      }
      if (idx > 0 && idx % 30 == 0) {
        std::printf("  %4d/%4.1fs  %-8s EAR %.2f MAR %.2f  closed %.1fs  PERCLOS %.0f%%  L%d"
                    "  yawn %d  mar_run %.2fs\n",
                    idx, t_sec, state_name(v.state), v.ear, v.mar, v.closed_sec,
                    v.perclos * 100, v.level, v.yawn_count, v.yawn_run_sec);
      }
    }

    // 通知检测线程退出并回收，否则析构 joinable 的 std::thread 会直接 terminate
    {
      std::lock_guard<std::mutex> lk(q_mu);
      stop = true;
    }
    q_job_cv.notify_all();
    q_out_cv.notify_all();
    for (auto& w : workers) {
      if (w.joinable()) w.join();
    }

    cap.release();
    if (writer.isOpened()) writer.release();

    const std::string stem =
        std::filesystem::path(input).stem().string();
    // 输出统一放 outputs/，与 Python 端的目录结构保持一致。
    // create_directories 的第二个参数是 error_code&，不能传临时对象，
    // 所以用「不带 error_code 的版本 + try/catch」处理已存在的情况。
    const std::string out_dir = "outputs";
    try {
      std::filesystem::create_directories(out_dir);
    } catch (const std::filesystem::filesystem_error&) {
      // 目录已存在或无权限：后面写文件时会报更明确的错
    }
    const std::string csv_path =
        cam_mode ? (out_dir + "/live_frames.csv") : (out_dir + "/" + stem + "_geo.csv");
    if (cam_mode) {
      if (csv_live.is_open()) {
        csv_live.flush();
        csv_live.close();          // 实时模式的 CSV 是边跑边写的，这里只需收尾
      }
    } else {
      std::ofstream ofs(csv_path);
      for (const auto& r : csv_rows) ofs << r << "\n";
      if (!ofs) {
        std::printf("[错误] 写逐帧结果失败：%s\n", csv_path.c_str());
        return 1;
      }
    }

    std::printf("\n总帧 %d，有效 %d（%.0f%%）\n", idx, n_valid,
                idx > 0 ? 100.0 * n_valid / idx : 0.0);
    std::printf("闭眼帧 %d，张嘴帧 %d，最高等级 L%d\n", n_closed, n_yawn, max_level);
    std::printf("平均耗时 检测 %.1f ms + 关键点 %.1f ms = %.1f ms/帧\n",
                idx > 0 ? ms_det_sum / idx : 0.0, idx > 0 ? ms_lm_sum / idx : 0.0,
                idx > 0 ? (ms_det_sum + ms_lm_sum) / idx : 0.0);
    if (cam_mode && idx > 0) {
      // 实时模式额外报「端到端帧率」：这才是摄像头掉不掉帧的真实答案
      const double elapsed = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - t_start).count();
      std::printf("端到端 %.1f 帧/秒（%.1f 秒处理 %d 帧）\n",
                  elapsed > 0 ? idx / elapsed : 0.0, elapsed, idx);
    }
    if (n_valid > 0) {
      std::printf("最终 PERCLOS %.1f%%，哈欠 %d 次，眨眼 %.0f 次/分，结论 %s\n",
                  last.perclos * 100, last.yawn_count, last.blink_per_min, last.conclusion);
    }
    if (n_events > 0) std::printf("报警截帧 %d 张，见 outputs/events/\n", n_events);
    std::printf("逐帧结果 %s\n", csv_path.c_str());
    if (writer.isOpened()) std::printf("视频 %s\n", out_video.c_str());
  } catch (const std::exception& e) {
    std::printf("[异常] %s\n", e.what());
    return 1;
  }
  return 0;
}




