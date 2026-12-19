// dms_geo — 板端主程序（几何判据 + WHENet 头姿/分心）
//
// 职责：采集或读入视频，完成人脸检测、关键点、WHENet 头姿、疲劳/分心判定、画面绘制与结果输出。
// 链路：YuNet → 2d106det → WHENet（失败时 2D 几何回退）→ EAR / MAR / 头姿 → 规则分级与 DIST
//
// 用法：
//   ./build/dms_geo <视频路径> [输出 mp4] [fps]
//   ./build/dms_geo 0                          实时，读 /dev/video0，需先校准
//
// 输入：models/face_detection_yunet_2023mar.rknn
//       models/2d106det.rknn
//       models/whenet_int8_hybrid.rknn
//       configs/dms.conf（可选，缺失时使用内置默认值，与发布配置一致）
// 输出：mp4（顶部状态栏 + 头部方向圆盘）、逐帧 CSV、等级上升时的截图 outputs/events/
// 控制：TCP 5001，单行文本协议 calib / reset / status；默认只监听 127.0.0.1，
//       局域网访问需显式设置 DMS_CTRL_BIND=0.0.0.0
//
// 判定规则见 docs/rules.md，使用说明见 docs/usage.md。

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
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
#include <sys/resource.h>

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
#include "head_pose_whenet.hpp"  // WHENet 224x224 头姿回归
#include "geo_judge.hpp"
#include "judge_config.hpp"

namespace {

const char* kModelFace = "models/face_detection_yunet_2023mar.rknn";
const char* kModelLandmark = "models/2d106det.rknn";
const char* kModelWhenet = "models/whenet_int8_hybrid.rknn";
const char* kConfigPath = "configs/dms.conf";

// 从 configs/dms.conf 读取判定阈值；文件不存在时保留默认值，不报错。
// 解析与校验在 core/judge_config 中完成，配置写错时打印原因并返回 false。
bool load_params(const char* path, dms::JudgeParams& p, bool& loaded) {
  loaded = false;
  std::ifstream ifs(path);
  if (!ifs.is_open()) return true;

  std::vector<std::string> warnings;
  std::string error;
  if (!dms::parse_judge_params(ifs, p, loaded, warnings, error)) {
    std::fprintf(stderr, "[错误] 配置 %s 无效：%s\n", path, error.c_str());
    return false;
  }
  for (const auto& w : warnings) {
    std::fprintf(stderr, "[配置] %s\n", w.c_str());
  }
  return true;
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

// JSON 字符串最小转义：处理引号、反斜杠和常见控制字符（conclusion 里可能有中文，UTF-8 原样写）
std::string json_escape(const char* s) {
  std::string out;
  if (!s) return out;
  for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s); *p; ++p) {
    const unsigned char c = *p;
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else if (c < 0x20) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "\\u%04x", c);
      out += buf;
    } else {
      out += static_cast<char>(c);
    }
  }
  return out;
}

cv::Scalar level_color(int level) {
  switch (level) {
    case 3: return cv::Scalar(60, 60, 235);
    case 2: return cv::Scalar(60, 170, 245);
    case 1: return cv::Scalar(60, 200, 240);
    default: return cv::Scalar(110, 210, 110);
  }
}

// 分心方向短名（0=前方）
const char* dist_dir_name(int d) {
  switch (d) {
    case 1: return "LEFT";
    case 2: return "RIGHT";
    case 3: return "DOWN";
    case 4: return "UP";
    default: return "FORWARD";
  }
}

// 分心文字颜色：持续大角度偏转告警为红，正在偏转为橙，正常为绿。
cv::Scalar dist_color(const dms::FrameVerdict& v) {
  if (v.distract_alert) return cv::Scalar(60, 60, 235);
  if (v.distract_dir != 0) return cv::Scalar(60, 170, 245);
  if (v.state != dms::GEO_ALERT) return cv::Scalar(150, 150, 150);
  return cv::Scalar(140, 205, 140);
}

// 显示用方向：与 judge 的 pick_dir 口径一致；摄像头画面镜像时交换左右，
// 保证文字方向跟圆盘和画面一致，文件回放也不会出现“正常 LEFT、暂停 RIGHT”的矛盾。
int display_dir_from_pose(float yaw, float pitch, float yaw_thr, float pitch_thr, bool mirror) {
  if (std::fabs(yaw) >= yaw_thr) {
    if (yaw > 0.f) return mirror ? 2 : 1;
    return mirror ? 1 : 2;
  }
  if (std::fabs(pitch) >= pitch_thr) return pitch > 0.f ? 3 : 4;
  return 0;
}

// 分心状态文字：持续大角度偏转显示进度/告警；其余情况优先显示当前头部方向。
// 普通眨眼且没有累计进度时照常显示方向，不显示 PAUSED；只有真的有进度被冻结才标
// TIMER PAUSED。raw_state 用未去抖的原始状态，避免睁眼后还残留 0.25s PAUSED。
void format_dist_status(const dms::FrameVerdict& v, bool has_face, const dms::JudgeParams& p,
                        int raw_state, bool mirror, char* out, size_t n) {
  const bool pose_ok = has_face && v.pose_valid && raw_state != dms::GEO_CALIB;
  const bool timer_paused =
      pose_ok && (raw_state != dms::GEO_ALERT || v.mar > p.mar_thr);
  if (v.distract_alert) {
    std::snprintf(out, n, "ALERT %s %.1fs", dist_dir_name(v.distract_dir), v.distract_sec);
  } else if (!timer_paused && v.distract_sec > 0.f) {
    std::snprintf(out, n, "%s %.1f/%.1fs", dist_dir_name(v.distract_dir), v.distract_sec,
                  p.distract_hold_sec);
  } else if (!timer_paused && raw_state == dms::GEO_ALERT &&
             (v.distract_dir >= 1 && v.distract_dir <= 4)) {
    if (v.distract_dir == 1 || v.distract_dir == 2) {
      std::snprintf(out, n, "%s %.0f", dist_dir_name(v.distract_dir), std::fabs(v.yaw));
    } else {
      std::snprintf(out, n, "%s %.0f", dist_dir_name(v.distract_dir), std::fabs(v.pitch));
    }
  } else if (!timer_paused && raw_state == dms::GEO_ALERT && has_face) {
    std::snprintf(out, n, "FORWARD");
  } else if (pose_ok) {
    const int d = display_dir_from_pose(v.yaw, v.pitch, p.distract_start_deg,
                                        p.distract_start_deg, mirror);
    const char* suffix = (v.distract_sec > 0.f) ? " TIMER PAUSED" : "";
    if (d == 1 || d == 2) {
      std::snprintf(out, n, "%s %.0f%s", dist_dir_name(d), std::fabs(v.yaw), suffix);
    } else if (d == 3 || d == 4) {
      std::snprintf(out, n, "%s %.0f%s", dist_dir_name(d), std::fabs(v.pitch), suffix);
    } else {
      std::snprintf(out, n, "FORWARD%s", suffix);
    }
  } else {
    std::snprintf(out, n, "PAUSED");
  }
}

// 右侧头部方向圆盘：
//   圆心 = 校准后的正前方；圆点往左/右、上/下移动表示 yaw/pitch 偏转方向和幅度。
//   横轴按 yaw_distract_deg、纵轴按 pitch_distract_deg 各自归一化，
//   所以圆点顶到外圈就代表对应方向达到分心角度阈值。
//   外圈弧线表示连续大角度偏转的计时进度，满一圈即达到报警时长。
void draw_head_dial(cv::Mat& img, const cv::Rect& area, const dms::FrameVerdict& v,
                    bool has_face, const dms::JudgeParams& p, int raw_state) {
  const int R = std::max(24, std::min(area.width, area.height) / 2 - 7);
  const cv::Point c(area.x + area.width / 2, area.y + area.height / 2);
  cv::circle(img, c, R, cv::Scalar(34, 34, 34), -1, cv::LINE_AA);

  // 十字准星和圆心
  const cv::Scalar axis(72, 72, 72);
  cv::line(img, cv::Point(c.x - R + 5, c.y), cv::Point(c.x + R - 5, c.y), axis, 1, cv::LINE_AA);
  cv::line(img, cv::Point(c.x, c.y - R + 5), cv::Point(c.x, c.y + R - 5), axis, 1, cv::LINE_AA);
  cv::circle(img, c, 2, cv::Scalar(160, 160, 160), -1, cv::LINE_AA);

  // 头姿是否可显示只看 pose_valid（和闭眼/眼睛遮挡解耦）；校准中零点未定仍不显示
  const bool pose_ok = has_face && v.pose_valid && raw_state != dms::GEO_CALIB;
  const float yaw_thr = std::max(1.f, p.yaw_distract_deg);
  const float pitch_thr = std::max(1.f, p.pitch_distract_deg);
  const bool over_thr =
      pose_ok && (std::fabs(v.yaw) >= yaw_thr || std::fabs(v.pitch) >= pitch_thr);

  cv::Scalar col(105, 105, 105);
  if (v.distract_alert) {
    col = cv::Scalar(60, 60, 235);        // 红：已触发分心报警
  } else if (over_thr || (pose_ok && v.distract_sec > 0.f)) {
    col = cv::Scalar(60, 170, 245);       // 橙：进入大角度/正在累计
  } else if (pose_ok) {
    col = cv::Scalar(140, 205, 140);      // 绿：正常范围内
  }
  cv::circle(img, c, R, col, v.distract_alert ? 4 : 2, cv::LINE_AA);

  // 报警计时弧：12 点方向起顺时针，满圈=持续满 distract_hold_sec
  if (pose_ok && v.distract_sec > 0.f) {
    const float hold = std::max(0.1f, p.distract_hold_sec);
    const double frac = std::min(1.0, static_cast<double>(v.distract_sec / hold));
    cv::ellipse(img, c, cv::Size(R + 4, R + 4), 0.0, -90.0, -90.0 + 360.0 * frac,
                col, 3, cv::LINE_AA);
  }

  // 圆点位置：x 右偏为正，y 低头向下为正；两个方向分别按各自阈值归一化，
  // 再用最大分量定离圆心的距离，避免斜向还没超阈值就提前顶到外圈。
  cv::Point dot = c;
  if (pose_ok) {
    const float nx = std::max(-1.f, std::min(1.f, v.yaw / yaw_thr));
    const float ny = std::max(-1.f, std::min(1.f, v.pitch / pitch_thr));
    const float m = std::max(std::fabs(nx), std::fabs(ny));
    const float ang = std::atan2(ny, nx);
    dot.x = c.x + static_cast<int>(std::cos(ang) * R * m);
    dot.y = c.y + static_cast<int>(std::sin(ang) * R * m);
    cv::circle(img, dot, 6, cv::Scalar(240, 240, 240), -1, cv::LINE_AA);
    cv::circle(img, dot, 4, col, -1, cv::LINE_AA);
  } else {
    cv::circle(img, dot, 4, cv::Scalar(120, 120, 120), -1, cv::LINE_AA);
  }
}

// 顶部数据栏：固定高度 112px，左侧文字状态区 + 右侧头部方向圆盘，不遮挡人脸。
// 主次：状态/分心角度与方向/报警进度为第一层；PERCLOS 和诊断小字放次要位置。
constexpr int kBarH = 112;

void draw_status_bar(cv::Mat& bar, const dms::FrameVerdict& v, bool has_face, float ear_base,
                     const dms::JudgeParams& p, const std::string& note,
                     int raw_state = -1, bool mirror = false) {
  if (raw_state < 0) raw_state = v.state;
  bar.setTo(cv::Scalar(24, 24, 24));
  const int H = bar.rows;
  // 状态栏高度固定 112px，字号既随宽度放大，又受高度约束，四行始终放得下
  const double sc = std::min(bar.cols / 480.0, H / 78.0);
  const int pad = std::max(6, static_cast<int>(12 * sc));

  // 右侧圆盘区域；左侧文字统一限制在 text_right 以内，不再压到圆盘。
  const int dial_d = std::min(H - 16, 96);
  const int dial_w = dial_d + std::max(8, static_cast<int>(10 * sc));
  const int text_right = bar.cols - dial_w - pad;
  const int dial_x = bar.cols - pad / 2 - dial_d;
  draw_head_dial(bar, cv::Rect(dial_x, (H - dial_d) / 2, dial_d, dial_d), v, has_face, p,
                 raw_state);

  const double fs_small = std::max(0.26, 0.30 * sc);
  const double fs_mid = std::max(0.30, 0.38 * sc);
  const double fs_big = std::max(0.36, 0.48 * sc);
  // 480 宽下大号字只有约 11px 高，用 2px 描边会把笔画糊成一团；宽画面才加粗
  const int thick_big = sc >= 1.3 ? 2 : 1;
  const int y1 = static_cast<int>(H * 0.23);
  const int y2 = static_cast<int>(H * 0.47);
  const int y3 = static_cast<int>(H * 0.72);
  const int y4 = static_cast<int>(H * 0.94);

  // ---- 第 1 行：报警灯 + 大号瞬时状态；右侧疲劳等级 ----
  {
    const int r = std::max(4, static_cast<int>(6 * sc));
    cv::circle(bar, cv::Point(pad + r, y1 - r / 2), r, level_color(v.level), -1);
    cv::circle(bar, cv::Point(pad + r, y1 - r / 2), r, cv::Scalar(240, 240, 240), 1);

    const char* st = has_face ? state_name(v.state) : "NO FACE";
    const cv::Scalar scol = has_face ? state_color(v.state) : cv::Scalar(150, 150, 150);
    const int x = pad + 2 * r + std::max(4, static_cast<int>(8 * sc));
    cv::putText(bar, st, cv::Point(x, y1), cv::FONT_HERSHEY_SIMPLEX, fs_big, scol, thick_big,
                cv::LINE_AA);

    const char* lvl = v.level >= 3   ? "L3 STOP"
                      : v.level == 2 ? "L2 REST"
                      : v.level == 1 ? "L1 TIRED"
                                     : "L0 OK";
    int base = 0;
    const int lw = cv::getTextSize(lvl, cv::FONT_HERSHEY_SIMPLEX, fs_mid, 1, &base).width;
    cv::putText(bar, lvl, cv::Point(std::max(pad, text_right - lw), y1),
                cv::FONT_HERSHEY_SIMPLEX, fs_mid, level_color(v.level), 1, cv::LINE_AA);
  }

  // ---- 第 2 行：PERCLOS 进度条 + 百分比 + 闭眼/哈欠/眨眼 ----
  {
    const int bar_h = std::max(4, static_cast<int>(10 * sc));
    const int bar_w = std::max(36, static_cast<int>(78 * sc));
    cv::putText(bar, "PERCLOS", cv::Point(pad, y2), cv::FONT_HERSHEY_SIMPLEX, fs_small,
                cv::Scalar(190, 190, 190), 1, cv::LINE_AA);
    const int bx = pad + std::max(48, static_cast<int>(60 * sc));
    const int by = y2 - bar_h;
    cv::rectangle(bar, cv::Rect(bx, by, bar_w, bar_h), cv::Scalar(80, 80, 80), 1);
    const double pct = std::min(1.0, static_cast<double>(v.perclos));
    if (pct > 0.0) {
      cv::rectangle(bar, cv::Rect(bx, by, static_cast<int>(bar_w * pct), bar_h),
                    level_color(v.level), -1);
    }
    char buf[128];
    std::snprintf(buf, sizeof(buf), "%.0f%%", pct * 100.0);
    cv::putText(bar, buf, cv::Point(bx + bar_w + 4, y2), cv::FONT_HERSHEY_SIMPLEX, fs_small,
                cv::Scalar(230, 230, 230), 1, cv::LINE_AA);

    if (raw_state != dms::GEO_INVALID) {
      std::snprintf(buf, sizeof(buf), "closed %.1fs  yawn %d  blink %.0f/m", v.closed_sec,
                    v.yawn_count, v.blink_per_min);
      int base = 0;
      const int w = cv::getTextSize(buf, cv::FONT_HERSHEY_SIMPLEX, fs_small, 1, &base).width;
      cv::putText(bar, buf, cv::Point(std::max(pad, text_right - w), y2),
                  cv::FONT_HERSHEY_SIMPLEX, fs_small, cv::Scalar(195, 195, 195), 1,
                  cv::LINE_AA);
    }
  }

  // ---- 第 3 行：分心方向/报警进度（左）+ 实时 yaw/pitch（右）----
  {
    char dbuf[64];
    format_dist_status(v, has_face, p, raw_state, mirror, dbuf, sizeof(dbuf));
    // 与圆盘一致：偏转/有冻结进度为橙，正前方绿色；报警红色
    cv::Scalar dcol = dist_color(v);
    const bool timer_paused = has_face && v.pose_valid && raw_state != dms::GEO_CALIB &&
                              (raw_state != dms::GEO_ALERT || v.mar > p.mar_thr);
    if (!v.distract_alert && timer_paused) {
      const int d = display_dir_from_pose(v.yaw, v.pitch, p.distract_start_deg,
                                          p.distract_start_deg, mirror);
      dcol = (d != 0 || v.distract_sec > 0.f) ? cv::Scalar(60, 170, 245)
                                              : cv::Scalar(140, 205, 140);
    }
    cv::putText(bar, dbuf, cv::Point(pad, y3), cv::FONT_HERSHEY_SIMPLEX, fs_mid,
                dcol, v.distract_alert ? thick_big : 1, cv::LINE_AA);

    char abuf[64];
    // 未校准/没有头姿时角度没有参考零点，和圆盘一样不显示数字，避免误读；
    // 闭眼、打哈欠、眼睛被遮挡但仍能测头姿时照常显示角度。
    const bool angle_ok = has_face && v.pose_valid && raw_state != dms::GEO_CALIB;
    if (angle_ok) {
      std::snprintf(abuf, sizeof(abuf), "yaw %+.0f  pitch %+.0f", v.yaw, v.pitch);
    } else {
      std::snprintf(abuf, sizeof(abuf), "yaw --  pitch --");
    }
    int base = 0;
    const int w = cv::getTextSize(abuf, cv::FONT_HERSHEY_SIMPLEX, fs_small, 1, &base).width;
    cv::putText(bar, abuf, cv::Point(std::max(pad, text_right - w), y3),
                cv::FONT_HERSHEY_SIMPLEX, fs_small, cv::Scalar(205, 205, 205), 1,
                cv::LINE_AA);
  }

  // ---- 第 4 行：结论大字 + 右侧校准提示/诊断小字 ----
  {
    const char* concl = v.distract_alert ? "DISTRACTED" : v.conclusion;
    const cv::Scalar ccol =
        v.distract_alert ? cv::Scalar(60, 60, 235)
                         : (raw_state == dms::GEO_INVALID ? cv::Scalar(170, 170, 170)
                                                          : level_color(v.level));
    cv::putText(bar, concl, cv::Point(pad, y4), cv::FONT_HERSHEY_SIMPLEX, fs_big, ccol, thick_big,
                cv::LINE_AA);
    int cbase = 0;
    const int concl_w =
        cv::getTextSize(concl, cv::FONT_HERSHEY_SIMPLEX, fs_big, thick_big, &cbase).width;

    char buf[128];
    if (!note.empty()) {
      std::snprintf(buf, sizeof(buf), "%s", note.c_str());
    } else if (v.window_full) {
      std::snprintf(buf, sizeof(buf), "EAR %.2f MAR %.2f base %.2f", v.ear, v.mar, ear_base);
    } else {
      std::snprintf(buf, sizeof(buf), "EAR %.2f MAR %.2f warm-up", v.ear, v.mar);
    }
    const cv::Scalar dcol = note.empty() ? cv::Scalar(150, 150, 150) : cv::Scalar(90, 230, 90);
    int base = 0;
    int w = cv::getTextSize(buf, cv::FONT_HERSHEY_SIMPLEX, fs_small, 1, &base).width;
    // 右侧小字给左边结论留位置；太长（calib 回执）就截断，避免两段文字叠在一起
    const int max_w = text_right - pad - concl_w - std::max(8, static_cast<int>(10 * sc));
    std::string tail(buf);
    if (w > max_w) {
      int ebase = 0;
      const int ew =
          cv::getTextSize("..", cv::FONT_HERSHEY_SIMPLEX, fs_small, 1, &ebase).width;
      while (tail.size() > 2 &&
             cv::getTextSize(tail, cv::FONT_HERSHEY_SIMPLEX, fs_small, 1, &ebase).width +
                     ew > max_w) {
        tail.pop_back();
      }
      tail += "..";
      w = cv::getTextSize(tail, cv::FONT_HERSHEY_SIMPLEX, fs_small, 1, &ebase).width;
    }
    if (max_w > 12) {
      cv::putText(bar, tail, cv::Point(std::max(pad, text_right - w), y4),
                  cv::FONT_HERSHEY_SIMPLEX, fs_small, dcol, 1, cv::LINE_AA);
    }
  }
}

// 非 ROI 整帧模式：把同一条顶部状态栏贴到画面顶部，保证实时推流和文件输出样式一致。
void draw_panel(cv::Mat& vis, const dms::FrameVerdict& v, bool has_face, float ear_base,
                const dms::JudgeParams& p, const std::string& note,
                int raw_state = -1, bool mirror = false) {
  const int bh = std::min(kBarH, vis.rows);
  if (bh <= 0) return;
  cv::Mat bar = vis(cv::Rect(0, 0, vis.cols, bh));
  draw_status_bar(bar, v, has_face, ear_base, p, note, raw_state, mirror);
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

// 控制口：单行文本协议，一次连接处理一条命令；默认只监听 127.0.0.1。
//
//   echo calib  | nc 127.0.0.1 5001  ->  OK base=0.213 thr=0.128
//   echo reset  | nc 127.0.0.1 5001  ->  OK reset
//   echo status | nc 127.0.0.1 5001  ->  STATUS calib=1 base=0.213
//
// 命令的「执行」放在主循环里做（poll），服务线程只负责收发。
// 这样校准读到的帧缓存和判定用的完全同源，不会出现两份状态。
class CtrlServer {
 public:
  CtrlServer(int port, dms::GeoJudge& judge, uint32_t bind_addr)
      : judge_(judge) {
    fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd_ < 0) return;
    int on = 1;
    ::setsockopt(fd_, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = bind_addr;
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
        case dms::GeoJudge::CALIB_NOT_FORWARD:
          reply = "FAIL NOT_FORWARD pitch=" + std::to_string(judge_.last_calib_pitch()) +
                  " yaw=" + std::to_string(judge_.last_calib_yaw());
          break;
        default:
          reply = "FAIL UNSTABLE p90=" + std::to_string(judge_.last_calib_p90()) +
                  " pitch=" + std::to_string(judge_.last_calib_pitch()) +
                  " yaw=" + std::to_string(judge_.last_calib_yaw());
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

  // 判定阈值：先读配置，读不到就用内置默认值；配置写错时直接退出。
  dms::JudgeParams params;
  bool cfg_loaded = false;
  if (!load_params(kConfigPath, params, cfg_loaded)) return 1;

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
    // WHENet 与关键点共用 2 号核：两者不并行，顺序推理，避免抢检测核
    dms::HeadPoseWhenet pose_net(kModelWhenet);
    const char* env_core_pose = std::getenv("DMS_CORE_POSE");
    pose_net.set_core(env_core_pose ? std::atoi(env_core_pose) : 2);
    // 头姿抽帧：默认每 2 帧跑一次 WHENet，中间帧复用上次姿态。
    // 实时模式 19ms/帧会吃掉近一半预算，抽帧后摊薄到约 9ms，头姿仍足够实时。
    const char* env_pose_every = std::getenv("DMS_POSE_EVERY");
    const int pose_every = env_pose_every ? std::max(1, std::atoi(env_pose_every)) : 2;
    int pose_wait = 0;
    bool has_pose = false;
    float pose_last_p = 0.f, pose_last_y = 0.f, pose_last_r = 0.f;
    dms::GeoJudge judge(static_cast<float>(fps_use), params);

    // 实时模式用默认基线兜底：不手动校准也能直接进入判定，之后按 C / calib 可覆盖。
    // 文件模式不应用默认值，保留 DMS_AUTO_CALIB 自动校准流程。
    if (cam_mode) judge.apply_default_calib();

    // 批量测试用：视频文件没有交互界面，允许缓冲满 2 秒后自动校准一次。
    // 实时模式必须人工确认，避免把闭眼帧当基线。
    const bool auto_calib = (std::getenv("DMS_AUTO_CALIB") != nullptr);

    // 控制口默认只绑定本机回环地址；需要局域网校准时显式设置
    // DMS_CTRL_BIND=0.0.0.0，避免默认把控制口暴露给同网段设备。
    const char* env_ctrl_bind = std::getenv("DMS_CTRL_BIND");
    std::string ctrl_bind =
        (env_ctrl_bind && *env_ctrl_bind) ? env_ctrl_bind : "127.0.0.1";
    in_addr ctrl_addr{};
    if (::inet_pton(AF_INET, ctrl_bind.c_str(), &ctrl_addr) != 1) {
      std::printf("[ctrl] DMS_CTRL_BIND=%s 不是 IPv4 地址，改用 127.0.0.1\n",
                  ctrl_bind.c_str());
      ctrl_bind = "127.0.0.1";
      ::inet_pton(AF_INET, ctrl_bind.c_str(), &ctrl_addr);
    }
    CtrlServer ctrl(5001, judge, ctrl_addr.s_addr);
    std::printf("[ctrl] %s %s:5001%s\n", ctrl.ok() ? "listen" : "bind失败",
                ctrl_bind.c_str(),
                ctrl_bind == "127.0.0.1" ? "（仅本机）" : "（非本机可访问）");

    // 输出目录必须先建：VideoWriter 打开失败只打印警告、不会中止，
    // 目录缺失时表现为「视频凭空没生成」，只剩一份 CSV，很难察觉。
    try {
      std::filesystem::create_directories("outputs");
    } catch (const std::filesystem::filesystem_error&) {
    }

    cv::VideoWriter writer;
    if (!out_video.empty()) {
      // ROI 模式下写出的不是原画面，而是「侧边 + 状态栏」的合成图。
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
        "level,conclusion,dist_ratio,dist_sec,dist_dir,dist_alert,invalid_reason";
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

    // 可观测输出（JSONL）：DMS_JSON=<路径> 时每帧写一行 JSON，退出时追加一行 summary。
    // 逐帧字段：frame, t_sec, state, level, conclusion, ear, mar, pitch, yaw, closed_sec,
    //   perclos, yawns, blink_per_min, dist_ratio, dist_sec, dist_dir, dist_alert,
    //   invalid_reason, face_score, pose_valid, pose_new, det_ms, lm_ms, draw_ms, dropped
    // summary 字段：type, frames, valid, invalid, invalid_reasons{geom,conf,reserved,eye_geom,pose},
    //   calib, wall_sec, fps, cpu_user_sec, cpu_sys_sec, avg_det_ms, avg_lm_ms, dropped,
    //   submitted, ear_base, calibrated
    // 不设这个环境变量就完全不写，主流程行为不变。
    const char* env_json = std::getenv("DMS_JSON");
    const std::string json_path = (env_json && *env_json) ? env_json : "";
    std::ofstream json_out;
    if (!json_path.empty()) {
      try {
        const std::filesystem::path jp(json_path);
        if (jp.has_parent_path()) std::filesystem::create_directories(jp.parent_path());
      } catch (const std::filesystem::filesystem_error&) {
      }
      json_out.open(json_path, std::ios::trunc);
      if (json_out.is_open()) {
        std::printf("[json] 逐帧 JSON 写入 %s\n", json_path.c_str());
      } else {
        std::printf("[警告] 打不开 DMS_JSON=%s，本次不写 JSON\n", json_path.c_str());
      }
    }

    int idx = 0, n_valid = 0, n_calib = 0, n_closed = 0, n_yawn = 0, max_level = 0;
    int n_processed = 0;   // 实际走完判定的帧数（逐帧 JSON 的 summary 用）
    std::vector<float> ear_samples;
    double ms_det_sum = 0, ms_lm_sum = 0;
    dms::FrameVerdict last;
    DisplayFilter disp;          // 只作用于面板显示，不影响内部统计
    cv::Rect last_box;           // 最近一次检出的人脸框，ROI 取景用
    int no_face_frames = 0;      // 连续未检出帧数，超过阈值就作废旧框
    float roi_cx = 0.f, roi_cy = 0.f;   // 平滑后的取景中心
    bool roi_init = false;
    // 无效帧原因计数：inv_cnt 按 300 帧窗口打印并清零，inv_total 留到退出汇总
    int inv_cnt[6] = {0, 0, 0, 0, 0, 0};
    int inv_total[6] = {0, 0, 0, 0, 0, 0};
    // 分段计时：只统计最近 30 帧，定位「时间到底花在哪」
    double ms_cap = 0, ms_draw = 0;
    int n_timing = 0;
    int prev_level = 0;          // 用于检测等级上升，触发出警留证
    int n_events = 0;            // 已保存的报警截帧数
    bool prev_dist_alert = false; // 分心告警上升沿，用于留证和日志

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
      double det_ms = 0.0;   // 这一帧在检测线程里实际花的毫秒数（逐帧 JSON 用）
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
    int n_dropped = 0;   // 累计丢帧：队列满丢最旧 + 摄像头模式只留最新时丢弃的旧结果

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
          const double det_ms = std::chrono::duration<double, std::milli>(d1 - d0).count();
          {
            std::lock_guard<std::mutex> lk(q_mu);
            --busy;
            ms_detect += det_ms;
            ++n_detect;
            done.emplace(job.idx, DetOut{std::move(job.frame), std::move(faces), job.idx,
                                         job.t_sec, det_ms});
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
              if (jobs.size() >= kJobCap) {
                jobs.pop_front();
                ++n_dropped;
              }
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
          if (done.size() > 1) n_dropped += static_cast<int>(done.size()) - 1;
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
      bool pose_new = false;   // 本帧是否真的跑了 WHENet（false = 抽帧复用上次姿态）
      dms::FrameVerdict v;
      const auto t_lm0 = std::chrono::steady_clock::now();
      if (got) {
        float pts[dms::kLandmarkNum][2];
        lm_ok = landmark.infer(frame, main_face, pts);
        if (lm_ok) {
          // 头姿：WHENet 直接回归 yaw/pitch/roll；失败则退回内部几何姿态。
          // 抽帧复用：只在需要时跑 WHENet，其余帧沿用上次姿态（丢脸后立即重置）。
          float wp = 0.f, wy = 0.f, wr = 0.f;
          bool pose_ok = false;
          if (!has_pose || pose_wait + 1 >= pose_every) {
            pose_new = true;
            pose_ok = pose_net.infer(frame, main_face, wp, wy, wr);
            if (pose_ok) {
              pose_last_p = wp; pose_last_y = wy; pose_last_r = wr;
              has_pose = true; pose_wait = 0;
            }
          } else {
            wp = pose_last_p; wy = pose_last_y; wr = pose_last_r;
            pose_ok = true; ++pose_wait;
          }
          const float ext_pose[3] = {wp, wy, wr};
          v = judge.update(static_cast<float>(t_sec), main_face, pts, W, H,
                           pose_ok ? ext_pose : nullptr, !pose_new);
          // 画面做了水平镜像：屏幕右就是驾驶员右，yaw 保持与镜像画面同向
          // （正=鼻尖朝画面右）；judge 内的左右方向按镜像前口径算，这里交换标签。
          if (cam_mode) {
            if (v.distract_dir == 1) v.distract_dir = 2;
            else if (v.distract_dir == 2) v.distract_dir = 1;
          }
        }
      }
      if (!lm_ok) {
        has_pose = false;
        pose_wait = 0;
        // 人脸丢失或关键点失败：判定器没走 update，这里补上时间推进，
        // 防止恢复后拿丢脸前的旧计时继续累计（分心误报/疲劳残留）。
        judge.on_invalid_frame(static_cast<float>(t_sec));
        // 关键点失败（遮挡、侧脸过大、裁切越界）：沿用上一帧累计量，但瞬时状态和结论
        // 必须明确标为“无法测量”，不能继续挂旧的分心/疲劳结论。
        v = last;
        v.state = dms::GEO_INVALID;
        v.invalid_reason = 1;
        v.conclusion = "CANNOT MEASURE";
        v.pose_valid = false;
        v.distract_alert = false;
        v.distract_dir = 0;
        v.distract_sec = 0.f;
        v.level = 0;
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
      const double cur_lm_ms = std::chrono::duration<double, std::milli>(t2 - t_lm0).count();

      if (lm_ok) {
        if (v.state == dms::GEO_CALIB) {
          ++n_calib;
        } else if (v.invalid_reason == 0) {
          ++n_valid;
          if (v.state == dms::GEO_CLOSED) ++n_closed;
          if (v.state == dms::GEO_YAWN) ++n_yawn;
          max_level = std::max(max_level, v.level);
          ear_samples.push_back(v.ear);
        }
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

      // 分心告警上升沿：存现场帧 + 终端日志，和疲劳 L1~L3 留证走同一目录。
      if (lm_ok && v.distract_alert && !prev_dist_alert) {
        std::printf("  [ALERT] 分心: %s %.1fs (pitch %+.0f yaw %+.0f) frame=%d t=%.1fs\n",
                    dist_dir_name(v.distract_dir), v.distract_sec, v.pitch, v.yaw, idx,
                    t_sec);
        try {
          std::filesystem::create_directories("outputs/events");
          char name[160];
          std::snprintf(name, sizeof(name), "outputs/events/DIST_%s_%05d_%.1fs.jpg",
                        dist_dir_name(v.distract_dir), idx, t_sec);
          cv::imwrite(name, frame);
          ++n_events;
        } catch (const std::exception&) {
          // 写盘失败只丢这一张现场图，不影响实时监测
        }
      }
      if (lm_ok) prev_dist_alert = v.distract_alert;

      // 摄像头模式下即使没人看也画面板：快照要带面板才有观察价值
      if (v.invalid_reason >= 1 && v.invalid_reason <= 5) {
        ++inv_cnt[v.invalid_reason];
        ++inv_total[v.invalid_reason];
      }
      if (idx > 0 && idx % 300 == 0) {
        const int tot = inv_cnt[1] + inv_cnt[2] + inv_cnt[3] + inv_cnt[4] + inv_cnt[5];
        if (tot > 0) {
          std::printf("  [invalid] 几何%d 置信%d EAR上限%d 眼部几何%d 姿态RMS%d (共%d%%无效)\n",
                      inv_cnt[1], inv_cnt[2], inv_cnt[3], inv_cnt[4], inv_cnt[5],
                      static_cast<int>(100.0 * tot / 300));
        }
        for (int& c : inv_cnt) c = 0;
      }

      ctrl.poll(static_cast<float>(t_sec));
      if (auto_calib && lm_ok && !judge.calibrated() && judge.recent_frames() >= 40) {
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

      double cur_draw_ms = 0.0;   // 本帧绘制耗时（不绘制时记 0，逐帧 JSON 用）
      if (writer.isOpened() || can_show || cam_mode || (pipe_mode && vid_fd >= 0)) {
        // 面板用去抖后的状态，内部统计仍用原始判定（两者互不影响）
        dms::FrameVerdict shown = v;
        shown.state = disp.update(v.state, static_cast<float>(t_sec));

        const auto td0 = std::chrono::steady_clock::now();
        if (roi_layout) {
          // 数据与画面分离：上方固定高度状态栏，下方铺画面，互不遮挡
          canvas.create(roi.rows + kBarH, roi.cols, CV_8UC3);
          // 取 ROI 视图必须落到具名变量：直接传 canvas(rect) 得到的是临时对象，
          // 无法绑定到 cv::Mat&，会编译失败。
          cv::Mat bar = canvas(cv::Rect(0, 0, roi.cols, kBarH));
          draw_status_bar(bar, shown, got, judge.ear_base(), params,
                          ctrl.last_msg(static_cast<float>(t_sec)), v.state, cam_mode);
          roi.copyTo(canvas(cv::Rect(0, kBarH, roi.cols, roi.rows)));
          vis = &canvas;
        } else {
          draw_panel(*vis, shown, got, judge.ear_base(), params,
                     ctrl.last_msg(static_cast<float>(t_sec)), v.state, cam_mode);
        }
        cur_draw_ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - td0).count();
        ms_draw += cur_draw_ms;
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

      char row[384];
      std::snprintf(row, sizeof(row),
                    "%d,%.3f,%s,%.4f,%.4f,%.1f,%.1f,%.2f,%.4f,%d,%.0f,%d,%s,%.4f,%.2f,%d,%d,%d",
                    idx, t_sec, state_name(v.state), v.ear, v.mar, v.pitch, v.yaw, v.closed_sec,
                    v.perclos, v.yawn_count, v.blink_per_min, v.level, v.conclusion,
                    v.distraction_ratio, v.distract_sec, v.distract_dir,
                    (int)v.distract_alert, v.invalid_reason);
      if (csv_live.is_open()) {
        csv_live << row << "\n";
        if (idx % 300 == 0) csv_live.flush();   // 定期落盘，中途 Ctrl+C 也不丢太多
      } else {
        csv_rows.push_back(row);
      }

      // 逐帧 JSON（JSONL）：一行一帧，字段见 docs/deployment.md「可观测性」一节
      if (json_out.is_open()) {
        const std::string concl = json_escape(v.conclusion);
        char jbuf[1024];
        std::snprintf(
            jbuf, sizeof(jbuf),
            "{\"frame\":%d,\"t_sec\":%.3f,\"state\":\"%s\",\"level\":%d,\"conclusion\":\"%s\","
            "\"ear\":%.4f,\"mar\":%.4f,\"pitch\":%.1f,\"yaw\":%.1f,\"closed_sec\":%.2f,"
            "\"perclos\":%.4f,\"yawns\":%d,\"blink_per_min\":%.0f,\"dist_ratio\":%.4f,"
            "\"dist_sec\":%.2f,\"dist_dir\":%d,\"dist_alert\":%s,\"invalid_reason\":%d,"
            "\"face_score\":%.3f,\"pose_valid\":%s,\"pose_new\":%s,\"det_ms\":%.2f,"
            "\"lm_ms\":%.2f,\"draw_ms\":%.2f,\"dropped\":%d}\n",
            idx, t_sec, state_name(v.state), v.level, concl.c_str(), v.ear, v.mar, v.pitch, v.yaw,
            v.closed_sec, v.perclos, v.yawn_count, v.blink_per_min, v.distraction_ratio,
            v.distract_sec, v.distract_dir, v.distract_alert ? "true" : "false",
            v.invalid_reason, got ? main_face.score : 0.f, v.pose_valid ? "true" : "false",
            (lm_ok && pose_new) ? "true" : "false", cur.det_ms, cur_lm_ms, cur_draw_ms,
            n_dropped);
        json_out << jbuf;
        if (idx % 30 == 0) json_out.flush();   // 和 CSV 一样定期落盘
      }

      ++n_processed;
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
                    "  DIST %.0f%%%s%s  yawn %d  mar_run %.2fs\n",
                    idx, t_sec, state_name(v.state), v.ear, v.mar, v.closed_sec,
                    v.perclos * 100, v.level, v.distraction_ratio * 100,
                    v.distract_dir != 0 ? " " : "", 
                    v.distract_dir != 0 ? dist_dir_name(v.distract_dir) : "",
                    v.yawn_count, v.yawn_run_sec);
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

    const int n_invalid =
        inv_total[1] + inv_total[2] + inv_total[3] + inv_total[4] + inv_total[5];
    const auto pct = [&](int n) { return idx > 0 ? 100.0 * n / idx : 0.0; };
    std::printf("\n总帧 %d，有效 %d（%.1f%%），无效 %d（%.1f%%）",
                idx, n_valid, pct(n_valid), n_invalid, pct(n_invalid));
    if (n_calib > 0) std::printf("，待校准 %d（%.1f%%）", n_calib, pct(n_calib));
    std::printf("\n");
    if (n_invalid > 0) {
      std::printf("无效原因：几何/关键点 %d，置信度 %d，保留 %d，眼部几何 %d，姿态 %d\n",
                  inv_total[1], inv_total[2], inv_total[3], inv_total[4], inv_total[5]);
    }
    std::printf("闭眼帧 %d，张嘴帧 %d，最高等级 L%d\n", n_closed, n_yawn, max_level);
    if (!ear_samples.empty()) {
      std::sort(ear_samples.begin(), ear_samples.end());
      auto pctl = [&](double p) {
        const size_t i = static_cast<size_t>(
            std::min<double>(ear_samples.size() - 1, p * (ear_samples.size() - 1)));
        return ear_samples[i];
      };
      std::printf("EAR 分位 p10 %.3f / p50 %.3f / p90 %.3f（%zu 帧）\n",
                  pctl(0.10), pctl(0.50), pctl(0.90), ear_samples.size());
    }
    std::printf("平均耗时 检测 %.1f ms + 关键点 %.1f ms = %.1f ms/帧\n",
                idx > 0 ? ms_det_sum / idx : 0.0, idx > 0 ? ms_lm_sum / idx : 0.0,
                idx > 0 ? (ms_det_sum + ms_lm_sum) / idx : 0.0);
    if (idx > 0) {
      const double elapsed = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - t_start).count();
      std::printf("%s %.1f 帧/秒（%.1f 秒处理 %d 帧）\n",
                  cam_mode ? "端到端" : "处理",
                  elapsed > 0 ? idx / elapsed : 0.0, elapsed, idx);
    }
    if (n_valid > 0) {
      std::printf("最终 PERCLOS %.1f%%，哈欠 %d 次，眨眼 %.0f 次/分，结论 %s\n",
                  last.perclos * 100, last.yawn_count, last.blink_per_min, last.conclusion);
    }
    if (n_events > 0) std::printf("报警截帧 %d 张，见 outputs/events/\n", n_events);
    std::printf("逐帧结果 %s\n", csv_path.c_str());
    if (writer.isOpened()) std::printf("视频 %s\n", out_video.c_str());

    // JSON 收尾：追加一行 summary（帧数、无效原因分解、墙钟/CPU、平均耗时、累计丢帧）
    if (json_out.is_open()) {
      struct rusage ru {};
      ::getrusage(RUSAGE_SELF, &ru);
      const double wall = std::chrono::duration<double>(
                              std::chrono::steady_clock::now() - t_start).count();
      const double cpu_user = ru.ru_utime.tv_sec + ru.ru_utime.tv_usec * 1e-6;
      const double cpu_sys = ru.ru_stime.tv_sec + ru.ru_stime.tv_usec * 1e-6;
      char jbuf[768];
      std::snprintf(
          jbuf, sizeof(jbuf),
          "{\"type\":\"summary\",\"frames\":%d,\"valid\":%d,\"invalid\":%d,"
          "\"invalid_reasons\":{\"geom\":%d,\"conf\":%d,\"reserved\":%d,\"eye_geom\":%d,"
          "\"pose\":%d},\"calib\":%d,\"wall_sec\":%.3f,\"fps\":%.2f,\"cpu_user_sec\":%.3f,"
          "\"cpu_sys_sec\":%.3f,\"avg_det_ms\":%.2f,\"avg_lm_ms\":%.2f,\"dropped\":%d,"
          "\"submitted\":%d,\"ear_base\":%.6f,\"calibrated\":%s}\n",
          n_processed, n_valid, n_invalid, inv_total[1], inv_total[2], inv_total[3], inv_total[4],
          inv_total[5], n_calib, wall, wall > 0 ? n_processed / wall : 0.0, cpu_user, cpu_sys,
          idx > 0 ? ms_det_sum / idx : 0.0, idx > 0 ? ms_lm_sum / idx : 0.0, n_dropped, next_idx,
          static_cast<double>(judge.ear_base()), judge.calibrated() ? "true" : "false");
      json_out << jbuf;
      json_out.close();
      std::printf("逐帧 JSON %s\n", json_path.c_str());
    }
  } catch (const std::exception& e) {
    std::printf("[异常] %s\n", e.what());
    return 1;
  }
  return 0;
}




