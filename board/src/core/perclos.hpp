// 旧分类器对照链路的 PERCLOS 时间窗 + 哈欠计数 + 报警去抖（板端）
//
// 为 research/perclos.py 的 C++ 移植，主链路不使用本模块
// （主链路的 PERCLOS 与分心计时在 geo_judge.cpp 内实现）。
// 三条约束：
//
// 1. 哈欠按事件计数，不按帧计数。一次哈欠持续数十帧，按帧计数会被放大数十倍。
// 2. 哈欠之间保留容错间隔（YAWN_GAP）。张嘴幅度在闭合阶段会短暂低于阈值，
//    无容错会把 1 次哈欠数成 2~3 次（PC 上实测：4 次被数成 8 次）。
// 3. 窗口未填满时不输出哈欠频率，否则短窗口内的单次哈欠会被外推成高频。

#pragma once

#include <deque>

namespace dms {

// ---- 默认参数（和 Python 版 perclos.py 保持一致）----
constexpr double WINDOW_SEC = 30.0;    // 时间窗长度（秒）
constexpr double PERCLOS_WARN = 0.15;  // 15% 轻度疲劳
constexpr double PERCLOS_ALARM = 0.30; // 30% 重度疲劳
constexpr double YAWN_WARN = 3.0;      // 打哈欠次数/分钟阈值
constexpr int MIN_FRAMES = 15;         // 至少要有这么多帧才判（帧率太低时防抖）
constexpr int YAWN_MIN_FRAMES = 5;     // 连续 5 帧才算一次哈欠（滤掉单帧抖动）
constexpr int YAWN_GAP = 3;            // 允许中间断 3 帧仍算同一次哈欠

enum Level { LEVEL_NORMAL = 0, LEVEL_WARN = 1, LEVEL_ALARM = 2 };
extern const char* LEVEL_NAME[3];

struct FatigueInfo {
  int level = LEVEL_NORMAL;
  double perclos = 0.0;     // 0~1
  double yawn_per_min = 0.0;
  int yawns = 0;            // 窗口内的哈欠次数
  int frames = 0;           // 窗口内实际帧数
  bool ready = false;       // 窗口是否填满
  bool warmup = false;      // 是否还在预热期
};

class Perclos {
 public:
  explicit Perclos(double fps = 10.0, double window_sec = WINDOW_SEC,
                   double perclos_warn = PERCLOS_WARN, double perclos_alarm = PERCLOS_ALARM,
                   double yawn_warn = YAWN_WARN, int min_frames = MIN_FRAMES,
                   int yawn_min_frames = YAWN_MIN_FRAMES, int yawn_gap = YAWN_GAP);

  // 喂一帧的判定结果，返回喂完之后的状态。
  // state 取 State 枚举值（0=清醒 1=微睡 2=打哈欠）；传入越界值按清醒处理，不抛异常。
  //
  // 返回值的可用性：窗口未填满时 warmup=true，此时 perclos 只是当前已有帧的比例，
  // yawn_per_min 恒为 0，level 仅作参考，不能当作报警依据。
  // 报警去抖和阈值判断由调用方（AlarmFilter）负责，本函数只算指标和等级。
  FatigueInfo update(int state);

  // 只查状态不喂新帧（没检测到人脸时用）。
  const FatigueInfo& status() const { return info_; }

  void reset();

  // 累计处理了多少帧（含没检测到人脸的，那些帧不参与统计但计数）
  int total_frames() const { return total_frames_; }

 private:
  void track_yawn(int state);
  int yawns_in_window() const;

  double fps_;
  double window_sec_;
  double perclos_warn_;
  double perclos_alarm_;
  double yawn_warn_;
  int min_frames_;
  int yawn_min_frames_;
  int yawn_gap_;

  int cap_;                  // 窗口容量（帧）
  std::deque<char> buf_;     // 每帧状态的首字母，'a' / 'm' / 'y'
  std::deque<int> yawn_starts_;  // 每次哈欠的起始帧号
  int yawn_run_ = 0;         // 连续哈欠帧计数
  int gap_ = 0;              // 哈欠中间断了几帧
  bool in_yawn_ = false;     // 当前是否已在一次已确认的哈欠里
  int total_frames_ = 0;
  FatigueInfo info_;
};

// 报警去抖：连续 need 次 warn 以上才真正报警（防单帧抖动）
class AlarmFilter {
 public:
  explicit AlarmFilter(int need = 3) : need_(need) {}
  bool feed(int level, int need_level = LEVEL_WARN);
  int triggered() const { return triggered_; }

 private:
  int need_;
  int hit_ = 0;
  int triggered_ = 0;
};

}  // namespace dms
