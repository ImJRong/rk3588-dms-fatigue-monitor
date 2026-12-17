// 实现 perclos.hpp：旧分类器对照链路的 PERCLOS 时间窗与哈欠计数。

#include "perclos.hpp"

#include <algorithm>

namespace dms {

const char* LEVEL_NAME[3] = {"正常", "轻度疲劳", "重度疲劳"};

Perclos::Perclos(double fps, double window_sec, double perclos_warn, double perclos_alarm,
                 double yawn_warn, int min_frames, int yawn_min_frames, int yawn_gap)
    : fps_(fps),
      window_sec_(window_sec),
      perclos_warn_(perclos_warn),
      perclos_alarm_(perclos_alarm),
      yawn_warn_(yawn_warn),
      min_frames_(min_frames),
      yawn_min_frames_(std::max(1, yawn_min_frames)),
      yawn_gap_(std::max(0, yawn_gap)),
      cap_(static_cast<int>(window_sec * fps)) {
  if (cap_ < 1) cap_ = 1;
}

void Perclos::reset() {
  buf_.clear();
  yawn_starts_.clear();
  yawn_run_ = 0;
  gap_ = 0;
  in_yawn_ = false;
  total_frames_ = 0;
  info_ = FatigueInfo();
}

void Perclos::track_yawn(int state) {
  // 数哈欠次数：一段 yawning 满 yawn_min_frames 帧才记一次。
  // 允许中途断开 yawn_gap 帧，详见头文件的说明。
  if (state == 2) {  // yawning
    gap_ = 0;
    if (!in_yawn_) {
      ++yawn_run_;
      if (yawn_run_ >= yawn_min_frames_) {
        // 这次哈欠确认了，记下它开始的位置（0 基序号）
        yawn_starts_.push_back(total_frames_ - yawn_run_ + 1);
        in_yawn_ = true;
        yawn_run_ = 0;
      }
    }
  } else {
    if (in_yawn_) {
      // 已经在一次哈欠里：断几帧不算结束，超过 yawn_gap 才算
      ++gap_;
      if (gap_ > yawn_gap_) {
        in_yawn_ = false;
        gap_ = 0;
      }
    } else {
      // 还没确认为一次哈欠：断一帧就重新数，单帧误判不会被当成哈欠
      yawn_run_ = 0;
    }
  }
}

int Perclos::yawns_in_window() const {
  const int n = static_cast<int>(buf_.size());
  if (n == 0) return 0;
  const int start = total_frames_ - n;
  // 清掉滑出窗口的（const 函数里得 const_cast，因为这是个惰性清理的缓存）
  auto& starts = const_cast<std::deque<int>&>(yawn_starts_);
  while (!starts.empty() && starts.front() < start) starts.pop_front();
  return static_cast<int>(starts.size());
}

FatigueInfo Perclos::update(int state) {
  if (state < 0 || state > 2) state = 0;  // 非法值当清醒

  track_yawn(state);
  buf_.push_back(static_cast<char>("amy"[state]));  // 'a' / 'm' / 'y'
  while (static_cast<int>(buf_.size()) > cap_) buf_.pop_front();
  ++total_frames_;

  const int n = static_cast<int>(buf_.size());
  if (n < min_frames_) {
    info_ = FatigueInfo();
    info_.frames = n;
    info_.warmup = true;
    return info_;
  }

  int n_close = 0;
  for (char c : buf_) {
    if (c == 'm') ++n_close;
  }
  const double seconds = n / fps_;
  // 窗口填满了没有。没填满时算出来的"次/分"会虚高（1 次哈欠 / 5 秒 = 12 次/分）
  const bool full = total_frames_ >= cap_;

  info_.perclos = static_cast<double>(n_close) / n;
  info_.yawns = yawns_in_window();
  info_.yawn_per_min = (seconds > 0.0 && full) ? info_.yawns / seconds * 60.0 : 0.0;
  info_.frames = n;
  info_.ready = true;
  info_.warmup = !full;

  info_.level = LEVEL_NORMAL;
  if (info_.perclos >= perclos_alarm_) {
    info_.level = LEVEL_ALARM;
  } else if (info_.perclos >= perclos_warn_) {
    info_.level = LEVEL_WARN;
  }

  // 打哈欠单独算一条线索，不会把等级直接推到 alarm
  if (full && info_.yawn_per_min >= yawn_warn_) {
    info_.level = std::max<int>(info_.level, LEVEL_WARN);
  }

  return info_;
}

bool AlarmFilter::feed(int level, int need_level) {
  // 和 Python 版一一对应：连续攒够 need 次就置位，一直保持到中间断一次才清零。
  // 不在触发后清零，否则报警会疯狂闪（每 3 帧闪一次）。
  if (level >= need_level) {
    ++hit_;
  } else {
    hit_ = 0;
  }
  const bool on = hit_ >= need_;
  if (on && hit_ == need_) ++triggered_;  // 只在新跨过门槛那一次计数
  return on;
}

}  // namespace dms
