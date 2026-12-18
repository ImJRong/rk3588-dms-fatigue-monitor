// 实现 judge_config.hpp：解析 key=value 配置并做启动前校验。

#include "judge_config.hpp"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <string>

namespace dms {

namespace {

void trim(std::string& s) {
  const char* ws = " \t\r\n";
  const auto first = s.find_first_not_of(ws);
  if (first == std::string::npos) {
    s.clear();
    return;
  }
  const auto last = s.find_last_not_of(ws);
  s = s.substr(first, last - first + 1);
}

}  // namespace

bool validate_judge_params(const JudgeParams& p, std::string& error) {
  auto bad = [&](const std::string& msg) {
    error = msg;
    return false;
  };
  const auto finite = [](float v) { return std::isfinite(v); };

  struct Field {
    const char* name;
    float value;
  };
  const Field fields[] = {
      {"ear_close_ratio", p.ear_close_ratio},
      {"ear_open_ratio", p.ear_open_ratio},
      {"ear_min", p.ear_min},
      {"ear_max", p.ear_max},
      {"mar_thr", p.mar_thr},
      {"mar_min_sec", p.mar_min_sec},
      {"microsleep_sec", p.microsleep_sec},
      {"level2_sec", p.level2_sec},
      {"level3_sec", p.level3_sec},
      {"perclos_warn", p.perclos_warn},
      {"perclos_alarm", p.perclos_alarm},
      {"perclos_warn_hold_sec", p.perclos_warn_hold_sec},
      {"perclos_alarm_hold_sec", p.perclos_alarm_hold_sec},
      {"window_sec", p.window_sec},
      {"blink_window_sec", p.blink_window_sec},
      {"blink_min_sec", p.blink_min_sec},
      {"blink_max_sec", p.blink_max_sec},
      {"close_min_sec", p.close_min_sec},
      {"yaw_max", p.yaw_max},
      {"pitch_max", p.pitch_max},
      {"distract_start_deg", p.distract_start_deg},
      {"distract_exit_deg", p.distract_exit_deg},
      {"yaw_distract_deg", p.yaw_distract_deg},
      {"pitch_distract_deg", p.pitch_distract_deg},
      {"distract_hold_sec", p.distract_hold_sec},
      {"distract_window_sec", p.distract_window_sec},
      {"calib_yaw_max_deg", p.calib_yaw_max_deg},
      {"calib_pitch_max_deg", p.calib_pitch_max_deg},
      {"calib_pose_jitter_max_deg", p.calib_pose_jitter_max_deg},
      {"cam_hfov_deg", p.cam_hfov_deg},
      {"default_ear_base", p.default_ear_base},
      {"hold_l1_sec", p.hold_sec[1]},
      {"hold_l2_sec", p.hold_sec[2]},
      {"hold_l3_sec", p.hold_sec[3]},
  };
  for (const auto& f : fields) {
    if (!finite(f.value)) {
      return bad(std::string(f.name) + " 不是有限数值");
    }
  }

  if (!(p.ear_close_ratio > 0.f && p.ear_close_ratio < 1.f)) {
    return bad("ear_close_ratio 必须在 (0, 1) 内");
  }
  if (!(p.ear_open_ratio > p.ear_close_ratio && p.ear_open_ratio <= 1.f)) {
    return bad("ear_open_ratio 必须大于 ear_close_ratio 且不超过 1");
  }
  if (p.ear_min < 0.f) return bad("ear_min 不能为负");
  if (!(p.ear_max > p.ear_min)) return bad("ear_max 必须大于 ear_min");
  if (!(p.mar_thr > 0.f)) return bad("mar_thr 必须大于 0");
  if (!(p.mar_min_sec > 0.f)) return bad("mar_min_sec 必须大于 0");

  if (!(p.microsleep_sec > 0.f)) return bad("microsleep_sec 必须大于 0");
  if (!(p.level2_sec > p.microsleep_sec)) {
    return bad("level2_sec 必须大于 microsleep_sec");
  }
  if (!(p.level3_sec > p.level2_sec)) {
    return bad("level3_sec 必须大于 level2_sec");
  }

  if (!(p.perclos_warn > 0.f && p.perclos_warn < p.perclos_alarm &&
        p.perclos_alarm <= 1.f)) {
    return bad("perclos_warn / perclos_alarm 必须满足 0 < warn < alarm <= 1");
  }
  if (!(p.perclos_warn_hold_sec > 0.f)) {
    return bad("perclos_warn_hold_sec 必须大于 0");
  }
  if (!(p.perclos_alarm_hold_sec > 0.f)) {
    return bad("perclos_alarm_hold_sec 必须大于 0");
  }
  if (!(p.window_sec > 0.f)) return bad("window_sec 必须大于 0");
  if (!(p.blink_window_sec > 0.f)) return bad("blink_window_sec 必须大于 0");

  if (!(p.blink_min_sec > 0.f)) return bad("blink_min_sec 必须大于 0");
  if (!(p.blink_max_sec > p.blink_min_sec)) {
    return bad("blink_max_sec 必须大于 blink_min_sec");
  }
  if (p.close_min_sec < p.blink_max_sec) {
    return bad("close_min_sec 不能小于 blink_max_sec");
  }
  if (p.microsleep_sec < p.close_min_sec) {
    return bad("microsleep_sec 不能小于 close_min_sec");
  }

  if (!(p.yaw_max > 0.f)) return bad("yaw_max 必须大于 0");
  if (!(p.pitch_max > 0.f)) return bad("pitch_max 必须大于 0");
  if (p.distract_exit_deg < 0.f) return bad("distract_exit_deg 不能为负");
  if (!(p.distract_start_deg > p.distract_exit_deg)) {
    return bad("distract_start_deg 必须大于 distract_exit_deg");
  }
  if (p.yaw_distract_deg < p.distract_start_deg) {
    return bad("yaw_distract_deg 不能小于 distract_start_deg");
  }
  if (p.pitch_distract_deg < p.distract_start_deg) {
    return bad("pitch_distract_deg 不能小于 distract_start_deg");
  }
  if (!(p.distract_hold_sec > 0.f)) return bad("distract_hold_sec 必须大于 0");
  if (p.distract_window_sec < p.distract_hold_sec) {
    return bad("distract_window_sec 不能小于 distract_hold_sec");
  }

  if (!(p.calib_yaw_max_deg > 0.f)) return bad("calib_yaw_max_deg 必须大于 0");
  if (!(p.calib_pitch_max_deg > 0.f)) {
    return bad("calib_pitch_max_deg 必须大于 0");
  }
  if (!(p.calib_pose_jitter_max_deg > 0.f)) {
    return bad("calib_pose_jitter_max_deg 必须大于 0");
  }
  if (p.cam_hfov_deg < 0.f || p.cam_hfov_deg >= 180.f) {
    return bad("cam_hfov_deg 必须在 [0, 180) 内");
  }
  if (!(p.default_ear_base > 0.f && p.default_ear_base <= p.ear_max)) {
    return bad("default_ear_base 必须在 (0, ear_max] 内");
  }
  for (int i = 1; i <= 3; ++i) {
    if (p.hold_sec[i] < 0.f) {
      error = "hold_l" + std::to_string(i) + "_sec 不能为负";
      return false;
    }
  }

  error.clear();
  return true;
}

bool parse_judge_params(std::istream& in, JudgeParams& p, bool& loaded,
                        std::vector<std::string>& warnings, std::string& error) {
  loaded = false;
  warnings.clear();
  error.clear();

  struct Item {
    const char* key;
    float* dst;
  };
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
      {"distract_start_deg", &p.distract_start_deg},
      {"distract_exit_deg", &p.distract_exit_deg},
      {"yaw_distract_deg", &p.yaw_distract_deg},
      {"pitch_distract_deg", &p.pitch_distract_deg},
      {"distract_hold_sec", &p.distract_hold_sec},
      {"distract_window_sec", &p.distract_window_sec},
      {"calib_yaw_max_deg", &p.calib_yaw_max_deg},
      {"calib_pitch_max_deg", &p.calib_pitch_max_deg},
      {"calib_pose_jitter_max_deg", &p.calib_pose_jitter_max_deg},
      {"cam_hfov_deg", &p.cam_hfov_deg},
      {"default_ear_base", &p.default_ear_base},
      {"hold_l1_sec", &p.hold_sec[1]},
      {"hold_l2_sec", &p.hold_sec[2]},
      {"hold_l3_sec", &p.hold_sec[3]},
  };

  std::string line;
  int line_no = 0;
  int applied = 0;
  while (std::getline(in, line)) {
    ++line_no;
    const auto hash = line.find('#');
    if (hash != std::string::npos) line.resize(hash);
    trim(line);
    if (line.empty()) continue;

    const auto eq = line.find('=');
    if (eq == std::string::npos) {
      error = "第 " + std::to_string(line_no) + " 行：缺少 '='";
      return false;
    }
    std::string key = line.substr(0, eq);
    std::string val = line.substr(eq + 1);
    trim(key);
    trim(val);
    if (key.empty() || val.empty()) {
      error = "第 " + std::to_string(line_no) + " 行：配置项名或值为空";
      return false;
    }

    bool matched = false;
    for (const auto& it : items) {
      if (key != it.key) continue;
      errno = 0;
      char* end = nullptr;
      const float v = std::strtof(val.c_str(), &end);
      if (end == val.c_str() || end == nullptr || *end != '\0' ||
          errno == ERANGE || !std::isfinite(v)) {
        error = "第 " + std::to_string(line_no) + " 行：" + key +
                " 的值 \"" + val + "\" 不是有效数值";
        return false;
      }
      *it.dst = v;
      ++applied;
      matched = true;
      break;
    }
    if (!matched) {
      warnings.push_back("第 " + std::to_string(line_no) + " 行：未知配置项 \"" +
                         key + "\"，已忽略");
    }
  }

  loaded = applied > 0;
  std::string why;
  if (!validate_judge_params(p, why)) {
    error = "参数校验失败：" + why;
    return false;
  }
  return true;
}

}  // namespace dms