#include "geo_judge.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include <opencv2/calib3d.hpp>

namespace dms {

namespace {

// 六点式 EAR 取点索引。已用放大标注图逐点核对，244 个样本上左右顺序无违反。
//
//   画面左眼：眼角 35 / 39，上睑 41(左) 42(右)，下睑 36(左) 37(右)
//   画面右眼：眼角 89 / 93，上睑 95(左) 96(右)，下睑 90(左) 91(右)
//
// 未采用：
//   33 / 87（下睑最低点）、40 / 94（上睑最高点）：极值点抖动大且离弦最远，误差被放大
//   34 / 38、88 / 92：眼球中心，仅半数样本重合，输出不稳定
const EyeSixIdx kEyeSixLeft = {35, 39, 41, 42, 36, 37};
const EyeSixIdx kEyeSixRight = {89, 93, 95, 96, 90, 91};
constexpr int kLipUpFirst = 52;   // 上唇 52~63
constexpr int kLipUpLast = 63;
constexpr int kLipDnFirst = 64;   // 下唇 64~79
constexpr int kLipDnLast = 79;

// 通用人脸 3D 参考点（单位 mm，Y 轴向上），与 YuNet 的 5 点顺序对应：
// 右眼、左眼、鼻尖、右嘴角、左嘴角
const double kModel3D[5][3] = {
    {-225.0, 170.0, -135.0},
    {225.0, 170.0, -135.0},
    {0.0, 0.0, 0.0},
    {-150.0, -150.0, -125.0},
    {150.0, -150.0, -125.0},
};

float median_of(std::deque<float>& v) {
  std::vector<float> t(v.begin(), v.end());
  std::nth_element(t.begin(), t.begin() + t.size() / 2, t.end());
  return t[t.size() / 2];
}

// 分位数，仅使用 p90。睁眼基线取 p90 而非中位数：
// 中位数会被偶发半闭帧拉低，使闭眼阈降至 0.09 附近，真实闭眼无法区分。
float percentile_of(std::deque<float> v, float p) {
  if (v.empty()) return 0.f;
  std::sort(v.begin(), v.end());
  size_t i = static_cast<size_t>(p * (v.size() - 1) + 0.5f);
  if (i >= v.size()) i = v.size() - 1;
  return v[i];
}

}  // namespace

GeoJudge::GeoJudge(float fps, const JudgeParams& params)
    : fps_(fps > 1.f ? fps : 25.f), p_(params) {
}

float GeoJudge::calc_ear(const float pts[kLandmarkNum][2], const EyeSixIdx& e) {
  const float dx = pts[e.corner_r][0] - pts[e.corner_l][0];
  const float dy = pts[e.corner_r][1] - pts[e.corner_l][1];
  const float w = std::sqrt(dx * dx + dy * dy);
  if (w < 1.f) return -1.f;

  // 图像坐标 y 向下，所以上睑的 y 小于下睑。
  // 完全闭眼时两点合拢甚至交叉，差值可能为负 —— 按 0 处理（等同完全闭合），
  // 不要因此丢弃这一帧，否则最该报警的时刻反而被跳过。
  const float h1 = std::max(0.f, pts[e.dn_l][1] - pts[e.up_l][1]);
  const float h2 = std::max(0.f, pts[e.dn_r][1] - pts[e.up_r][1]);
  return 0.5f * (h1 + h2) / w;
}

float GeoJudge::calc_mar(const float pts[kLandmarkNum][2]) {
  float xmin = 1e9f, xmax = -1e9f;
  for (int i = kLipUpFirst; i <= kLipDnLast; ++i) {
    xmin = std::min(xmin, pts[i][0]);
    xmax = std::max(xmax, pts[i][0]);
  }
  const float w = xmax - xmin;
  if (w < 1.f) return -1.f;

  float y_top = 1e9f, y_bot = -1e9f;
  for (int i = kLipUpFirst; i <= kLipUpLast; ++i) y_top = std::min(y_top, pts[i][1]);
  for (int i = kLipDnFirst; i <= kLipDnLast; ++i) y_bot = std::max(y_bot, pts[i][1]);

  return std::max(0.f, (y_bot - y_top) / w);
}

bool GeoJudge::calc_head_pose(const Face& face, int img_w, int img_h, float& pitch,
                              float& yaw) {
  if (img_w <= 0 || img_h <= 0) return false;

  std::vector<cv::Point3f> obj;
  std::vector<cv::Point2f> img;
  obj.reserve(5);
  img.reserve(5);
  for (int i = 0; i < 5; ++i) {
    obj.emplace_back(static_cast<float>(kModel3D[i][0]),
                     static_cast<float>(kModel3D[i][1]),
                     static_cast<float>(kModel3D[i][2]));
    img.emplace_back(face.landmarks[i].x, face.landmarks[i].y);
  }

  // 用图像宽度近似焦距（没有标定参数时的常用近似，只关心角度趋势）
  const double f = static_cast<double>(img_w);
  const cv::Mat cam = (cv::Mat_<double>(3, 3) << f, 0, img_w / 2.0, 0, f, img_h / 2.0, 0,
                       0, 1);
  const cv::Mat dist = cv::Mat::zeros(4, 1, CV_64F);

  cv::Mat rvec, tvec;
  // 只有 5 个点，不能用默认的 ITERATIVE（要求 ≥6 点），用 EPnP（≥4 点即可）
  if (!cv::solvePnP(obj, img, cam, dist, rvec, tvec, false, cv::SOLVEPNP_EPNP)) {
    return false;
  }

  cv::Mat rmat;
  cv::Rodrigues(rvec, rmat);
  const double sy =
      std::sqrt(rmat.at<double>(0, 0) * rmat.at<double>(0, 0) +
                rmat.at<double>(1, 0) * rmat.at<double>(1, 0));
  if (sy > 1e-6) {
    pitch = static_cast<float>(std::atan2(-rmat.at<double>(2, 0), sy) * 180.0 / CV_PI);
    yaw = static_cast<float>(std::atan2(rmat.at<double>(1, 0), rmat.at<double>(0, 0)) *
                             180.0 / CV_PI);
  } else {
    pitch = static_cast<float>(std::atan2(-rmat.at<double>(2, 0), sy) * 180.0 / CV_PI);
    yaw = 0.f;
  }
  return true;
}

GeoJudge::CalibResult GeoJudge::calibrate_now() {
  if (recent_.size() < 15) return CALIB_NO_FACE;

  std::deque<float> ears, pitches, yaws;
  for (const auto& sp : recent_) {
    ears.push_back(sp.ear);
    pitches.push_back(sp.pitch);
    yaws.push_back(sp.yaw);
  }

  // 基线取 p90：中位数会被偶发半闭帧拉低，最大值受单帧噪声影响。
  const float p90 = percentile_of(ears, 0.90f);

  // 质检 1：p90 过低说明取样期几乎未睁眼（或画面全黑）。
  // 门槛取 0.10 而非 0.2：摄像头拉远时正常睁眼 EAR 仅约 0.18。
  last_p90_ = p90;
  if (p90 < 0.10f) return CALIB_EYES_NOT_OPEN;

  // 质检 2：低于闭眼阈的帧占比过高，说明取样时处于闭眼状态，拒绝写入基线。
  const float thr = p90 * p_.ear_close_ratio;
  int n_low = 0;
  for (float e : ears) {
    if (e < thr) ++n_low;
  }
  if (n_low * 5 > static_cast<int>(ears.size())) return CALIB_EYES_NOT_OPEN;

  // 质检 3：判定睁眼帧自身是否稳定。
  // 取 p60 而非 p10：2 秒内眨眼 1~2 次属正常，p10 会把眨眼判为抖动，导致校准反复失败；
  // p60 以上分位只反映睁眼帧，不受眨眼影响。
  const float p60 = percentile_of(ears, 0.60f);
  if (p90 - p60 > p90 * 0.35f) return CALIB_UNSTABLE;

  ear_base_ = p90;
  pitch_zero_ = median_of(pitches);
  yaw_zero_ = median_of(yaws);
  calibrated_ = true;
  recent_.clear();
  return CALIB_OK;
}

void GeoJudge::reset_calib() {
  calibrated_ = false;
  ear_base_ = 0.f;
  last_t_ = -1.f;
  recent_.clear();
  hist_.clear();
  ear_buf_.clear();
  promoted_ = false;
  closed_sec_ = 0.f;
  closed_gap_sec_ = 0.f;
  closed_state_ = false;
  closed_run_sec_ = 0.f;
  closed_prev_ = false;
  blink_times_.clear();
  mar_run_sec_ = 0.f;
  mar_gap_sec_ = 0.f;
  in_yawn_ = false;
  yawn_times_.clear();
  warn_sec_ = 0.f;
  alarm_sec_ = 0.f;
  hold_level_ = 0;
  hold_t_ = 0.f;
}

FrameVerdict GeoJudge::update(float t_sec, const Face& face,
                              const float pts[kLandmarkNum][2], int img_w, int img_h) {
  FrameVerdict v;

  // ---------- 1. 测量 ----------
  const float e_l = calc_ear(pts, kEyeSixLeft);
  const float e_r = calc_ear(pts, kEyeSixRight);
  const float mar = calc_mar(pts);
  float pitch_abs = 0.f, yaw_abs = 0.f;
  const bool posed = calc_head_pose(face, img_w, img_h, pitch_abs, yaw_abs);

  const bool meas_ok = (e_l > 0.f && e_r > 0.f && mar >= 0.f && posed);
  if (meas_ok) {
    v.ear_l = e_l;
    v.ear_r = e_r;
    v.ear = 0.5f * (e_l + e_r);
    v.mar = mar;
  }
  v.pitch = pitch_abs - pitch_zero_;
  v.yaw = yaw_abs - yaw_zero_;

  // ---------- 2. 校准：等待人工确认 ----------
  // 每帧的可用测量都进最近 2 秒的缓存，供 calibrate_now() 取样。
  if (meas_ok) {
    recent_.push_back({t_sec, v.ear, pitch_abs, yaw_abs});
    while (!recent_.empty() && t_sec - recent_.front().t > 2.0f) recent_.pop_front();
  }

  if (!calibrated_) {
    v.state = GEO_CALIB;
    v.conclusion = "WAIT CALIB";
    return v;
  }

  // ---------- 3. 门控（无效帧不参与任何统计）----------
  // 中值滤波：关键点在小脸、侧脸上逐帧跳动，同一双睁眼可连续测出 0.05 与 0.27（实测日志）。
  // 该噪声会把回滞状态机拽入闭眼态并锁死，导致闭眼时长虚高。
  // 取最近 3 帧中位数：真实闭眼持续数百毫秒，中位数不受影响；单帧跳变被滤除，
  // 代价是响应延迟约 1 帧。
  if (meas_ok) {
    ear_buf_.push_back(v.ear);
    while (ear_buf_.size() > 3) ear_buf_.pop_front();
    if (ear_buf_.size() >= 3) {
      std::vector<float> tmp(ear_buf_.begin(), ear_buf_.end());
      std::nth_element(tmp.begin(), tmp.begin() + tmp.size() / 2, tmp.end());
      v.ear = tmp[tmp.size() / 2];
    }
  }

  const bool ok_ear = (v.ear >= p_.ear_min && v.ear <= p_.ear_max);
  const bool ok_lr =
      (std::fabs(e_l - e_r) / std::max(std::max(e_l, e_r), 1e-6f) <= 0.5f);
  // 姿态可信度：5 点 solvePnP 在近距离正面机位下会解出病态角度（实测出现 112°）。
  // 超出物理可能范围时视为姿态不可用，此时不做姿态门控，
  // 否则真实闭眼帧会因伪角度被判无效，闭眼统计无法累计、报警不会触发。
  const bool pose_trustworthy =
      (std::fabs(v.yaw) <= 60.f && std::fabs(v.pitch) <= 60.f);
  const bool ok_pose =
      !pose_trustworthy ||
      (std::fabs(v.yaw) <= p_.yaw_max && std::fabs(v.pitch) <= p_.pitch_max);
  const bool valid = meas_ok && face.score >= 0.5f && ok_ear && ok_lr && ok_pose;

  // 记录无效帧的首要原因，便于统计无效帧构成。
  if (!valid) {
    if (!meas_ok) {
      v.invalid_reason = 1;        // 关键点/姿态解算失败
    } else if (face.score < 0.5f) {
      v.invalid_reason = 2;        // 检测置信度低
    } else if (!ok_ear) {
      v.invalid_reason = 3;        // EAR 超出合理范围
    } else if (!ok_lr) {
      v.invalid_reason = 4;        // 左右眼差异过大
    } else {
      v.invalid_reason = 5;        // 姿态超限
    }
  }

  // ---------- 4. 瞬时状态：先判嘴，再判眼 ----------
  const float ear_close = ear_base_ * p_.ear_close_ratio;
  const float ear_open = ear_base_ * p_.ear_open_ratio;
  // 回滞：EAR 低于 ear_close 判闭眼，回升至 ear_open 才判睁眼，其间保持原状态。
  // 无回滞时 EAR 在阈值附近抖动会使状态逐帧翻转，连续闭眼时长无法累计，PERCLOS 偏低。
  if (valid) {
    if (v.ear < ear_close) {
      closed_state_ = true;
    } else if (v.ear > ear_open) {
      closed_state_ = false;
    }
  }
  const bool mouth_open = valid && (v.mar > p_.mar_thr);
  // 张满 mar_min_sec 才显示 YAWN，避免说话、笑、咳嗽被显示为哈欠而与计数不符。
  const bool yawn_confirmed = mouth_open && mar_run_sec_ >= p_.mar_min_sec;
  // 两套闭眼判据，用途不同：
  //   closed_state_（带回滞）：仅用于面板显示，避免状态闪烁；
  //   closed_now（当帧比较）：用于全部统计（闭眼时长 / 眨眼 / PERCLOS）。
  // 混用会导致半睁状态锁死为闭眼，实测闭眼时长可累积至 15 秒并使等级升至 L3。
  const bool closed_now = valid && (v.ear < ear_close);
  const bool closed = valid && closed_state_;
  if (!valid) {
    v.state = GEO_INVALID;
  } else if (yawn_confirmed) {
    v.state = GEO_YAWN;
  } else if (closed) {
    v.state = GEO_CLOSED;
  } else {
    v.state = GEO_ALERT;
  }

  // ---------- 5. 时序累计 ----------
  // dt 取相邻帧时间差，不用标称帧率：实测帧率在 27~29 间漂移，
  // 按 1/30 累加会使按秒计的判据逐渐偏离真实时间。
  // 上下限保护：过小为时间戳抖动，过大为卡顿，均不计入持续时长。
  float dt = (last_t_ >= 0.f) ? (t_sec - last_t_) : 1.f / fps_;
  dt = std::min(std::max(dt, 0.005f), 0.20f);
  last_t_ = t_sec;
  if (valid) {
    // ---- PERCLOS 记账（按时间，不按帧）----
    // 先按当前是否已确认闭眼落一条记录，再判定是否跨过最短时长；
    // 通过时回溯本次闭眼的全部历史帧，避免起始段被丢弃。
    hist_.push_back({t_sec, dt, closed_now, closed_now && promoted_});
    while (!hist_.empty() && t_sec - hist_.front().t > p_.window_sec) hist_.pop_front();

    if (closed_now && !closed_prev_) {     // 闭眼起点
      ep_start_t_ = t_sec;
      promoted_ = false;
    }

    // 连续闭眼时长：允许 0.60 秒以内的中断。
    // 真实闭眼中关键点会抖动，EAR 偶尔越过阈值一两帧；
    // 一旦越线即清零会把一段微睡切成数段，等级无法上升。
    // 半睁注视屏幕为持续十几秒的状态，不受该容忍窗口影响。
    if (closed_now) {
      closed_sec_ += dt;
      closed_gap_sec_ = 0.f;
    } else if (closed_sec_ > 0.f) {
      closed_gap_sec_ += dt;
      if (closed_gap_sec_ > 0.60f) {
        closed_sec_ = 0.f;
        closed_gap_sec_ = 0.f;
      }
    }

    // 眨眼事件：仅在「闭→睁」跳变沿结算一次。
    // 时长过短为掉帧噪声，过长属于微睡（不计入眨眼），仅区间内的计为眨眼。
    if (closed_prev_ && !closed_now) {
      if (closed_run_sec_ >= p_.blink_min_sec &&
          closed_run_sec_ <= p_.blink_max_sec) {
        blink_times_.push_back(t_sec);
      }
      closed_run_sec_ = 0.f;
    }
    if (closed_now) closed_run_sec_ += dt;

    // 用带容忍的 closed_sec_ 判定是否确认闭眼，与闭眼时长统计保持同一口径。
    // 若改用严格连续的 closed_run_sec_，EAR 抖动会使该值无法达到门槛，
    // 出现「闭眼时长 0.9 秒但 PERCLOS 为 0」的矛盾结果。
    if (closed_sec_ > 0.f && !promoted_ && closed_sec_ >= p_.close_min_sec) {
      // 确认为闭眼而非眨眼：将本次闭眼自起点起的帧补入统计。
      promoted_ = true;
      for (auto& e : hist_) {
        if (e.t >= ep_start_t_ - 1e-3f) e.counted = true;
      }
    }
    if (!closed_now) promoted_ = false;

    closed_prev_ = closed_now;
    while (!blink_times_.empty() &&
           t_sec - blink_times_.front() > p_.blink_window_sec) {
      blink_times_.pop_front();
    }
    sess_sec_ = t_sec;

    // 哈欠事件：张嘴累计达阈值即记录，不等嘴闭合。
    // 等待闭合会导致哈欠期间面板显示旧计数，且闭合瞬间掉帧会丢失该次事件。
    // in_yawn_ 保证一次哈欠只记一次。
    if (mouth_open) {
      mar_run_sec_ += dt;
      mar_gap_sec_ = 0.f;
      if (!in_yawn_ && mar_run_sec_ >= p_.mar_min_sec) {
        yawn_times_.push_back(t_sec);
        in_yawn_ = true;
      }
    } else {
      mar_gap_sec_ += dt;
      // 中断容忍 0.35 秒：张嘴时关键点抖动会使 MAR 短暂低于阈值，
      // 容忍过窄会把一次哈欠切成数段，累计时长无法达到门槛。
      if (mar_gap_sec_ > 0.35f) {
        mar_run_sec_ = 0.f;
        in_yawn_ = false;
      }
    }
    while (!yawn_times_.empty() && t_sec - yawn_times_.front() > p_.window_sec) {
      yawn_times_.pop_front();
    }
  }

  // 分子为已确认闭眼的总时长，分母为固定窗口时长，不随已积累时长缩小，
  // 避免会话开头数秒的闭眼把比例直接顶满。
  float closed_time = 0.f, hist_time = 0.f;
  for (const auto& e : hist_) {
    hist_time += e.dt;
    if (e.counted) closed_time += e.dt;
  }
  v.perclos = std::min(1.f, closed_time / std::max(p_.window_sec, 1.f));
  v.closed_sec = closed_sec_;
  v.yawn_count = static_cast<int>(yawn_times_.size());
  v.blink_count = static_cast<int>(blink_times_.size());
  v.yawn_run_sec = mar_run_sec_;   // 哈欠累计状态，用于诊断计数异常
  // 换算为次/分；会话不足一个窗口时按已有时长外推，避免开头恒为 0。
  {
    const float span = std::min(std::max(sess_sec_, 1.f), p_.blink_window_sec);
    v.blink_per_min = static_cast<float>(v.blink_count) * 60.f / span;
  }
  v.window_full = (hist_time >= p_.window_sec * 0.5f);

  // ---------- 6. 分级 ----------
  // 超过 PERCLOS 阈值仅是必要条件，还需持续时间达到 hold 阈值才升级，
  // 阈值附近的正常波动不应导致等级变化。
  if (valid) {
    alarm_sec_ = (v.perclos >= p_.perclos_alarm) ? (alarm_sec_ + dt) : 0.f;
    warn_sec_ = (v.perclos >= p_.perclos_warn) ? (warn_sec_ + dt) : 0.f;
  }

  int level = 0;
  if (closed_sec_ >= p_.level3_sec) {
    level = 3;
  } else if (alarm_sec_ >= p_.perclos_alarm_hold_sec) {
    level = 3;
  } else if (closed_sec_ >= p_.level2_sec) {
    level = 2;
  } else if (warn_sec_ >= p_.perclos_warn_hold_sec) {
    level = 2;
  } else if (closed_sec_ >= p_.microsleep_sec) {
    level = 1;
  }
  // 哈欠按 Euro NCAP F-05 只记录不报警，故此处不参与分级

  // ---------- 7. 报警保持：升级立即生效，降级须满足 p_.hold_sec ----------
  if (level > hold_level_) {
    hold_level_ = level;
    hold_t_ = t_sec;
  } else if (level < hold_level_) {
    if (t_sec - hold_t_ < p_.hold_sec[hold_level_]) {
      level = hold_level_;   // 保持期内不允许降级
    } else {
      hold_level_ = level;
      hold_t_ = t_sec;
    }
  }

  static const char* kConclusion[4] = {"NORMAL DRIVING", "TAKE A REST", "REST SOON",
                                       "STOP NOW"};
  v.level = level;
  v.conclusion = kConclusion[level];
  return v;
}

}  // namespace dms
