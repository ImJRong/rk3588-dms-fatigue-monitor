// 实现 geo_judge.hpp：EAR/MAR/头姿测量、校准质检、疲劳与分心状态机。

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

// ---- 12 点刚性姿态 ----
// 选点已经人工用编号图核对过：
//   眼角：35(左外) 39(左内) 89(右内) 93(右外)
//   眉毛：50(左眉头) 49(左眉中) 102(右眉头) 104(右眉中)
//   鼻子：73(鼻梁上) 74(鼻梁中) 86(鼻尖) 80(鼻底)
// 实测去掉眉毛只留 8 点后 PnP 抖动和极端值都变大（三组视频 p99 跳变 6~19°、pitch p99 高 7~13°），
// 所以保留 12 点；眉毛受表情影响的问题留给多点 PnP 的中值滤波吸收。
// 3D 模板为通用成年人脸比例（mm），坐标系：X 向右、Y 向上、Z 朝向摄像头（鼻尖为原点）。
// 属通用模板，不绑定某个人；个体差异靠校准时扣零点。
const int kPoseIdx[12] = {35, 39, 89, 93, 50, 49, 102, 104, 73, 74, 86, 80};
const double kPoseModel[12][3] = {
    // 眼角（外眼角略向后收，内眼角在眼平面上）
    {-45.0, 29.0, -24.0},
    {-19.0, 29.0, -20.0},
    {19.0, 29.0, -20.0},
    {45.0, 29.0, -24.0},
    // 眉毛（眉头略低于眉中，眉弓略靠前）
    {-11.5, 51.0, -18.0},
    {-34.0, 55.0, -18.0},
    {11.5, 51.0, -18.0},
    {34.0, 55.0, -18.0},
    // 鼻子（鼻梁到鼻尖向前突出，鼻底在鼻尖后下方）
    {0.0, 23.0, -12.0},
    {0.0, 11.0, -8.0},
    {0.0, 0.0, 0.0},
    {0.0, -14.0, -8.0},
};
// 重投影误差上限（192 裁剪坐标像素）。超过说明点位与模板几何对不上，
// 姿态不可信，按“姿态不可测”判无效。先用宽松值，后续按正常帧分布收紧。
constexpr float kPoseMaxRms = 10.0f;
// 单根眉毛点重投影误差超过该值，说明刘海/皱眉把点带偏了：
// 整组眉毛退出，改用 4 眼角 + 4 鼻点继续解算（8 点结果抖动更大，平滑窗口会自动加长）。
constexpr float kBrowOutlierPx = 6.0f;
// 眼部关键点几何崩坏时眼宽会明显缩小/两侧比例失衡，按不可测处理。
constexpr float kEyeMinWidthPx = 4.0f;      // 192 裁剪空间约 1 个像素的 4 倍
constexpr float kEyeWidthRatioMin = 0.35f;  // 小眼宽 / 大眼宽，侧脸 45° 仍高于此值

// 计算重投影 RMS，同时返回单点误差（用于判断眉毛是否被带偏）。
float proj_rms(const std::vector<cv::Point3f>& obj, const std::vector<cv::Point2f>& img,
               const cv::Mat& rvec, const cv::Mat& tvec, const cv::Mat& cam,
               const cv::Mat& dist, std::vector<float>* per_point = nullptr) {
  std::vector<cv::Point2f> proj;
  cv::projectPoints(obj, rvec, tvec, cam, dist, proj);
  double sum2 = 0.0;
  if (per_point) per_point->resize(obj.size());
  for (size_t i = 0; i < obj.size(); ++i) {
    const double dx = proj[i].x - img[i].x;
    const double dy = proj[i].y - img[i].y;
    const double e2 = dx * dx + dy * dy;
    sum2 += e2;
    if (per_point) (*per_point)[i] = static_cast<float>(std::sqrt(e2));
  }
  return static_cast<float>(std::sqrt(sum2 / static_cast<double>(obj.size())));
}

// 由旋转向量拆 pitch/yaw/roll。模板坐标是 X右/Y上/Z朝摄像头，
// 相机坐标是 X右/Y下/Z朝前，两者相差绕 X 轴 180°。
// 正 pitch = 低头（鼻尖向下），正 yaw = 脸朝画面右转，正 roll = 画面右侧脸下沉。
void pose_angles(const cv::Mat& rvec, float& pitch, float& yaw, float& roll) {
  cv::Mat rmat;
  cv::Rodrigues(rvec, rmat);
  const double c22 = -rmat.at<double>(2, 2);
  // pitch/yaw 取鼻尖朝向向量，本来就不受绕脸轴歪头影响
  pitch = static_cast<float>(std::atan2(rmat.at<double>(1, 2), c22) * 180.0 / CV_PI);
  yaw = static_cast<float>(std::atan2(rmat.at<double>(0, 2), c22) * 180.0 / CV_PI);

  // roll：把脸部右方向向量投影到“与鼻尖朝向垂直的水平/竖直基准”上
  const double fx = rmat.at<double>(0, 2);   // 鼻尖朝向（相机坐标，Z朝前、Y朝下）
  const double fy = rmat.at<double>(1, 2);
  const double fz = rmat.at<double>(2, 2);
  const double fn = std::sqrt(fx * fx + fy * fy + fz * fz);
  if (fn < 1e-6) {
    roll = 0.f;
    return;
  }
  const double nx = fx / fn, ny = fy / fn, nz = fz / fn;
  // 相机上方向 up=(0,-1,0)；right_ref = up × nose
  double rx = -nz, ry = 0.0, rz = nx;  // (0,-1,0) × (nx,ny,nz)
  const double rn = std::sqrt(rx * rx + ry * ry + rz * rz);
  if (rn < 1e-6) {
    roll = 0.f;
    return;
  }
  rx /= rn; ry /= rn; rz /= rn;
  // up_ref = nose × right_ref
  const double ux = ny * rz - nz * ry;
  const double uy = nz * rx - nx * rz;
  const double uz = nx * ry - ny * rx;
  // 脸部右方向（模板 X 轴）在相机坐标中的向量 = rmat 第 0 列
  const double vx = rmat.at<double>(0, 0);
  const double vy = rmat.at<double>(1, 0);
  const double vz = rmat.at<double>(2, 0);
  const double proj_r = vx * rx + vy * ry + vz * rz;
  const double proj_u = vx * ux + vy * uy + vz * uz;
  roll = static_cast<float>(std::atan2(-proj_u, proj_r) * 180.0 / CV_PI);
}

// 二维几何姿态：不再用 12 点 PnP 反推 3D 旋转（近共面点 + 通用模板导致 pitch 严重不稳）。
// 只取最稳的 4 个眼角 + 鼻尖：
//   1) 用左右眼中心连线作为脸部横轴，自动扣掉歪头 roll；
//   2) 鼻尖相对两眼中心在横轴上的偏移 / 瞳距 → 左右转头 yaw；
//   3) 鼻尖相对两眼中心在横轴垂直方向上的偏移 / 瞳距 → 抬头低头 pitch；
// 换算比例取人脸模板的“鼻尖前突 22mm / 瞳距 64mm”，只保证相对自然坐姿的变化稳定，
// 不再依赖焦距、相机标定和通用 3D 模板的深度解算。
bool calc_head_pose(const float pts[kLandmarkNum][2], float,
                    float& pitch, float& yaw, float& roll, float& rms, int& used) {
  auto mid_x = [&](int a, int b) { return 0.5f * (pts[a][0] + pts[b][0]); };
  auto mid_y = [&](int a, int b) { return 0.5f * (pts[a][1] + pts[b][1]); };
  const float lx = mid_x(35, 39), ly = mid_y(35, 39);   // 画面左眼中心
  const float rx = mid_x(89, 93), ry = mid_y(89, 93);   // 画面右眼中心
  const float dx = rx - lx, dy = ry - ly;
  const float ipd = std::sqrt(dx * dx + dy * dy);
  if (ipd < 10.f) return false;                          // 眼睛太小/点位崩坏

  // 脸部坐标系：u 沿眼连线向右，v 沿其垂直方向向下；歪头时跟着一起转，不串扰
  const float ux = dx / ipd, uy = dy / ipd;
  const float vx = -uy, vy = ux;
  const float emx = 0.5f * (lx + rx), emy = 0.5f * (ly + ry);
  const float nx = pts[86][0] - emx, ny = pts[86][1] - emy;  // 鼻尖 86
  const float ox = (nx * ux + ny * uy) / ipd;                // 横向偏移/瞳距
  const float oy = (nx * vx + ny * vy) / ipd;                // 纵向偏移/瞳距
  if (std::fabs(ox) > 2.5f || std::fabs(oy) > 2.5f) return false;

  // 模板比例：鼻尖比眼平面靠前 22mm，鼻尖在眼线下方 29mm，双眼中心距 64mm
  const float kDepth = 22.0f / 64.0f;
  const float neutralY = 29.0f / 64.0f;
  yaw = static_cast<float>(std::atan2(ox / kDepth, 1.0f) * 180.0 / CV_PI);
  pitch = static_cast<float>(std::atan2((oy - neutralY) / kDepth, 1.0f) * 180.0 / CV_PI);
  roll = static_cast<float>(std::atan2(dy, dx) * 180.0 / CV_PI);
  rms = 0.f;
  used = 12;
  return true;
}

// One Euro 自适应低通：速度越快截止频率越高，静止时压低噪声、动头时减少滞后
template <typename S>
float one_euro(float x, float dt, float min_cutoff, float beta, S& s) {
  if (!s.init) {
    s.init = true; s.x = x; s.dx = 0.f;
    return x;
  }
  auto alpha = [&](float cutoff) {
    const float tau = 1.f / (2.f * 3.14159265f * cutoff);
    return 1.f / (1.f + tau / dt);
  };
  const float d = (x - s.x) / dt;
  const float d_hat = s.dx + alpha(1.0f) * (d - s.dx);
  const float cutoff = min_cutoff + beta * std::fabs(d_hat);
  const float x_hat = s.x + alpha(cutoff) * (x - s.x);
  s.x = x_hat; s.dx = d_hat;
  return x_hat;
}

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

void GeoJudge::advance_distract_pause(float dt) {
  off_dir_ = 0;
  distract_pause_sec_ += dt;
  const float pause_tol = std::max(0.35f, p_.blink_max_sec);
  if (distract_pause_sec_ > pause_tol) {
    distract_run_sec_ = 0.f;
    distract_gap_sec_ = 0.f;
    distract_dir_ = 0;
  }
}

void GeoJudge::advance_invalid_gap(float dt) {
  invalid_gap_sec_ += dt;
  // 缺测期间不结算眨眼：打断「闭→睁」沿，避免跨丢帧误计一次眨眼
  closed_prev_ = false;
  closed_run_sec_ = 0.f;
  if (closed_sec_ > 0.f) {
    closed_gap_sec_ += dt;
    if (closed_gap_sec_ > 0.60f) {
      closed_sec_ = 0.f;
      closed_gap_sec_ = 0.f;
      promoted_ = false;
    }
  }
  mar_gap_sec_ += dt;
  if (mar_gap_sec_ > 0.35f) {
    mar_run_sec_ = 0.f;
    in_yawn_ = false;
  }
  if (invalid_gap_sec_ > 0.60f) {
    closed_sec_ = 0.f;
    closed_gap_sec_ = 0.f;
    promoted_ = false;
    warn_sec_ = 0.f;
    alarm_sec_ = 0.f;
  }
}

void GeoJudge::on_invalid_frame(float t_sec) {
  const float raw_dt = (last_t_ >= 0.f) ? (t_sec - last_t_) : 1.f / fps_;
  // 丢帧可能好几秒，上限放宽到 1s，确保足以跨过暂停/眨眼容忍阈值；
  // 不把几秒的不可观测时间算成有效偏转。
  const float dt = std::min(std::max(raw_dt, 0.005f), 1.0f);
  last_t_ = t_sec;
  advance_distract_pause(dt);
  advance_invalid_gap(dt);
}

float GeoJudge::calc_ear(const float pts[kLandmarkNum][2], const EyeSixIdx& e) {
  const float dx = pts[e.corner_r][0] - pts[e.corner_l][0];
  const float dy = pts[e.corner_r][1] - pts[e.corner_l][1];
  const float w = std::sqrt(dx * dx + dy * dy);
  if (w < 1.f) return -1.f;

  // 沿“垂直于眼角连线”的方向量上下睑开合，而不是直接用图像 y 差：
  // 歪头时眼角连线是斜的，直接取 y 差会把眼宽投影进去导致 EAR 失真。
  const float nx = -dy / w, ny = dx / w;
  auto proj = [&](int idx) { return pts[idx][0] * nx + pts[idx][1] * ny; };
  const float h1 = std::max(0.f, proj(e.dn_l) - proj(e.up_l));
  const float h2 = std::max(0.f, proj(e.dn_r) - proj(e.up_r));
  return 0.5f * (h1 + h2) / w;
}

float GeoJudge::calc_eye_width(const float pts[kLandmarkNum][2], const EyeSixIdx& e) {
  const float dx = pts[e.corner_r][0] - pts[e.corner_l][0];
  const float dy = pts[e.corner_r][1] - pts[e.corner_l][1];
  return std::sqrt(dx * dx + dy * dy);
}

float GeoJudge::calc_mar(const float pts[kLandmarkNum][2]) {
  // 嘴轴取两个嘴角 52 / 61，嘴高沿嘴轴的垂直方向量。
  // 原来用 x 范围/y 范围，歪头时横向嘴宽会投影进竖向，MAR 被假性放大成打哈欠。
  const float dx = pts[61][0] - pts[52][0];
  const float dy = pts[61][1] - pts[52][1];
  const float w = std::sqrt(dx * dx + dy * dy);
  if (w < 1.f) return -1.f;

  const float nx = -dy / w, ny = dx / w;
  auto proj = [&](int idx) { return pts[idx][0] * nx + pts[idx][1] * ny; };
  float p_top = 1e9f, p_bot = -1e9f;
  for (int i = kLipUpFirst; i <= kLipUpLast; ++i) p_top = std::min(p_top, proj(i));
  for (int i = kLipDnFirst; i <= kLipDnLast; ++i) p_bot = std::max(p_bot, proj(i));

  return std::max(0.f, (p_bot - p_top) / w);
}

GeoJudge::CalibResult GeoJudge::calibrate_now() {
  if (recent_.size() < 15) return CALIB_NO_FACE;

  std::deque<float> ears, pitches, yaws, rolls;
  for (const auto& sp : recent_) {
    ears.push_back(sp.ear);
    pitches.push_back(sp.pitch);
    yaws.push_back(sp.yaw);
    rolls.push_back(sp.roll);
  }

  // 基线取 p90：中位数会被偶发半闭帧拉低，最大值受单帧噪声影响。
  const float p90 = percentile_of(ears, 0.90f);
  const float pitch_med = median_of(pitches);
  const float yaw_med = median_of(yaws);
  const float roll_med = median_of(rolls);
  last_calib_pitch_ = pitch_med;
  last_calib_yaw_ = yaw_med;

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

  // 质检 4：头部必须正对摄像头且稳定。只取中位数不检查朝向，
  // 校准瞬间歪头/低头会把零点定歪，之后正常平视也被算成 DOWN。
  if (std::fabs(yaw_med) > p_.calib_yaw_max_deg ||
      std::fabs(pitch_med) > p_.calib_pitch_max_deg) {
    return CALIB_NOT_FORWARD;
  }
  const float pitch_jit =
      percentile_of(pitches, 0.90f) - percentile_of(pitches, 0.10f);
  const float yaw_jit =
      percentile_of(yaws, 0.90f) - percentile_of(yaws, 0.10f);
  if (pitch_jit > p_.calib_pose_jitter_max_deg ||
      yaw_jit > p_.calib_pose_jitter_max_deg) {
    return CALIB_UNSTABLE;
  }

  apply_calibration(p90, pitch_med, yaw_med, roll_med);
  return CALIB_OK;
}

void GeoJudge::apply_default_calib() {
  use_default_calib_ = true;
  apply_calibration(p_.default_ear_base, 0.f, 0.f, 0.f);
}

void GeoJudge::apply_calibration(float ear_base, float pitch_zero, float yaw_zero,
                                 float roll_zero) {
  ear_base_ = ear_base;
  pitch_zero_ = pitch_zero;
  yaw_zero_ = yaw_zero;
  roll_zero_ = roll_zero;
  calibrated_ = true;
  recent_.clear();
  // 清掉校准前的平滑状态，避免把旧姿势带到新零点上
  pitch_f_.init = false;
  yaw_f_.init = false;
  roll_f_.init = false;
  smooth_pitch_abs_ = pitch_zero_;
  smooth_yaw_abs_ = yaw_zero_;
  smooth_roll_abs_ = roll_zero_;
  last_pose_t_ = -1.f;
  pose_jump_hold_ = 0;
  has_smooth_pose_ = true;
  pose_fallback_ = false;
  off_dir_ = 0;
  distract_dir_ = 0;
  distract_run_sec_ = 0.f;
  distract_gap_sec_ = 0.f;
  distract_pause_sec_ = 0.f;
  invalid_gap_sec_ = 0.f;
}

void GeoJudge::reset_calib() {
  last_t_ = -1.f;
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
  dist_hist_.clear();
  distract_run_sec_ = 0.f;
  distract_gap_sec_ = 0.f;
  distract_pause_sec_ = 0.f;
  invalid_gap_sec_ = 0.f;
  distract_dir_ = 0;
  off_dir_ = 0;

  // 启动时启用了默认基线就回到默认基线，否则清空并回到未校准
  if (use_default_calib_) {
    apply_calibration(p_.default_ear_base, 0.f, 0.f, 0.f);
  } else {
    calibrated_ = false;
    ear_base_ = 0.f;
    pitch_zero_ = 0.f;
    yaw_zero_ = 0.f;
    roll_zero_ = 0.f;
    pitch_f_.init = false;
    yaw_f_.init = false;
    roll_f_.init = false;
    smooth_pitch_abs_ = 0.f;
    smooth_yaw_abs_ = 0.f;
    smooth_roll_abs_ = 0.f;
    last_pose_t_ = -1.f;
    pose_jump_hold_ = 0;
    has_smooth_pose_ = false;
    pose_fallback_ = false;
    recent_.clear();
  }
}

FrameVerdict GeoJudge::update(float t_sec, const Face& face,
                              const float pts[kLandmarkNum][2], int img_w, int img_h,
                              const float* ext_pose, bool ext_pose_hold) {
  FrameVerdict v;

  // ---------- 1. 测量 ----------
  const float e_l = calc_ear(pts, kEyeSixLeft);
  const float e_r = calc_ear(pts, kEyeSixRight);
  const float w_l = calc_eye_width(pts, kEyeSixLeft);
  const float w_r = calc_eye_width(pts, kEyeSixRight);
  const float mar = calc_mar(pts);
  float pitch_abs = 0.f, yaw_abs = 0.f, roll_abs = 0.f, pose_rms = 999.f;
  int pose_used = 0;
  // 相机焦距：若配置了水平视场角，就按本帧人脸裁剪边长换算裁剪空间的 f；
  // 未配置时保持旧的 f=192 近似。
  float f_crop = 192.f;
  if (p_.cam_hfov_deg > 1.f && img_w > 0) {
    const float side = std::max(face.box.width, face.box.height) * 1.5f;
    if (side > 1.f) {
      const double f_orig = 0.5 * img_w / std::tan(p_.cam_hfov_deg * 3.14159265 / 360.0);
      f_crop = static_cast<float>(f_orig * 192.0 / side);
      f_crop = std::min(std::max(f_crop, 80.f), 600.f);
    }
  }
  // 外部 WHENet 姿态优先；未提供时退回内置二维几何姿态。
  bool posed = false;
  if (ext_pose != nullptr) {
    pitch_abs = ext_pose[0];
    yaw_abs = ext_pose[1];
    roll_abs = ext_pose[2];
    pose_rms = 0.f;
    pose_used = 12;
    posed = true;
  } else {
    posed = calc_head_pose(pts, f_crop, pitch_abs, yaw_abs, roll_abs,
                           pose_rms, pose_used);
  }
  const bool pose_consistent = posed;

  // 眼部关键点几何检查：眼宽过小，或两眼宽度比例失衡。
  // 眼部遮挡检测已暂时移除，2d106 在遮挡时仍会硬输出点位，这里只拦截明显崩坏的几何。
  const float eye_w_min = std::min(w_l, w_r);
  const float eye_w_max = std::max(w_l, w_r);
  const bool eye_geom_ok =
      eye_w_min >= kEyeMinWidthPx &&
      (eye_w_max <= 1e-3f || eye_w_min / eye_w_max >= kEyeWidthRatioMin);

  // 有效性只判断「这一帧能不能测」：眼宽/嘴宽过小（calc_ear/calc_mar 返回 -1）或姿态解算失败才算缺测。
  // 闭眼时上下睑合拢，EAR 可以为 0，这是有效测量结果，不能当成无效帧。
  const bool raw_meas_ok = (e_l >= 0.f && e_r >= 0.f && mar >= 0.f && posed);
  const bool meas_ok = raw_meas_ok && eye_geom_ok;
  if (raw_meas_ok) {
    v.ear_l = e_l;
    v.ear_r = e_r;
    v.ear = 0.5f * (e_l + e_r);
    v.mar = mar;
  }

  // ---------- 1.5 姿态平滑 ----------
  // One Euro：静止时压低逐帧噪声，转头越快截止频率越高、减少滞后；
  // 单帧大跳变先压住，连续 3 个新姿态都跳才认为是真实快速转头并重新锁定。
  // （WHENet 在打哈欠/大张嘴帧会偶发 yaw 几十度的单帧/双帧误判，3 次确认可挡住。）
  // 必须用 ext_pose 指针判断外部位姿：2D 几何回退的 calc_head_pose 也返回 used=12，
// 不能靠 pose_used 区分，否则回退模式会绕过眼睛有效性检查、滤波切换也失效。
  const bool ext_pose_ok = (ext_pose != nullptr);
  const bool pose_fallback = !ext_pose_ok;
  // 头姿和眼睛测量解耦：WHENet 看整张脸，闭眼时仍能给出头姿；
  // 只有退回 2D 关键点几何解算时，才需要眼部关键点本身可信。
  const bool pose_quality_ok =
      pose_consistent && face.score >= 0.5f &&
      (ext_pose_ok
           ? (std::isfinite(pitch_abs) && std::isfinite(yaw_abs) && std::isfinite(roll_abs))
           : (meas_ok && v.ear <= p_.ear_max));
  const bool pose_ok = pose_quality_ok;
  if (pose_ok && !ext_pose_hold) {
    if (pose_fallback != pose_fallback_) {
      pitch_f_.init = yaw_f_.init = roll_f_.init = false;
      last_pose_t_ = -1.f;
      pose_jump_hold_ = 0;
      pose_fallback_ = pose_fallback;
    }
    const float dtp = last_pose_t_ >= 0.f
                          ? std::min(std::max(t_sec - last_pose_t_, 0.005f), 0.2f)
                          : 1.f / fps_;
    const bool jump = has_smooth_pose_ &&
                      (std::fabs(pitch_abs - smooth_pitch_abs_) > 25.f ||
                       std::fabs(yaw_abs - smooth_yaw_abs_) > 25.f ||
                       std::fabs(roll_abs - smooth_roll_abs_) > 30.f);
    const float min_cut = pose_fallback ? 1.6f : 2.2f;
    const float beta = pose_fallback ? 0.04f : 0.06f;
    if (!jump || pose_jump_hold_ >= 2) {
      smooth_pitch_abs_ = one_euro(pitch_abs, dtp, min_cut, beta, pitch_f_);
      smooth_yaw_abs_ = one_euro(yaw_abs, dtp, min_cut, beta, yaw_f_);
      smooth_roll_abs_ = one_euro(roll_abs, dtp, min_cut, beta, roll_f_);
      last_pose_t_ = t_sec;
      pose_jump_hold_ = 0;
      has_smooth_pose_ = true;
    } else {
      ++pose_jump_hold_;  // 前两次大跳变不采纳，等连续 3 个新姿态确认
    }
  }
  if (has_smooth_pose_) {
    v.pitch = smooth_pitch_abs_ - pitch_zero_;
    v.yaw = smooth_yaw_abs_ - yaw_zero_;
    v.roll = smooth_roll_abs_ - roll_zero_;
  } else {
    v.pitch = 0.f;
    v.yaw = 0.f;
    v.roll = 0.f;
  }
  // 只要本帧头姿可信且已有平滑结果，就标为可显示；不因闭眼而清零。
  v.pose_valid = has_smooth_pose_ && pose_ok;

  // ---------- 2. 校准：等待人工确认 ----------
  // 只缓存眼睛睁开且姿态可信的帧；闭眼帧混进来会把 EAR 基线和零点带偏。
  if (pose_ok && raw_meas_ok && eye_geom_ok && v.ear <= p_.ear_max) {
    recent_.push_back({t_sec, v.ear, pitch_abs, yaw_abs, roll_abs});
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

  // 有效性门控：只保留「能不能测」的判据。
  //   - EAR 下限不再参与：闭眼 EAR 本来就是 0~0.02，用它当门控会把真实闭眼帧判成无效；
  //   - 左右眼差异不再参与：小 EAR 时 0.012 与 0.004 的相对差已超 50%，
  //     但绝对差只有零点几个像素，是测量噪声不是遮挡。遮挡交给后续专用检测处理；
  //   - EAR 上限只作关键点几何自洽的粗检（上下睑颠倒导致 EAR 异常大）。
  const bool ok_ear =
      raw_meas_ok && eye_geom_ok && v.ear >= 0.f && v.ear <= p_.ear_max;
  // 姿态可信度：只有重投影误差过大（点位与模板几何对不上、解算不可信）才算姿态不可测。
  // 角度大本身不是“无效”——那说明人脸仍可观测，只是转头/低头了，应交给分心指标统计。
  const bool valid = raw_meas_ok && eye_geom_ok && face.score >= 0.5f &&
                     ok_ear && pose_consistent;

  // 记录无效帧的首要原因，便于统计无效帧构成（全部为可观测性原因）。
  if (!valid) {
    if (!raw_meas_ok) {
      v.invalid_reason = 1;        // 关键点/几何缺失（眼宽或嘴宽过小、姿态解算失败）
    } else if (!eye_geom_ok || !ok_ear) {
      v.invalid_reason = 4;        // 眼部关键点几何崩坏（眼宽异常/比例失衡/EAR超限）
    } else if (face.score < 0.5f) {
      v.invalid_reason = 2;        // 检测置信度低
    } else {
      v.invalid_reason = 5;        // 姿态不可信（重投影误差过大）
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
  const float raw_dt = (last_t_ >= 0.f) ? (t_sec - last_t_) : 1.f / fps_;
  float dt = std::min(std::max(raw_dt, 0.005f), 0.20f);
  // 长时间无帧（卡顿/断流）后第一帧恢复：先按不可观测空档结算旧进度，
  // 不能让 clamped dt=0.2s 把丢帧前的 2.8s 偏转直接续到 3s 报警。
  if (raw_dt > 0.60f) {
    advance_distract_pause(raw_dt);
    advance_invalid_gap(raw_dt);
  }
  last_t_ = t_sec;
  if (valid) {
    invalid_gap_sec_ = 0.f;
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
  } else {
    // 无效帧也推进连续疲劳/哈欠计时，丢弃跨缺测的旧连续状态
    advance_invalid_gap(dt);
  }

  // ---------- 5.5 分心统计：头部偏离前方（独立指标，不并入 PERCLOS/疲劳分级）----------
  // 只在“有效 + 清醒睁眼 + 非张嘴”帧统计：打哈欠会抬头闭眼，
  // 不能把打哈欠算成抬头分心。
  const bool distract_eligible = valid && v.state == GEO_ALERT && !mouth_open;
  // 角度方向映射：1=左转 2=右转 3=低头 4=抬头（与显示口径一致）
  auto pick_dir = [](float yaw, float pitch, float yaw_thr, float pitch_thr) {
    if (std::fabs(yaw) >= yaw_thr) return (yaw > 0.f) ? 1 : 2;
    if (std::fabs(pitch) >= pitch_thr) return (pitch > 0.f) ? 3 : 4;
    return 0;
  };
  // 当前方向在“退出阈值”以上才保持，避免阈值附近来回翻转
  auto dir_valid = [](int d, float yaw, float pitch, float yaw_thr, float pitch_thr) {
    switch (d) {
      case 1: return yaw >= yaw_thr;
      case 2: return yaw <= -yaw_thr;
      case 3: return pitch >= pitch_thr;
      case 4: return pitch <= -pitch_thr;
      default: return false;
    }
  };
  const float margin = std::max(0.f, p_.distract_start_deg - p_.distract_exit_deg);
  const float yaw_exit = std::max(0.f, p_.yaw_distract_deg - margin);
  const float pitch_exit = std::max(0.f, p_.pitch_distract_deg - margin);

  if (distract_eligible) {
    distract_pause_sec_ = 0.f;
    // 轻度偏离显示：进入用起算角，退出用回差值。
    if (!dir_valid(off_dir_, v.yaw, v.pitch, p_.distract_exit_deg,
                   p_.distract_exit_deg)) {
      off_dir_ = pick_dir(v.yaw, v.pitch, p_.distract_start_deg,
                          p_.distract_start_deg);
    }
    const bool off_forward = (off_dir_ != 0);

    // 大角度方向：当前方向在回差内保持；否则必须重新达到完整阈值才进入。
    const int cur_dir =
        dir_valid(distract_dir_, v.yaw, v.pitch, yaw_exit, pitch_exit)
            ? distract_dir_
            : pick_dir(v.yaw, v.pitch, p_.yaw_distract_deg, p_.pitch_distract_deg);
    dist_hist_.push_back({t_sec, dt, off_forward});
    while (!dist_hist_.empty() && t_sec - dist_hist_.front().t > p_.distract_window_sec) {
      dist_hist_.pop_front();
    }

    if (cur_dir != 0) {
      // 同方向继续累计；方向变了从本帧重新计时
      distract_run_sec_ =
          (distract_dir_ == cur_dir && distract_run_sec_ > 0.f) ? (distract_run_sec_ + dt)
                                                                 : dt;
      distract_dir_ = cur_dir;
      distract_gap_sec_ = 0.f;
    } else {
      distract_gap_sec_ += dt;
      if (distract_gap_sec_ > 0.35f) {
        distract_run_sec_ = 0.f;
        distract_dir_ = 0;
      }
    }
  } else {
    // 闭眼/张嘴/无效帧不计入偏转时长，但一次正常眨眼（最长 blink_max_sec）
    // 不应把已累计的进度清零：先冻结进度，超过一个眨眼时长还没恢复才清零。
    // 长时间闭眼、持续哈欠仍会清零，避免把疲劳状态算成分心。
    advance_distract_pause(dt);
  }
  {
    float off_time = 0.f, mon_time = 0.f;
    for (const auto& e : dist_hist_) {
      mon_time += e.dt;
      if (e.off) off_time += e.dt;
    }
    v.distraction_ratio = mon_time > 1e-3f ? std::min(1.f, off_time / mon_time) : 0.f;
  }
  v.distract_sec = distract_run_sec_;
  v.distract_dir = (distract_run_sec_ > 0.f) ? distract_dir_ : off_dir_;
  v.distract_alert = (distract_run_sec_ >= p_.distract_hold_sec);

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
  // 眼部关键点不可用或姿态不可信时明确显示“无法测量”，不能继续挂正常或旧报警结论。
  if (!valid) {
    v.level = 0;
    v.distract_alert = false;
    v.conclusion = "CANNOT MEASURE";
  } else {
    v.conclusion = kConclusion[level];
  }
  return v;
}

}  // namespace dms
