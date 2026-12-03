// 几何判据疲劳判定
//
// 不使用分类模型，改为测量 EAR、MAR 与头部姿态后按规则分级。
// 相比分类方案：输出为连续量，可解释、可逐项排查；换人只需重新校准基线，无需训练。
//
// 判定顺序固定，不可调换：
//   1. 门控        不通过返回 INVALID，本帧不计入任何统计
//   2. MAR 超阈值  → YAWN
//   3. EAR 超阈值  → CLOSED
//   4. 其余        → ALERT
// 先判嘴后判眼：打哈欠时眼睛通常也是闭的，顺序颠倒会把哈欠计为闭眼。
//
// 参数与推导见 docs/geometric_rules.md，此处仅列实现约定。

#ifndef DMS_GEO_JUDGE_HPP
#define DMS_GEO_JUDGE_HPP

#include <deque>

#include <opencv2/core.hpp>

#include "face_detector.hpp"
#include "face_landmark.hpp"

namespace dms {

// 瞬时状态（这一帧看到什么）
enum GeoState {
  GEO_ALERT = 0,    // 清醒
  GEO_CLOSED = 1,   // 闭眼
  GEO_YAWN = 2,     // 张嘴
  GEO_INVALID = 3,  // 无法判定（没脸 / 侧脸 / 关键点异常）
  GEO_CALIB = 4,    // 校准中
};

// 单帧判定与累计状态，包含显示所需的一切
struct FrameVerdict {
  // ---- 测量值 ----
  float ear = 0.f;      // 双眼平均 EAR
  float ear_l = 0.f;
  float ear_r = 0.f;
  float mar = 0.f;      // 嘴巴张合比
  float pitch = 0.f;    // 相对校准零点的俯仰角（度，负为低头）
  float yaw = 0.f;      // 相对校准零点的偏航角（度）

  // ---- 瞬时状态 ----
  int state = GEO_INVALID;

  // ---- 时序累计 ----
  float perclos = 0.f;      // 窗口内闭眼时长占比 0~1（按时间统计，非帧数）
  float closed_sec = 0.f;   // 当前连续闭眼秒数
  int yawn_count = 0;       // 窗口内哈欠次数（只记录，不参与报警）
  int blink_count = 0;      // 窗口内眨眼次数
  float yawn_run_sec = 0.f; // 当前连续张嘴累计时长（诊断用）
  int invalid_reason = 0;   // 无效帧原因：0=有效 1=解算 2=置信 3=EAR 4=左右差 5=姿态
  float blink_per_min = 0.f;// 眨眼频率（次/分），疲劳时先升后骤降
  bool window_full = false; // PERCLOS 窗口是否已填满

  // ---- 结论 ----
  int level = 0;                 // 0 正常 / 1 轻度 / 2 中度 / 3 重度
  const char* conclusion = "";   // 给使用者看的结论
};

// 六点式 EAR 的取点表：眼角 2 个 + 上睑 2 个 + 下睑 2 个。
// 索引已用放大标注图核对，并在 244 个样本上验证左右顺序 0 违反。
struct EyeSixIdx {
  int corner_l, corner_r;   // 左眼角、右眼角
  int up_l, up_r;           // 上睑靠左、靠右
  int dn_l, dn_r;           // 下睑靠左、靠右
};

// ---- 判定参数 ----
//
// 默认值与 configs/dms.conf 完全一致：配置文件缺失或某项未写时，行为与发布配置相同。
// 具体取值需按人、按场景调整（眼型、摄像头距离、项目规范不同），故外置到配置文件。
struct JudgeParams {
  float ear_close_ratio = 0.40f;   // 闭眼阈 = 基线 × 0.40
  float ear_open_ratio = 0.75f;    // 睁眼阈 = 基线 × 0.75（回滞退出）
  float ear_min = 0.005f;          // 关键点异常下界（六点式闭眼趋近 0，故取值很低）
  float ear_max = 0.50f;           // 关键点异常上界

  float mar_thr = 0.50f;           // 张嘴阈值
  float mar_min_sec = 1.20f;       // 张嘴持续多久计为一次哈欠

  float microsleep_sec = 2.00f;    // 闭眼多久判 L1（行业通用的微睡眠阈值）
  float level2_sec = 3.00f;        // 闭眼多久升 L2
  float level3_sec = 5.00f;        // 闭眼多久升 L3

  float perclos_warn = 0.15f;      // L2 的 PERCLOS 阈值
  float perclos_alarm = 0.30f;     // L3 的 PERCLOS 阈值
  // 超过阈值后需持续该时长才升级，避免在阈值附近反复跳变
  float perclos_warn_hold_sec = 5.0f;
  float perclos_alarm_hold_sec = 3.0f;

  // 报警保持时长（秒）：升级立即生效，降级必须满足该时长，
  // 否则驾驶员每次睁眼都会撤销报警，画面持续闪烁。
  float hold_sec[4] = {0.0f, 6.0f, 8.0f, 10.0f};

  float window_sec = 60.0f;        // PERCLOS 窗口长度
  float blink_window_sec = 60.0f;  // 眨眼频率统计窗口

  // 闭合时长落在 [blink_min_sec, blink_max_sec] 记为一次眨眼
  float blink_min_sec = 0.08f;
  float blink_max_sec = 0.40f;
  // 闭合达到该时长才计为闭眼并进入 PERCLOS。眨眼只计数、不进窗口，
  // 否则清醒状态每分钟约 20 次眨眼即可使 PERCLOS 超过 10%。
  float close_min_sec = 0.50f;

  // 数据有效性门控（度）。与 Euro NCAP 的分心阈值 30/25 不同：
  // 直接采用会丢弃大量正常低头帧，实测无效帧占比可达 16%。
  float yaw_max = 40.0f;
  float pitch_max = 40.0f;
};

class GeoJudge {
 public:
  // fps 仅用于首帧的 dt 估计，之后按相邻帧时间差计算，换帧率不影响判定。
  // params 为判定阈值，由 configs/dms.conf 加载。
  // 校准不由构造函数完成，需调用 calibrate_now()。
  explicit GeoJudge(float fps, const JudgeParams& params = JudgeParams());

  // 每帧调用一次。
  //
  // t_sec  : 当前时间（秒），由调用方按帧号 / fps 算
  // face   : YuNet 的检测结果（用其中的 box 和 5 个关键点）
  // pts    : FaceLandmark 输出的 106 点，坐标在 192 空间
  // img_w/h: 原图尺寸，用于构造相机内参做 solvePnP
  //
  // 未完成校准时 state 恒为 GEO_CALIB，level 恒为 0。
  FrameVerdict update(float t_sec, const Face& face, const float pts[kLandmarkNum][2],
                      int img_w, int img_h);

  // ---- 手动校准 ----
  // 基线不再由程序自动取「开头若干帧」，而由使用者确认后触发：
  // 自动取样的时机无法控制，恰好闭眼或半睁就会把基线定坏，
  // 之后整段判定都会跟着偏。
  enum CalibResult {
    CALIB_OK = 0,
    CALIB_NO_FACE,          // 有效帧太少（人不在画面里）
    CALIB_EYES_NOT_OPEN,    // 闭眼帧占比过高，或整体太暗
    CALIB_UNSTABLE,         // 关键点抖动过大
  };
  // 用最近约 2 秒的缓存帧做一次校准，返回结果；未通过时不改动既有基线
  CalibResult calibrate_now();
  // 清空校准状态，重新等待人工确认
  void reset_calib();
  int recent_frames() const { return static_cast<int>(recent_.size()); }
  float last_calib_p90() const { return last_p90_; }

  bool calibrated() const { return calibrated_; }
  float ear_base() const { return ear_base_; }
  float ear_close_thr() const { return ear_base_ * p_.ear_close_ratio; }

 private:
  // 六点式 EAR：上下睑各取靠两侧的两个点，量两组垂直间距的均值，再除以眼宽。
  // 与 dlib / MediaPipe 的做法一致，闭眼时上下睑合拢，数值趋近 0。
  // 只依赖该眼 6 个点的索引，更换关键点模型时改 EyeSixIdx 即可。
  static float calc_ear(const float pts[kLandmarkNum][2], const EyeSixIdx& e);
  static float calc_mar(const float pts[kLandmarkNum][2]);
  // 5 点 solvePnP 求头部欧拉角，失败返回 false
  static bool calc_head_pose(const Face& face, int img_w, int img_h, float& pitch,
                             float& yaw);

  float fps_;

  JudgeParams p_;                       // 判定阈值（可由配置文件覆盖）
  bool calibrated_ = false;
  float ear_base_ = 0.f;
  float pitch_zero_ = 0.f;
  float yaw_zero_ = 0.f;
  float sess_sec_ = 0.f;           // 已处理时长，用于把眨眼次数换算成「次/分」
  struct Sample { float t, ear, pitch, yaw; };
  std::deque<Sample> recent_;      // 最近 2 秒的有效帧，供手动校准取样
  float last_p90_ = 0.f;           // 上次校准取样算出的 p90，用于失败时给出实测值
  float last_t_ = -1.f;            // 上一帧时刻，用来算真实帧间隔


  // PERCLOS 按「时间」统计而不是数帧：摄像头帧率会漂（标称 30、实际 27~29），
  // 按帧数算会让分母与实际时长脱节，掉帧越重低估越多。
  struct HistEnt {
    float t;        // 该帧时刻
    float dt;       // 该帧占用的时长
    bool closed;    // 该帧是否为闭眼
    bool counted;   // 是否已确认为「闭眼」并计入统计（跨过最短持续时长）
  };
  std::deque<HistEnt> hist_;
  std::deque<float> ear_buf_;      // 最近若干帧的原始 EAR，用于中值滤波
  float closed_gap_sec_ = 0.f;     // 连续闭眼计时里的短暂中断，累计超过容忍值才清零
  float ep_start_t_ = 0.f;   // 本次连续闭眼的起始时刻，用于回溯记账
  bool promoted_ = false;    // 本次闭眼是否已通过最短时长判定
  float closed_sec_ = 0.f;         // 连续闭眼时长
  bool closed_state_ = false;      // 回滞状态：当前是否判定为"闭眼"
  float closed_run_sec_ = 0.f;     // 本次连续闭眼累计时长（用于结束时判定这是不是一次眨眼）
  bool closed_prev_ = false;       // 上一帧的闭眼状态，用于检测「睁眼」这个跳变沿
  std::deque<float> blink_times_;  // 每次眨眼的时刻，用于算「次/分」
  float mar_run_sec_ = 0.f;        // 连续张嘴时长
  float mar_gap_sec_ = 0.f;        // 张嘴中断时长（短断不打断一次哈欠）
  bool in_yawn_ = false;
  std::deque<float> yawn_times_;   // 每次哈欠发生的时刻

  // 超阈值持续时长：到点才升级，避免等级在阈值附近抖
  float warn_sec_ = 0.f;           // PERCLOS 超过 warn 阈值的持续时长
  float alarm_sec_ = 0.f;          // PERCLOS 超过 alarm 阈值的持续时长

  // 报警保持：降级必须等够 kHoldSec[hold_level_] 才允许
  int hold_level_ = 0;
  float hold_t_ = 0.f;             // 上一次等级变化（升级或允许降级）的时刻
};

}  // namespace dms

#endif  // DMS_GEO_JUDGE_HPP
