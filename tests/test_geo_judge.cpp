// GeoJudge 状态机单元测试（宿主可跑，不依赖 NPU / 摄像头）
//
// 用合成关键点模拟睁眼、闭眼、打哈欠和偏头，覆盖：
//   - 眨眼不进入 PERCLOS、不升级
//   - 连续闭眼 2/3/5 秒分别升到 L1/L2/L3
//   - 哈欠持续时间不足不判 YAWN；确认后嘴优先于眼
//   - 分心计时在短暂闭眼/无效帧时冻结，超过容忍才清零
//   - 丢失人脸后旧进度不跨缺测继续累计

#include <cmath>
#include <cstdio>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "geo_judge.hpp"
#include "judge_config.hpp"

namespace {

int g_failed = 0;

#define CHECK(cond, msg)                                              \
  do {                                                                \
    if (!(cond)) {                                                    \
      std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));   \
      ++g_failed;                                                     \
    }                                                                 \
  } while (0)

constexpr int kImgW = 640;
constexpr int kImgH = 480;
constexpr float kFps = 30.0f;
constexpr float kDt = 1.0f / kFps;

// 与 experiments/whenet/test_geo_fixes.cpp 相同的合成关键点：
// 只填 EAR / MAR 需要的 6 点眼、嘴点和鼻尖，头姿用 ext_pose 直接给。
void build_points(float pts[dms::kLandmarkNum][2], bool eye_open, bool mouth_open) {
  for (int i = 0; i < dms::kLandmarkNum; ++i) {
    pts[i][0] = 0.f;
    pts[i][1] = 0.f;
  }

  auto eye = [&](int c0, int c1, int ul, int ur, int dl, int dr, float x0, float x1) {
    pts[c0][0] = x0; pts[c0][1] = 80.f;
    pts[c1][0] = x1; pts[c1][1] = 80.f;
    const float top = eye_open ? 77.5f : 80.f;
    const float bot = eye_open ? 82.5f : 80.f;
    pts[ul][0] = x0 + 5.f; pts[ul][1] = top;
    pts[ur][0] = x1 - 5.f; pts[ur][1] = top;
    pts[dl][0] = x0 + 5.f; pts[dl][1] = bot;
    pts[dr][0] = x1 - 5.f; pts[dr][1] = bot;
  };
  eye(35, 39, 41, 42, 36, 37, 50.f, 70.f);    // 画面左眼
  eye(89, 93, 95, 96, 90, 91, 90.f, 110.f);   // 画面右眼

  pts[86][0] = 80.f; pts[86][1] = 95.f;       // 鼻尖

  for (int i = 52; i <= 63; ++i) {
    pts[i][0] = 70.f; pts[i][1] = 113.f;
  }
  for (int i = 64; i <= 79; ++i) {
    pts[i][0] = 70.f; pts[i][1] = mouth_open ? 145.f : 119.f;
  }
  pts[52][0] = 60.f; pts[52][1] = 113.f;      // 左嘴角
  pts[61][0] = 100.f; pts[61][1] = 113.f;     // 右嘴角
}

struct Sim {
  dms::GeoJudge judge{30.f};
  dms::Face face;
  float pts[dms::kLandmarkNum][2] = {};
  float pose[3] = {0.f, 0.f, 0.f};  // pitch, yaw, roll
  float t = 0.f;

  Sim() {
    face.score = 1.f;
    face.box = cv::Rect(0, 0, 160, 180);
  }

  // 推进一帧；pose_yaw / pose_pitch 通过外部位姿传入，避免依赖 3D 几何解算。
  dms::FrameVerdict step(bool eye_open, bool mouth_open,
                         float yaw = 0.f, float pitch = 0.f) {
    build_points(pts, eye_open, mouth_open);
    pose[0] = pitch;
    pose[1] = yaw;
    pose[2] = 0.f;
    const auto v = judge.update(t, face, pts, kImgW, kImgH, pose, false);
    t += kDt;
    return v;
  }

  // 连续保持同一状态若干帧，返回最后一帧结果。
  dms::FrameVerdict hold(bool eye_open, bool mouth_open, int frames,
                         float yaw = 0.f, float pitch = 0.f) {
    dms::FrameVerdict v;
    for (int i = 0; i < frames; ++i) {
      v = step(eye_open, mouth_open, yaw, pitch);
    }
    return v;
  }

  // 模拟主循环每帧调用 on_invalid_frame（人脸丢失/关键点失败）。
  void invalid(int frames) {
    for (int i = 0; i < frames; ++i) {
      judge.on_invalid_frame(t);
      t += kDt;
    }
  }

  // 先喂约 2 秒睁眼帧，再触发手动校准；失败直接抛给用例断言。
  bool calibrate() {
    for (int i = 0; i < 60; ++i) step(true, false);
    return judge.calibrate_now() == dms::GeoJudge::CALIB_OK;
  }
};

// 1) 眨眼：闭眼 0.3 秒只计一次眨眼，不进 PERCLOS、不升级。
void test_blink() {
  Sim s;
  CHECK(s.calibrate(), "calibration should succeed");
  CHECK(s.judge.ear_base() > 0.24f && s.judge.ear_base() < 0.26f, "ear base should be 0.25");

  s.hold(false, false, 9);  // 约 0.30 秒
  const auto v = s.hold(true, false, 20);  // 睁眼恢复

  CHECK(v.blink_count == 1, "0.3 s closure should count as one blink");
  CHECK(v.perclos == 0.f, "blink should not enter PERCLOS");
  CHECK(v.level == 0, "blink should not raise fatigue level");
}

// 2) 连续闭眼：2/3/5 秒分别到 L1/L2/L3。
void test_closed_levels() {
  Sim s;
  CHECK(s.calibrate(), "calibration should succeed");

  auto v = s.hold(false, false, 66);  // 约 2.2 秒
  CHECK(v.level == 1, "2.2 s closed eyes should reach L1");

  v = s.hold(false, false, 30);       // 再 1 秒，总计约 3.2 秒
  CHECK(v.level == 2, "3.2 s closed eyes should reach L2");

  v = s.hold(false, false, 60);       // 再 2 秒，总计约 5.2 秒
  CHECK(v.level == 3, "5.2 s closed eyes should reach L3");
}

// 3) 哈欠：张嘴不足 1.2 秒不算；确认后嘴优先于眼。
void test_yawn_priority() {
  Sim s;
  CHECK(s.calibrate(), "calibration should succeed");

  auto v = s.hold(true, true, 24);  // 约 0.8 秒
  CHECK(v.state == dms::GEO_ALERT, "short mouth opening should stay ALERT");
  CHECK(v.yawn_count == 0, "short mouth opening should not count as yawn");

  v = s.hold(true, true, 18);       // 总计约 1.4 秒
  CHECK(v.state == dms::GEO_YAWN, "mouth opening over 1.2 s should show YAWN");
  CHECK(v.yawn_count == 1, "one yawn should be counted");

  Sim closed_mouth;
  CHECK(closed_mouth.calibrate(), "calibration should succeed");
  v = closed_mouth.hold(false, true, 50);  // 闭眼 + 张嘴约 1.7 秒
  CHECK(v.state == dms::GEO_YAWN, "YAWN should take priority over CLOSED");
  CHECK(v.yawn_count == 1, "closed-eye yawn should still be counted once");
}

// 4) 分心：持续偏头触发；短暂闭眼冻结进度；长闭眼后才清零。
void test_distraction_freeze_and_clear() {
  Sim s;
  CHECK(s.calibrate(), "calibration should succeed");

  auto v = s.hold(true, false, 120, 60.f, 0.f);  // 持续 yaw 60° 约 4 秒
  CHECK(v.distract_alert, "4 s at yaw 60 deg should trigger distraction");
  const float before = v.distract_sec;
  CHECK(before >= 3.0f, "distraction timer should exceed hold threshold");

  s.hold(false, false, 5, 60.f, 0.f);  // 闭眼约 0.17 秒，小于 blink_max
  v = s.hold(true, false, 6, 60.f, 0.f);
  CHECK(v.distract_alert, "short blink should not cancel distraction");
  CHECK(v.distract_sec >= before - 0.05f, "short blink should freeze, not reset, progress");

  s.hold(false, false, 20, 60.f, 0.f);  // 闭眼约 0.67 秒，超过 0.40 秒容忍
  v = s.hold(true, false, 5, 60.f, 0.f);
  CHECK(!v.distract_alert, "long blink should clear distraction progress");
  CHECK(v.distract_sec < 0.5f, "distraction timer should restart from zero");
}

// 5) 无效帧：短暂缺失冻结，长时间缺失清零，恢复后不续命。
void test_invalid_frames() {
  Sim s;
  CHECK(s.calibrate(), "calibration should succeed");

  auto v = s.hold(true, false, 120, 60.f, 0.f);  // 持续 yaw 60° 约 4 秒
  CHECK(v.distract_alert, "3 s at yaw 60 deg should trigger distraction");
  const float before = v.distract_sec;

  s.invalid(5);  // 约 0.17 秒无效帧
  v = s.hold(true, false, 5, 60.f, 0.f);
  CHECK(v.distract_alert, "short invalid gap should not cancel distraction");
  CHECK(v.distract_sec >= before - 0.05f, "short invalid gap should freeze progress");

  s.invalid(30);  // 1 秒无效帧，超过 0.40 秒容忍
  v = s.hold(true, false, 5, 60.f, 0.f);
  CHECK(!v.distract_alert, "long invalid gap should clear distraction alert");
  CHECK(v.distract_sec < 0.5f, "long invalid gap should reset distraction timer");
}

// 6) 重置校准后必须重新校准，不能继续用旧基线判定。
void test_reset_calib() {
  Sim s;
  CHECK(s.calibrate(), "calibration should succeed");
  s.judge.reset_calib();
  auto v = s.step(true, false);
  CHECK(v.state == dms::GEO_CALIB, "after reset_calib state should wait for calibration");
}

// 7) 配置解析与校验：已知项生效、未知项警告、非法值/矛盾关系报错。
void test_params_config() {
  std::string err;
  dms::JudgeParams def;
  CHECK(dms::validate_judge_params(def, err), "default params should be valid");

  {
    std::istringstream in(
        "ear_close_ratio = 0.35\n"
        "unknown_key = 1\n"
        "blink_max_sec = 0.45\n");
    dms::JudgeParams p;
    bool loaded = false;
    std::vector<std::string> warnings;
    CHECK(dms::parse_judge_params(in, p, loaded, warnings, err),
          "valid config should parse");
    CHECK(loaded, "config with known keys should be marked loaded");
    CHECK(warnings.size() == 1, "unknown key should produce one warning");
    CHECK(std::fabs(p.ear_close_ratio - 0.35f) < 1e-6f,
          "known key should override default");
    CHECK(std::fabs(p.blink_max_sec - 0.45f) < 1e-6f,
          "second known key should override default");
  }
  {
    std::istringstream in("ear_close_ratio = 0.8\near_open_ratio = 0.7\n");
    dms::JudgeParams p;
    bool loaded = false;
    std::vector<std::string> warnings;
    CHECK(!dms::parse_judge_params(in, p, loaded, warnings, err),
          "close >= open should fail validation");
    CHECK(err.find("ear_open_ratio") != std::string::npos,
          "error should name the invalid relation");
  }
  {
    std::istringstream in("microsleep_sec = abc\n");
    dms::JudgeParams p;
    bool loaded = false;
    std::vector<std::string> warnings;
    CHECK(!dms::parse_judge_params(in, p, loaded, warnings, err),
          "non-numeric value should fail");
  }
  {
    std::istringstream in("ear_close_ratio = 0.40\nthis line has no equals\n");
    dms::JudgeParams p;
    bool loaded = false;
    std::vector<std::string> warnings;
    CHECK(!dms::parse_judge_params(in, p, loaded, warnings, err),
          "line without '=' should fail");
  }
  {
    dms::JudgeParams p;
    p.ear_max = std::numeric_limits<float>::quiet_NaN();
    CHECK(!dms::validate_judge_params(p, err), "NaN parameter should fail");
  }
}

}  // namespace

int main() {
  struct Case {
    const char* name;
    void (*fn)();
  };
  const Case cases[] = {
      {"blink", test_blink},
      {"closed_levels", test_closed_levels},
      {"yawn_priority", test_yawn_priority},
      {"distraction_freeze_and_clear", test_distraction_freeze_and_clear},
      {"invalid_frames", test_invalid_frames},
      {"reset_calib", test_reset_calib},
      {"params_config", test_params_config},
  };

  for (const auto& c : cases) {
    const int failed_before = g_failed;
    c.fn();
    std::printf("%s %s\n", g_failed == failed_before ? "PASS" : "FAIL", c.name);
  }

  if (g_failed != 0) {
    std::printf("\n%d check(s) failed\n", g_failed);
    return 1;
  }
  std::printf("\nall tests passed\n");
  return 0;
}