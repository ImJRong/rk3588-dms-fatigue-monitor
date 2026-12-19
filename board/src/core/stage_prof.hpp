// 阶段计时钩子：给 dms_bench 拆分「预处理 / NPU 推理 / 后处理」用。
//
// 三个模型封装在阶段边界调 DMS_STAGE_MARK，把「上次打点到现在的耗时」记到对应槽位。
// 平时 g_stage_prof 是空指针，宏只做一次判空，主链路的判定逻辑和耗时不受影响。
// 每个线程各持一份指针（thread_local），流水线模式下检测线程和主线程互不干扰。

#pragma once

#include <chrono>

namespace dms {

// 每帧一份采样器，由调用方（dms_bench）在调模型前 begin()，跑完读 ms[]。
struct StageProf {
  enum Slot {
    DET_PRE = 0,   // YuNet 预处理：letterbox 缩放 + 补边
    DET_RUN,       // YuNet NPU：inputs_set + run + outputs_get
    DET_POST,      // YuNet 后处理：解码 + NMS + 排序
    LM_PRE,        // 2d106det 预处理：仿射裁剪 + 转 RGB
    LM_RUN,        // 2d106det NPU
    LM_POST,       // 2d106det 后处理：坐标解码
    POSE_PRE,      // WHENet 预处理：裁脸 + 缩放 + 转 RGB
    POSE_RUN,      // WHENet NPU
    POSE_POST,     // WHENet 后处理：角度换算
    SLOT_COUNT
  };

  double ms[SLOT_COUNT] = {0};
  bool on = false;
  std::chrono::steady_clock::time_point t;

  // 一帧开始：清零并记起点
  void begin() {
    for (int i = 0; i < SLOT_COUNT; ++i) ms[i] = 0.0;
    t = std::chrono::steady_clock::now();
    on = true;
  }

  // 阶段边界：把上一次打点到现在的时间累加到 slot
  void mark(Slot s) {
    if (!on) return;
    const auto now = std::chrono::steady_clock::now();
    ms[s] += std::chrono::duration<double, std::milli>(now - t).count();
    t = now;
  }

  void end() { on = false; }
};

// 当前线程正在采样的帧；nullptr 表示不采样（主程序默认）。
inline thread_local StageProf* g_stage_prof = nullptr;

inline void stage_mark(StageProf::Slot s) {
  if (g_stage_prof) g_stage_prof->mark(s);
}

}  // namespace dms

// 在阶段边界调一次；未启用时等价于空语句
#define DMS_STAGE_MARK(slot) ::dms::stage_mark(::dms::StageProf::slot)