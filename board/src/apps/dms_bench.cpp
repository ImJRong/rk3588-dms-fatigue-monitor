// dms_bench — 分阶段耗时基准：固定视频、固定模型和阈值，输出每阶段的 p50 / p95 / p99。
//
// 用法：
//   ./build/dms_bench <视频路径> [选项]
//
// 选项：
//   --repeat N      视频循环 N 遍（默认 1）
//   --warmup N      前 N 帧只热身、不计入统计（默认 30）
//   --pose-every K  WHENet 抽帧间隔，1 = 每帧都跑（默认 2，与 dms_geo 一致）
//   --pipeline      复刻线上流水线：2 个检测线程绑 NPU 核 0/1，主线程关键点 / WHENet 绑核 2
//   --csv PATH      逐帧阶段耗时写到 PATH（单位 ms，没执行的阶段记 -1）
//   --dump-slow MS  e2e 超过 MS 的帧把原始画面存到 --dump-dir 下
//   --dump-dir DIR  慢帧输出目录（默认 outputs/bench/slow）
//
// 默认 serial 模式：一帧接一帧串行跑（YuNet 核 0，2d106det / WHENet 核 2），
// 量的是单帧关键路径上各阶段的纯耗时；--pipeline 量的是并发下的吞吐和端到端时延。
// 阶段计时由 core/stage_prof.hpp 打点，和 dms_geo 共用同一套模型封装，不改判定逻辑。
//
// 典型用法（绑大核、打印前后频率温度）：
//   sh tools/bench.sh data/videos/rec_20261208_123420.mp4
//   sh tools/bench.sh data/videos/rec_20261208_123420.mp4 --pipeline

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <sys/resource.h>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>

#include "face_detector.hpp"
#include "face_landmark.hpp"
#include "geo_judge.hpp"
#include "head_pose_whenet.hpp"
#include "judge_config.hpp"
#include "stage_prof.hpp"

namespace {

const char* kModelFace = "models/face_detection_yunet_2023mar.rknn";
const char* kModelLandmark = "models/2d106det.rknn";
const char* kModelWhenet = "models/whenet_int8_hybrid.rknn";
const char* kConfigPath = "configs/dms.conf";

const char* kCsvHeader =
    "frame,read_ms,det_pre_ms,det_run_ms,det_post_ms,det_total_ms,"
    "lm_pre_ms,lm_run_ms,lm_post_ms,lm_total_ms,"
    "pose_pre_ms,pose_run_ms,pose_post_ms,pose_total_ms,judge_ms,e2e_ms";

using Clock = std::chrono::steady_clock;

struct Options {
  std::string video;
  int repeat = 1;
  int warmup = 30;
  int pose_every = 2;
  bool pipeline = false;
  std::string csv_path;
  double dump_slow_ms = 0.0;                 // >0 时，e2e 超过该值的帧存图
  std::string dump_dir = "outputs/bench/slow";
};

// 从 configs/dms.conf 读判定阈值，缺失用内置默认值（与 dms_geo 相同）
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
  for (const auto& w : warnings) std::fprintf(stderr, "[配置] %s\n", w.c_str());
  return true;
}

inline double ms_between(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

// 进程累计 CPU 时间（user + sys，多线程求和）
void cpu_time(double& user_sec, double& sys_sec) {
  struct rusage ru;
  getrusage(RUSAGE_SELF, &ru);
  user_sec = ru.ru_utime.tv_sec + ru.ru_utime.tv_usec / 1e6;
  sys_sec = ru.ru_stime.tv_sec + ru.ru_stime.tv_usec / 1e6;
}

// 一组耗时样本的统计量。分位数用线性插值（与 numpy.percentile 默认口径一致）
struct Stat {
  std::vector<double> v;
  void add(double x) { v.push_back(x); }
  size_t n() const { return v.size(); }
  double sum() const {
    double s = 0;
    for (double x : v) s += x;
    return s;
  }
  double mean() const { return v.empty() ? 0.0 : sum() / static_cast<double>(v.size()); }
  double max() const { return v.empty() ? 0.0 : *std::max_element(v.begin(), v.end()); }
  double pct(double p) const {
    if (v.empty()) return 0.0;
    std::vector<double> s = v;
    std::sort(s.begin(), s.end());
    const double pos = p * static_cast<double>(s.size() - 1);
    const size_t i = static_cast<size_t>(pos);
    const double f = pos - static_cast<double>(i);
    if (i + 1 < s.size()) return s[i] * (1.0 - f) + s[i + 1] * f;
    return s[i];
  }
};

// 一次运行的全部统计
struct Samples {
  Stat read, det_pre, det_run, det_post, det_total;
  Stat lm_pre, lm_run, lm_post, lm_total;
  Stat pose_pre, pose_run, pose_post, pose_total;
  Stat judge, e2e;
  long n_counted = 0, n_face = 0, n_lm = 0, n_pose = 0, n_drop = 0;
};

// 一帧的耗时明细（写 CSV 用，-1 表示该阶段没执行）
struct FrameRec {
  double read = -1;
  double det_pre = -1, det_run = -1, det_post = -1, det_total = -1;
  double lm_pre = -1, lm_run = -1, lm_post = -1, lm_total = -1;
  double pose_pre = -1, pose_run = -1, pose_post = -1, pose_total = -1;
  double judge = -1, e2e = -1;
};

struct RunResult {
  bool ok = false;
  Samples s;
  double span_sec = 0.0;   // 统计区间的墙钟（第 warmup 帧开始读 → 最后一帧判定结束）
  double cpu_user = 0.0, cpu_sys = 0.0;
  int W = 0, H = 0;
  double meta_fps = 0.0;
};

void write_csv_row(std::ofstream& csv, int idx, const FrameRec& r) {
  if (!csv.is_open()) return;
  csv << idx << ',' << r.read << ',' << r.det_pre << ',' << r.det_run << ',' << r.det_post << ','
      << r.det_total << ',' << r.lm_pre << ',' << r.lm_run << ',' << r.lm_post << ','
      << r.lm_total << ',' << r.pose_pre << ',' << r.pose_run << ',' << r.pose_post << ','
      << r.pose_total << ',' << r.judge << ',' << r.e2e << '\n';
}

// 慢帧留证：e2e 超过 --dump-slow 阈值时把这一帧原始画面存成 jpg，并在 slow_list.txt 记一行
void maybe_dump_slow(const Options& o, const char* mode, int idx, const cv::Mat& frame,
                     const FrameRec& r) {
  if (o.dump_slow_ms <= 0 || r.e2e < o.dump_slow_ms || frame.empty()) return;
  std::error_code ec;
  std::filesystem::create_directories(o.dump_dir, ec);
  char name[128];
  std::snprintf(name, sizeof(name), "%s_f%05d_%.1fms.jpg", mode, idx, r.e2e);
  const std::string path = o.dump_dir + "/" + name;
  if (!cv::imwrite(path, frame)) return;
  std::ofstream lst(o.dump_dir + "/slow_list.txt", std::ios::app);
  if (lst) {
    lst << mode << '\t' << idx << '\t' << r.e2e << "\tdet=" << r.det_total
        << "\tlm=" << r.lm_total << "\tread=" << r.read << "\n";
  }
  std::printf("  [慢帧] %s\n", path.c_str());
}

// 公共的「关键点 → WHENet 抽帧 → GeoJudge」一段，serial 和 pipeline 的主线程共用。
// 返回本帧耗时明细；prof 指向阶段采样器（主线程自己的那份）。
struct TailOut {
  bool lm_ok = false;
  FrameRec rec;
};

class FrameTail {
 public:
  FrameTail(const Options& o, int W, int H, double fps, dms::FaceLandmark& lm,
            dms::HeadPoseWhenet& pose, dms::GeoJudge& judge)
      : o_(o), W_(W), H_(H), fps_(fps), lm_(lm), pose_(pose), judge_(judge) {}

  // 在帧判定完成后调用：更新 WHENet 抽帧状态、调用 GeoJudge，写 rec 里的对应字段。
  // t_sec 与 dms_geo 文件模式一致：帧号 / 帧率。
  void process(int idx, const cv::Mat& frame, const dms::Face& face, FrameRec& rec) {
    const float t_sec = static_cast<float>(idx) / static_cast<float>(fps_);
    float pts[dms::kLandmarkNum][2];

    dms::StageProf prof;
    prof.begin();
    dms::g_stage_prof = &prof;
    const auto tl0 = Clock::now();
    const bool lm_ok = lm_.infer(frame, face, pts);
    const auto tl1 = Clock::now();
    dms::g_stage_prof = nullptr;
    prof.end();

    if (!lm_ok) return;
    rec.lm_pre = prof.ms[dms::StageProf::LM_PRE];
    rec.lm_run = prof.ms[dms::StageProf::LM_RUN];
    rec.lm_post = prof.ms[dms::StageProf::LM_POST];
    rec.lm_total = ms_between(tl0, tl1);

    // WHENet 抽帧：首次必跑，之后每 pose_every 帧跑一次，其余帧复用上次姿态
    float wp = pose_p_, wy = pose_y_, wr = pose_r_;
    bool pose_ok = false;
    const bool pose_new = (!has_pose_ || pose_wait_ + 1 >= o_.pose_every);
    if (pose_new) {
      prof.begin();
      dms::g_stage_prof = &prof;
      const auto tp0 = Clock::now();
      pose_ok = pose_.infer(frame, face, wp, wy, wr);
      const auto tp1 = Clock::now();
      dms::g_stage_prof = nullptr;
      prof.end();
      rec.pose_pre = prof.ms[dms::StageProf::POSE_PRE];
      rec.pose_run = prof.ms[dms::StageProf::POSE_RUN];
      rec.pose_post = prof.ms[dms::StageProf::POSE_POST];
      rec.pose_total = ms_between(tp0, tp1);
      if (pose_ok) {
        pose_p_ = wp; pose_y_ = wy; pose_r_ = wr;
        has_pose_ = true;
        pose_wait_ = 0;
      }
    } else {
      wp = pose_p_; wy = pose_y_; wr = pose_r_;
      pose_ok = true;
      ++pose_wait_;
    }

    const float ext[3] = {wp, wy, wr};
    const auto tj0 = Clock::now();
    judge_.update(t_sec, face, pts, W_, H_, pose_ok ? ext : nullptr, !pose_new);
    const auto tj1 = Clock::now();
    rec.judge = ms_between(tj0, tj1);
  }

  // 人脸丢失或关键点失败：与 dms_geo 一致，推进判定器时间并清掉姿态状态
  void invalid(int idx) {
    has_pose_ = false;
    pose_wait_ = 0;
    judge_.on_invalid_frame(static_cast<float>(idx) / static_cast<float>(fps_));
  }

 private:
  const Options& o_;
  int W_, H_;
  double fps_;
  dms::FaceLandmark& lm_;
  dms::HeadPoseWhenet& pose_;
  dms::GeoJudge& judge_;
  bool has_pose_ = false;
  int pose_wait_ = 0;
  float pose_p_ = 0.f, pose_y_ = 0.f, pose_r_ = 0.f;
};

// ---------------------------------------------------------------- serial ----
RunResult run_serial(const Options& o) {
  RunResult res;
  cv::VideoCapture cap(o.video);
  if (!cap.isOpened()) {
    std::printf("[错误] 打不开视频: %s\n", o.video.c_str());
    return res;
  }
  const int W = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
  const int H = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
  double fps = cap.get(cv::CAP_PROP_FPS);
  if (fps < 1.0) fps = 25.0;
  res.W = W; res.H = H; res.meta_fps = fps;

  dms::FaceDetector det(kModelFace);
  det.set_core(0);
  dms::FaceLandmark landmark(kModelLandmark);
  landmark.set_core(2);
  dms::HeadPoseWhenet pose(kModelWhenet);
  pose.set_core(2);

  dms::JudgeParams params;
  bool loaded = false;
  if (!load_params(kConfigPath, params, loaded)) return res;
  dms::GeoJudge judge(static_cast<float>(fps), params);
  judge.apply_default_calib();
  FrameTail tail(o, W, H, fps, landmark, pose, judge);

  std::ofstream csv;
  if (!o.csv_path.empty()) {
    csv.open(o.csv_path);
    if (csv.is_open()) csv << kCsvHeader << '\n' << std::fixed << std::setprecision(3);
  }

  double cpu_u0 = 0, cpu_s0 = 0;
  cpu_time(cpu_u0, cpu_s0);

  int idx = 0;
  Clock::time_point span_start{}, span_end{};
  bool have_span = false;

  for (int rep = 0; rep < o.repeat; ++rep) {
    if (rep > 0) {
      cap.release();
      cap.open(o.video);
    }
    while (true) {
      const auto tr0 = Clock::now();
      cv::Mat frame;
      const bool ok = cap.read(frame);
      const auto tr1 = Clock::now();
      if (!ok || frame.empty()) break;

      const bool counted = idx >= o.warmup;
      FrameRec rec;
      rec.read = ms_between(tr0, tr1);
      if (counted) {
        if (!have_span) { span_start = tr0; have_span = true; }
        ++res.s.n_counted;
        res.s.read.add(rec.read);
      }

      // ---- YuNet：预处理 / NPU / 后处理 ----
      dms::StageProf prof;
      prof.begin();
      dms::g_stage_prof = &prof;
      const auto td0 = Clock::now();
      std::vector<dms::Face> faces = det.detect(frame);
      const auto td1 = Clock::now();
      dms::g_stage_prof = nullptr;
      prof.end();
      rec.det_pre = prof.ms[dms::StageProf::DET_PRE];
      rec.det_run = prof.ms[dms::StageProf::DET_RUN];
      rec.det_post = prof.ms[dms::StageProf::DET_POST];
      rec.det_total = ms_between(td0, td1);
      if (counted) {
        res.s.det_pre.add(rec.det_pre);
        res.s.det_run.add(rec.det_run);
        res.s.det_post.add(rec.det_post);
        res.s.det_total.add(rec.det_total);
      }

      dms::Face face;
      const bool got = dms::FaceDetector::pick_main(faces, face);
      if (got) {
        if (counted) ++res.s.n_face;
        tail.process(idx, frame, face, rec);
        if (rec.lm_total >= 0) {
          if (counted) {
            ++res.s.n_lm;
            res.s.lm_pre.add(rec.lm_pre);
            res.s.lm_run.add(rec.lm_run);
            res.s.lm_post.add(rec.lm_post);
            res.s.lm_total.add(rec.lm_total);
          }
          if (rec.pose_total >= 0 && counted) {
            ++res.s.n_pose;
            res.s.pose_pre.add(rec.pose_pre);
            res.s.pose_run.add(rec.pose_run);
            res.s.pose_post.add(rec.pose_post);
            res.s.pose_total.add(rec.pose_total);
          }
          if (counted) res.s.judge.add(rec.judge);
        } else {
          tail.invalid(idx);
        }
      } else {
        tail.invalid(idx);
      }

      const auto te1 = Clock::now();
      rec.e2e = ms_between(td0, te1);
      if (counted) res.s.e2e.add(rec.e2e);
      if (counted) maybe_dump_slow(o, "serial", idx, frame, rec);
      write_csv_row(csv, idx, rec);
      ++idx;
    }
  }

  span_end = Clock::now();
  if (have_span) res.span_sec = std::chrono::duration<double>(span_end - span_start).count();
  double u = 0, s = 0;
  cpu_time(u, s);
  res.cpu_user = u - cpu_u0;
  res.cpu_sys = s - cpu_s0;
  res.ok = true;
  return res;
}

// -------------------------------------------------------------- pipeline ----
// 和 dms_geo 文件模式同构：读帧 → 提交检测队列（容量 n_workers+1）→ 按帧号保序取结果
// → 主线程跑关键点 / WHENet / 判定。检测线程各占一个 NPU 核（0/1），主线程用核 2。
RunResult run_pipeline(const Options& o) {
  RunResult res;
  cv::VideoCapture cap(o.video);
  if (!cap.isOpened()) {
    std::printf("[错误] 打不开视频: %s\n", o.video.c_str());
    return res;
  }
  const int W = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
  const int H = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
  double fps = cap.get(cv::CAP_PROP_FPS);
  if (fps < 1.0) fps = 25.0;
  res.W = W; res.H = H; res.meta_fps = fps;

  dms::JudgeParams params;
  bool loaded = false;
  if (!load_params(kConfigPath, params, loaded)) return res;
  dms::GeoJudge judge(static_cast<float>(fps), params);
  judge.apply_default_calib();

  const int n_workers = 2;
  std::vector<std::unique_ptr<dms::FaceDetector>> detectors;
  for (int i = 0; i < n_workers; ++i) {
    detectors.emplace_back(new dms::FaceDetector(kModelFace));
    detectors.back()->set_core(i);
  }
  dms::FaceLandmark landmark(kModelLandmark);
  landmark.set_core(2);
  dms::HeadPoseWhenet pose(kModelWhenet);
  pose.set_core(2);

  struct Job { cv::Mat frame; int idx; };
  struct DetOut {
    cv::Mat frame;
    std::vector<dms::Face> faces;
    int idx = 0;
    double pre = 0, run = 0, post = 0, total = 0;
  };
  std::mutex mu;
  std::condition_variable cv_job, cv_out;
  std::deque<Job> jobs;
  std::map<int, DetOut> done;
  bool stop = false;
  int busy = 0;
  const size_t kCap = static_cast<size_t>(n_workers + 1);

  std::vector<std::thread> workers;
  for (int k = 0; k < n_workers; ++k) {
    workers.emplace_back([&, k] {
      while (true) {
        Job job;
        {
          std::unique_lock<std::mutex> lk(mu);
          cv_job.wait(lk, [&] { return stop || !jobs.empty(); });
          if (stop) return;
          job = std::move(jobs.front());
          jobs.pop_front();
          ++busy;
        }
        dms::StageProf prof;
        prof.begin();
        dms::g_stage_prof = &prof;
        const auto d0 = Clock::now();
        std::vector<dms::Face> faces = detectors[k]->detect(job.frame);
        const auto d1 = Clock::now();
        dms::g_stage_prof = nullptr;
        prof.end();
        {
          std::lock_guard<std::mutex> lk(mu);
          --busy;
          DetOut out;
          out.frame = std::move(job.frame);
          out.faces = std::move(faces);
          out.idx = job.idx;
          out.pre = prof.ms[dms::StageProf::DET_PRE];
          out.run = prof.ms[dms::StageProf::DET_RUN];
          out.post = prof.ms[dms::StageProf::DET_POST];
          out.total = ms_between(d0, d1);
          done.emplace(job.idx, std::move(out));
        }
        cv_out.notify_all();
      }
    });
  }

  std::ofstream csv;
  if (!o.csv_path.empty()) {
    csv.open(o.csv_path);
    if (csv.is_open()) csv << kCsvHeader << '\n' << std::fixed << std::setprecision(3);
  }

  double cpu_u0 = 0, cpu_s0 = 0;
  cpu_time(cpu_u0, cpu_s0);

  FrameTail tail(o, W, H, fps, landmark, pose, judge);
  std::vector<Clock::time_point> t_submit;  // 帧号 → 解码完成（入队）时刻
  std::vector<double> read_ms;              // 帧号 → 读帧耗时
  t_submit.reserve(4096);
  read_ms.reserve(4096);

  int next_idx = 0, next_pop = 0, rep = 0;
  bool input_end = false;
  Clock::time_point span_start{}, span_end{};
  bool have_span = false;

  while (true) {
    if (!input_end) {
      const auto tr0 = Clock::now();
      cv::Mat frame;
      const bool ok = cap.read(frame);
      const auto tr1 = Clock::now();
      if (!ok || frame.empty()) {
        if (rep + 1 < o.repeat) {
          ++rep;
          cap.release();
          cap.open(o.video);
          continue;
        }
        input_end = true;
      } else {
        if (next_idx == o.warmup) { span_start = tr0; have_span = true; }
        read_ms.push_back(ms_between(tr0, tr1));
        t_submit.push_back(tr1);
        {
          std::lock_guard<std::mutex> lk(mu);
          if (jobs.size() >= kCap) {
            jobs.pop_front();
            ++res.s.n_drop;
          }
          jobs.push_back(Job{std::move(frame), next_idx});
        }
        ++next_idx;
        cv_job.notify_all();
      }
    }
    // 和 dms_geo 一样：先让流水线蓄满，再按帧号取最早一帧的结果
    if (!input_end && next_idx < n_workers + 1) continue;

    DetOut cur;
    {
      std::unique_lock<std::mutex> lk(mu);
      cv_out.wait(lk, [&] {
        return stop || done.count(next_pop) ||
               (input_end && done.empty() && busy == 0 && jobs.empty());
      });
      auto it = done.find(next_pop);
      if (it == done.end()) break;   // 输入结束且流水线排空
      cur = std::move(it->second);
      done.erase(it);
      ++next_pop;
    }

    const int idx = cur.idx;
    const bool counted = idx >= o.warmup;
    FrameRec rec;
    rec.read = read_ms[idx];
    rec.det_pre = cur.pre;
    rec.det_run = cur.run;
    rec.det_post = cur.post;
    rec.det_total = cur.total;
    if (counted) {
      ++res.s.n_counted;
      res.s.read.add(rec.read);
      res.s.det_pre.add(rec.det_pre);
      res.s.det_run.add(rec.det_run);
      res.s.det_post.add(rec.det_post);
      res.s.det_total.add(rec.det_total);
    }

    std::vector<dms::Face> faces = std::move(cur.faces);
    dms::Face face;
    if (dms::FaceDetector::pick_main(faces, face)) {
      if (counted) ++res.s.n_face;
      tail.process(idx, cur.frame, face, rec);
      if (rec.lm_total >= 0) {
        if (counted) {
          ++res.s.n_lm;
          res.s.lm_pre.add(rec.lm_pre);
          res.s.lm_run.add(rec.lm_run);
          res.s.lm_post.add(rec.lm_post);
          res.s.lm_total.add(rec.lm_total);
        }
        if (rec.pose_total >= 0 && counted) {
          ++res.s.n_pose;
          res.s.pose_pre.add(rec.pose_pre);
          res.s.pose_run.add(rec.pose_run);
          res.s.pose_post.add(rec.pose_post);
          res.s.pose_total.add(rec.pose_total);
        }
        if (counted) res.s.judge.add(rec.judge);
      } else {
        tail.invalid(idx);
      }
    } else {
      tail.invalid(idx);
    }

    const auto te1 = Clock::now();
    rec.e2e = ms_between(t_submit[idx], te1);
    if (counted) res.s.e2e.add(rec.e2e);
    if (counted) maybe_dump_slow(o, "pipeline", idx, cur.frame, rec);
    write_csv_row(csv, idx, rec);
  }

  {
    std::lock_guard<std::mutex> lk(mu);
    stop = true;
  }
  cv_job.notify_all();
  cv_out.notify_all();
  for (auto& w : workers) {
    if (w.joinable()) w.join();
  }

  span_end = Clock::now();
  if (have_span) res.span_sec = std::chrono::duration<double>(span_end - span_start).count();
  double u = 0, s = 0;
  cpu_time(u, s);
  res.cpu_user = u - cpu_u0;
  res.cpu_sys = s - cpu_s0;
  res.ok = true;
  return res;
}

// 终端显示宽度：中文等全角字符按 2 列算
int disp_width(const std::string& s) {
  int w = 0;
  for (size_t i = 0; i < s.size();) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) { ++i; w += 1; }
    else if ((c >> 5) == 0x6) { i += 2; w += 1; }
    else if ((c >> 4) == 0xe) { i += 3; w += 2; }
    else { i += 4; w += 2; }
  }
  return w;
}

void print_row(const std::string& name, const Stat& st) {
  std::printf("%s", name.c_str());
  for (int i = disp_width(name); i < 20; ++i) std::putchar(' ');
  std::printf(" %8zu %9.2f %9.2f %9.2f %9.2f %9.2f\n", st.n(), st.mean(), st.pct(0.5),
              st.pct(0.95), st.pct(0.99), st.max());
}

void print_report(const Options& o, const RunResult& r) {
  const Samples& s = r.s;
  std::printf("\n输入 %s  %dx%d  %.1f fps  %s  pose_every=%d  统计前热身 %d 帧\n",
              o.video.c_str(), r.W, r.H, r.meta_fps,
              o.pipeline ? "pipeline（2 检测线程核 0/1 + 主线程核 2）"
                         : "serial（单线程；YuNet 核 0，2d106det/WHENet 核 2）",
              o.pose_every, o.warmup);
  std::printf("\n阶段                   n      mean       p50       p95       p99       max   (ms)\n");
  print_row("读帧（解码）", s.read);
  print_row("YuNet 预处理", s.det_pre);
  print_row("YuNet NPU 推理", s.det_run);
  print_row("YuNet 后处理", s.det_post);
  print_row("2d106det 预处理", s.lm_pre);
  print_row("2d106det NPU 推理", s.lm_run);
  print_row("2d106det 后处理", s.lm_post);
  print_row("WHENet 预处理", s.pose_pre);
  print_row("WHENet NPU 推理", s.pose_run);
  print_row("WHENet 后处理", s.pose_post);
  print_row("GeoJudge 规则", s.judge);
  print_row(o.pipeline ? "端到端（入队→判定）" : "端到端（检测→判定）", s.e2e);

  std::printf("\n统计帧 %ld；检出人脸 %ld；关键点成功 %ld；WHENet 运行 %ld 次；排队丢帧 %ld\n",
              s.n_counted, s.n_face, s.n_lm, s.n_pose, s.n_drop);
  if (s.n_counted > 0) {
    const double pose_amort = s.pose_total.sum() / static_cast<double>(s.n_counted);
    const double det_amort = s.det_total.sum() / static_cast<double>(s.n_counted);
    std::printf("摊薄到每帧：YuNet 检测 %.2f ms，WHENet 头姿 %.2f ms（%ld 次运行 ÷ %ld 帧）\n",
                det_amort, pose_amort, s.n_pose, s.n_counted);
  }
  if (r.span_sec > 0 && s.n_counted > 0) {
    std::printf("吞吐 %ld 帧 / %.2f s = %.2f fps（端到端 p50 %.2f ms，p99 %.2f ms）\n",
                s.n_counted, r.span_sec, s.n_counted / r.span_sec, s.e2e.pct(0.5),
                s.e2e.pct(0.99));
    const double cpu = r.cpu_user + r.cpu_sys;
    std::printf("CPU  进程 user %.2f s + sys %.2f s = %.2f s，占墙钟 %.1f%%（单核 100%% 计）\n",
                r.cpu_user, r.cpu_sys, cpu, 100.0 * cpu / r.span_sec);
  }
}

void print_usage(const char* prog) {
  std::printf("用法: %s <视频路径> [选项]\n", prog);
  std::printf("  --repeat N      视频循环 N 遍（默认 1）\n");
  std::printf("  --warmup N      前 N 帧只热身、不计入统计（默认 30）\n");
  std::printf("  --pose-every K  WHENet 抽帧间隔，1 = 每帧都跑（默认 2）\n");
  std::printf("  --pipeline      2 检测线程 + 主线程的流水线模式，测吞吐和端到端时延\n");
  std::printf("  --csv PATH      逐帧阶段耗时写 CSV（ms）\n");
  std::printf("  --dump-slow MS  e2e 超过 MS 的帧把原始画面存到 --dump-dir 下\n");
  std::printf("  --dump-dir DIR  慢帧输出目录（默认 outputs/bench/slow）\n");
  std::printf("例: %s data/videos/rec_20261208_123420.mp4\n", prog);
  std::printf("    %s data/videos/rec_20261208_123420.mp4 --dump-slow 55 --csv outputs/bench/rec_serial.csv\n", prog);
}

}  // namespace

int dms_bench_main(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--repeat" && i + 1 < argc) {
      o.repeat = std::max(1, std::atoi(argv[++i]));
    } else if (a == "--warmup" && i + 1 < argc) {
      o.warmup = std::max(0, std::atoi(argv[++i]));
    } else if (a == "--pose-every" && i + 1 < argc) {
      o.pose_every = std::max(1, std::atoi(argv[++i]));
    } else if (a == "--pipeline") {
      o.pipeline = true;
    } else if (a == "--csv" && i + 1 < argc) {
      o.csv_path = argv[++i];
    } else if (a == "--dump-slow" && i + 1 < argc) {
      o.dump_slow_ms = std::atof(argv[++i]);
    } else if (a == "--dump-dir" && i + 1 < argc) {
      o.dump_dir = argv[++i];
    } else if (a == "-h" || a == "--help") {
      print_usage(argv[0]);
      return 0;
    } else if (!a.empty() && a[0] == '-') {
      std::fprintf(stderr, "[错误] 不认识的选项: %s\n", a.c_str());
      print_usage(argv[0]);
      return 1;
    } else if (o.video.empty()) {
      o.video = a;
    } else {
      std::fprintf(stderr, "[错误] 多余的参数: %s\n", a.c_str());
      return 1;
    }
  }
  if (o.video.empty()) {
    print_usage(argv[0]);
    return 1;
  }

  try {
    const RunResult r = o.pipeline ? run_pipeline(o) : run_serial(o);
    if (!r.ok) return 1;
    print_report(o, r);
  } catch (const std::exception& e) {
    std::printf("[异常] %s\n", e.what());
    return 1;
  }
  return 0;
}