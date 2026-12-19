// rknn_lat — 单模型 RKNN 纯推理延迟（板端），量化对照用
//
// 量的是「模型加载后，一次完整推理」的墙钟：rknn_inputs_set → rknn_run → rknn_outputs_get(want_float=1)
// → rknn_outputs_release，和主程序里 NPU 推理阶段的打点口径一致；不含预处理、后处理。
// 输入用固定合成数据（常量图），避免读盘/解码影响；数值本身不影响耗时。
//
// 板端编译（头文件在仓库 third_party/rknn/include，库是系统 /usr/lib/librknnrt.so）：
//   g++ -O2 -std=c++17 tools/rknn_lat.cpp -I third_party/rknn/include -lrknnrt -o build/rknn_lat
// 跑（建议绑大核）：
//   taskset -c 4-7 ./build/rknn_lat models/2d106det.rknn --n 500

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "rknn_api.h"

namespace {

using Clock = std::chrono::steady_clock;

double pct(const std::vector<double>& sorted, double p) {
  if (sorted.empty()) return 0;
  const double pos = p * (sorted.size() - 1);
  const size_t i = static_cast<size_t>(pos);
  const double f = pos - i;
  return (i + 1 < sorted.size()) ? sorted[i] * (1 - f) + sorted[i + 1] * f : sorted[i];
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::printf("用法: %s <model.rknn> [--n N] [--warmup K]\n", argv[0]);
    return 1;
  }
  const std::string path = argv[1];
  int n = 500, warmup = 30;
  for (int i = 2; i + 1 < argc; i += 2) {
    if (std::strcmp(argv[i], "--n") == 0) n = std::atoi(argv[i + 1]);
    if (std::strcmp(argv[i], "--warmup") == 0) warmup = std::atoi(argv[i + 1]);
  }

  // 读模型
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    std::printf("[错误] 打不开模型 %s\n", path.c_str());
    return 1;
  }
  std::vector<char> model((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());

  rknn_context ctx = 0;
  if (rknn_init(&ctx, model.data(), model.size(), 0, nullptr) != 0) {
    std::printf("[错误] rknn_init 失败: %s\n", path.c_str());
    return 1;
  }

  // 查输入输出
  rknn_input_output_num io_num{};
  rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
  rknn_tensor_attr in_attr{};
  in_attr.index = 0;
  rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &in_attr, sizeof(in_attr));
  int in_w = 0, in_h = 0, in_c = 0;
  if (in_attr.fmt == RKNN_TENSOR_NCHW) {
    in_c = in_attr.dims[1]; in_h = in_attr.dims[2]; in_w = in_attr.dims[3];
  } else {
    in_h = in_attr.dims[1]; in_w = in_attr.dims[2]; in_c = in_attr.dims[3];
  }

  // 合成输入：UINT8 灰阶常量图，按模型自带格式喂（与主程序一致：pass_through=0）
  std::vector<unsigned char> buf(static_cast<size_t>(in_w) * in_h * in_c, 128);
  rknn_input in{};
  std::memset(&in, 0, sizeof(in));
  in.index = 0;
  in.type = RKNN_TENSOR_UINT8;
  in.size = static_cast<uint32_t>(buf.size());
  in.fmt = in_attr.fmt;
  in.buf = buf.data();
  in.pass_through = 0;

  std::vector<rknn_output> outs(io_num.n_output);
  std::vector<double> ms;
  ms.reserve(n);
  for (int i = 0; i < n + warmup; ++i) {
    for (int k = 0; k < io_num.n_output; ++k) {
      std::memset(&outs[k], 0, sizeof(rknn_output));
      outs[k].index = k;
      outs[k].want_float = 1;
    }
    const auto t0 = Clock::now();
    if (rknn_inputs_set(ctx, 1, &in) != 0 || rknn_run(ctx, nullptr) != 0 ||
        rknn_outputs_get(ctx, io_num.n_output, outs.data(), nullptr) != 0) {
      std::printf("[错误] 推理失败（第 %d 次）\n", i);
      rknn_destroy(ctx);
      return 1;
    }
    const auto t1 = Clock::now();
    rknn_outputs_release(ctx, io_num.n_output, outs.data());
    if (i >= warmup) ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  rknn_destroy(ctx);

  std::sort(ms.begin(), ms.end());
  double sum = 0;
  for (double x : ms) sum += x;
  std::printf("%-44s in %dx%dx%d  n=%d  mean %.2f  p50 %.2f  p95 %.2f  p99 %.2f ms\n",
              path.c_str(), in_w, in_h, in_c, n, ms.empty() ? 0 : sum / ms.size(),
              pct(ms, 0.5), pct(ms, 0.95), pct(ms, 0.99));
  return 0;
}