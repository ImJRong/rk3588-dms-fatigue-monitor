// DMS 模型体检工具（打印 RKNN 输入输出并跑样例图；分类样例按旧三分类）
//
// 只做一件事：把 .rknn 加载起来 → 打印输入输出 → 跑几张图看结果。
// 换模型、换板子、怀疑 NPU 没工作时，第一个跑它。
//
// 用法：
//   ./dms_probe <模型.rknn> [图片目录或图片路径]
//
// 图片目录支持两种摆法：
//   data/test/alert/*.jpg          ← 按类别分子目录，会顺便算准确率
//   data/test/*.jpg                ← 混在一起，只打印每张的判定结果
//
// 预处理必须与训练时保持一致，否则精度会降到 60% 左右：
//   训练时 cv2 读图（BGR）→ cvtColor 转 RGB → /255 → (x-mean)/std
//   这里：cvtColor 转 RGB → 交给 RKNN，mean/std 在模型 config 里已经设好（乘过 255）
// 所以千万不要再这里手动减均值，否则减两次。

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "rknn_api.h"

namespace {

// 三个类别的名字，顺序必须和训练时 dataset.py 的 CLASSES 一致
const char* CLASS_NAMES[3] = {"alert", "microsleep", "yawning"};

void check(int ret, const char* what) {
  if (ret != 0) {
    std::printf("[错误] %s 失败，返回码 %d\n", what, ret);
    std::exit(1);
  }
}

// 把张量维度打出来，排查问题主要靠这个
void print_attr(const char* tag, const rknn_tensor_attr& a) {
  std::printf("  %-6s name=%-20s dims=[", tag, a.name);
  for (uint32_t i = 0; i < a.n_dims; ++i) {
    std::printf("%d%s", a.dims[i], i + 1 == a.n_dims ? "" : ",");
  }
  std::printf("] type=%d fmt=%d qnt=%d scale=%f zp=%d\n",
              a.type, a.fmt, a.qnt_type, a.scale, a.zp);
}

// 把目录里所有图片路径收集起来（递归一层子目录）
void collect_images(const std::string& path, std::vector<std::string>& out) {
  std::vector<cv::String> files;
  for (const char* ext : {"*.jpg", "*.jpeg", "*.png", "*.bmp"}) {
    cv::glob(path + "/" + ext, files, false);
    for (auto& f : files) out.push_back(f);
  }
}

}  // namespace

int dms_probe_main(int argc, char** argv) {
  if (argc < 2) {
    std::printf("用法: %s <模型.rknn> [图片目录或图片路径]\n", argv[0]);
    return 1;
  }
  const std::string model_path = argv[1];
  const std::string input_path = argc > 2 ? argv[2] : "";

  // ---- 1. 读模型文件 ----
  FILE* fp = std::fopen(model_path.c_str(), "rb");
  if (!fp) {
    std::printf("[错误] 打不开模型 %s\n", model_path.c_str());
    return 1;
  }
  std::fseek(fp, 0, SEEK_END);
  const long model_size = std::ftell(fp);
  std::rewind(fp);
  std::vector<unsigned char> model_data(model_size);
  if (std::fread(model_data.data(), 1, model_size, fp) != (size_t)model_size) {
    std::printf("[错误] 读模型不完整\n");
    std::fclose(fp);
    return 1;
  }
  std::fclose(fp);
  std::printf("[1] 模型 %.2f MB: %s\n", model_size / 1048576.0, model_path.c_str());

  // ---- 2. 初始化 ----
  rknn_context ctx = 0;
  int ret = rknn_init(&ctx, model_data.data(), model_size, 0, nullptr);
  check(ret, "rknn_init");

  rknn_sdk_version ver;
  std::memset(&ver, 0, sizeof(ver));
  check(rknn_query(ctx, RKNN_QUERY_SDK_VERSION, &ver, sizeof(ver)), "查询 SDK 版本");
  std::printf("[2] NPU 运行库 api=%s 驱动=%s\n", ver.api_version, ver.drv_version);

  rknn_input_output_num io_num;
  std::memset(&io_num, 0, sizeof(io_num));
  check(rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num)), "查询输入输出个数");
  std::printf("    输入 %d 个，输出 %d 个\n", io_num.n_input, io_num.n_output);

  rknn_tensor_attr in_attr;
  std::memset(&in_attr, 0, sizeof(in_attr));
  in_attr.index = 0;
  check(rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &in_attr, sizeof(in_attr)), "查询输入属性");
  print_attr("输入", in_attr);

  std::vector<rknn_tensor_attr> out_attrs(io_num.n_output);
  for (uint32_t i = 0; i < io_num.n_output; ++i) {
    std::memset(&out_attrs[i], 0, sizeof(rknn_tensor_attr));
    out_attrs[i].index = i;
    check(rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &out_attrs[i], sizeof(rknn_tensor_attr)),
          "查询输出属性");
    print_attr("输出", out_attrs[i]);
  }

  // 输入张量按 NHWC 处理。dims 一般是 [1, 224, 224, 3]（NHWC）
  // 但 RKNN 也可能报成 [1, 3, 224, 224]（NCHW，此时 dims[1] 才是通道数）。
  // 下面按常识判断：如果 dims[1] <= 4 且 dims[3] 很大，说明是 NCHW，要换一下。
  int height = in_attr.dims[1];
  int width = in_attr.dims[2];
  int channels = in_attr.dims[3];
  bool input_nchw = false;
  if (channels > 4 || (in_attr.fmt == RKNN_TENSOR_NCHW)) {
    input_nchw = true;
    channels = in_attr.dims[1];
    height = in_attr.dims[2];
    width = in_attr.dims[3];
  }
  std::printf("    按 %dx%d，%d 通道（%s）处理\n", width, height, channels,
              input_nchw ? "NCHW" : "NHWC");

  // ---- 3. 收集图片 ----
  std::vector<std::string> images;
  if (!input_path.empty()) {
    std::error_code ec;
    bool is_dir = std::filesystem::is_directory(input_path, ec);
    if (is_dir) {
      for (const char* cls : CLASS_NAMES) {
        collect_images(input_path + "/" + cls, images);
      }
      if (images.empty()) collect_images(input_path, images);
    } else if (std::filesystem::is_regular_file(input_path, ec)) {
      images.push_back(input_path);
    }
  }
  std::printf("[3] 待测图片 %zu 张\n", images.size());
  if (images.empty()) {
    std::printf("    没找到图片，只做加载检查。\n");
    rknn_destroy(ctx);
    return 0;
  }

  // ---- 4. 逐张推理 ----
  std::printf("[4] 开始推理\n");
  int n_correct = 0, n_total = 0;
  int n_cls[3] = {0, 0, 0}, n_pred[3] = {0, 0, 0};
  double total_ms = 0.0;

  for (size_t k = 0; k < images.size(); ++k) {
    cv::Mat bgr = cv::imread(images[k], cv::IMREAD_COLOR);
    if (bgr.empty()) {
      std::printf("    [跳过] 读不出来: %s\n", images[k].c_str());
      continue;
    }

    // 真值：从路径里找 alert / microsleep / yawning 之一
    int truth = -1;
    for (int i = 0; i < 3; ++i) {
      if (images[k].find(CLASS_NAMES[i]) != std::string::npos) { truth = i; break; }
    }

    // 预处理：缩放 → BGR 转 RGB
    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(width, height));
    cv::Mat rgb;
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
    if (!rgb.isContinuous()) rgb = rgb.clone();

    rknn_input inputs[1];
    std::memset(inputs, 0, sizeof(inputs));
    inputs[0].index = 0;
    inputs[0].type = RKNN_TENSOR_UINT8;
    inputs[0].size = (uint32_t)(width * height * channels);
    inputs[0].fmt = RKNN_TENSOR_NHWC;
    inputs[0].buf = rgb.data;
    inputs[0].pass_through = 0;  // 0 = 让 RKNN 做 mean/std 归一化（模型里已配好）

    auto t0 = std::chrono::steady_clock::now();
    ret = rknn_inputs_set(ctx, 1, inputs);
    if (ret != 0) {
      std::printf("[错误] rknn_inputs_set 返回 %d（第 %zu 张）\n", ret, k);
      break;
    }
    ret = rknn_run(ctx, nullptr);
    if (ret != 0) {
      std::printf("[错误] rknn_run 返回 %d（第 %zu 张）\n", ret, k);
      break;
    }

    // 输出个数按模型实际值分配：写死 8 个遇到 YuNet（12 个输出）会越界，
    // 还会把错误的 index 传进 RKNN。
    std::vector<rknn_output> outputs(io_num.n_output);
    std::memset(outputs.data(), 0, sizeof(rknn_output) * io_num.n_output);
    for (uint32_t i = 0; i < io_num.n_output; ++i) {
      outputs[i].index = i;
      outputs[i].want_float = 1;  // 要 float，顺便让 RKNN 自动反量化
    }
    ret = rknn_outputs_get(ctx, io_num.n_output, outputs.data(), nullptr);
    if (ret != 0) {
      std::printf("[错误] rknn_outputs_get 返回 %d（第 %zu 张）\n", ret, k);
      break;
    }
    auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    total_ms += ms;

    std::string fname = images[k];
    const size_t slash = fname.find_last_of("/\\");
    if (slash != std::string::npos) fname = fname.substr(slash + 1);

    // 输出是 logits [1,3]，取最大值的下标
    const float* logits = static_cast<const float*>(outputs[0].buf);
    const int n_out = (int)out_attrs[0].n_elems;
    if (n_out != 3 || logits == nullptr) {
      // 这个工具的分类逻辑只对三分类模型成立；换成 YuNet 这类检测模型时
      // 再按 logits 解释就是瞎判，直接说明并跳过。
      std::printf("    %-16s 输出 %d 维，非三分类模型，跳过判定  %.1f ms\n",
                  fname.c_str(), n_out, ms);
      rknn_outputs_release(ctx, io_num.n_output, outputs.data());
      continue;
    }
    int pred = 0;
    for (int i = 1; i < n_out && i < 3; ++i) {
      if (logits[i] > logits[pred]) pred = i;
    }

    // logits 转概率（softmax 在 CPU 上算，模型不接 softmax）
    float max_logit = logits[0];
    for (int i = 1; i < n_out && i < 3; ++i) max_logit = std::max(max_logit, logits[i]);
    float expsum = 0.0f;
    float probs[3] = {0, 0, 0};
    for (int i = 0; i < n_out && i < 3; ++i) {
      probs[i] = std::exp(logits[i] - max_logit);
      expsum += probs[i];
    }
    for (int i = 0; i < 3; ++i) probs[i] /= expsum;

    if (truth >= 0) {
      ++n_total;
      n_cls[truth]++;
      n_pred[pred]++;
      if (pred == truth) ++n_correct;
      std::printf("    %-16s 真值 %-10s 判定 %-10s %s  概率 %.2f/%.2f/%.2f  %.1f ms\n",
                  fname.c_str(), CLASS_NAMES[truth], CLASS_NAMES[pred],
                  pred == truth ? "✓" : "✗",
                  probs[0], probs[1], probs[2], ms);
    } else {
      std::printf("    %-16s 判定 %-10s 概率 %.2f/%.2f/%.2f  %.1f ms\n",
                  fname.c_str(), CLASS_NAMES[pred], probs[0], probs[1], probs[2], ms);
    }

    rknn_outputs_release(ctx, io_num.n_output, outputs.data());
  }

  // ---- 5. 汇总 ----
  std::printf("[5] 汇总\n");
  if (n_total > 0) {
    std::printf("    准确率 %d/%d = %.2f%%\n", n_correct, n_total, 100.0 * n_correct / n_total);
    for (int i = 0; i < 3; ++i) {
      if (n_cls[i] > 0) {
        std::printf("    类别 %-10s 真值 %3d 张，判到该类 %3d 张\n",
                    CLASS_NAMES[i], n_cls[i], n_pred[i]);
      }
    }
  }
  if (!images.empty()) {
    std::printf("    平均 %.2f ms/张（%.0f fps）\n", total_ms / images.size(),
                1000.0 / (total_ms / images.size()));
  }

  rknn_destroy(ctx);
  std::printf("完成。\n");
  return 0;
}

