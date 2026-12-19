// 六个入口共用一个可执行文件。
//
// 板端和脚本一直按 build/dms_geo、build/dms_probe 这些名字调用，所以构建时
// 会在旁边生成同名软链；程序启动时按 argv[0] 分派，命令行参数保持原样。
// 也支持显式子命令：dms geo / dms demo / dms debug / dms probe / dms compare / dms bench。

#include <cstring>
#include <string>

int dms_geo_main(int argc, char** argv);
int dms_demo_main(int argc, char** argv);
int dms_debug_main(int argc, char** argv);
int dms_probe_main(int argc, char** argv);
int dms_compare_main(int argc, char** argv);
int dms_bench_main(int argc, char** argv);

namespace {

// 取路径最后一段，并去掉 .exe（交叉编译到 Windows 调试时也能认）
std::string base_name(const char* path) {
  if (path == nullptr) return std::string();
  const char* slash = std::strrchr(path, '/');
  std::string name = slash ? slash + 1 : path;
  const size_t dot = name.rfind(".exe");
  if (dot != std::string::npos && dot + 4 == name.size()) name.resize(dot);
  return name;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string self = base_name(argv[0]);

  if (self == "dms_demo") return dms_demo_main(argc, argv);
  if (self == "dms_debug") return dms_debug_main(argc, argv);
  if (self == "dms_probe") return dms_probe_main(argc, argv);
  if (self == "dms_compare") return dms_compare_main(argc, argv);
  if (self == "dms_bench") return dms_bench_main(argc, argv);

  // 以 dms 本体调用时，第一个参数是子命令；没有子命令则默认走主链路。
  if (argc > 1) {
    const std::string sub = argv[1];
    int (*fn)(int, char**) = nullptr;
    if (sub == "demo") fn = dms_demo_main;
    else if (sub == "debug") fn = dms_debug_main;
    else if (sub == "probe") fn = dms_probe_main;
    else if (sub == "compare") fn = dms_compare_main;
    else if (sub == "bench") fn = dms_bench_main;
    else if (sub == "geo") fn = dms_geo_main;
    if (fn != nullptr) {
      // 子命令从参数里摘掉，其余原样传给对应入口
      return fn(argc - 1, argv + 1);
    }
  }
  return dms_geo_main(argc, argv);
}
