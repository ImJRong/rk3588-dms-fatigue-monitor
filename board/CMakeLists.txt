# =============================================================================
# RK3588 DMS — 驾驶员状态检测（板端 C++）
#
# 依赖：OpenCV（core imgproc imgcodecs videoio objdetect dnn highgui）
#       librknnrt.so 2.5.0
#
# 编译：
#   cmake -B build -DCMAKE_BUILD_TYPE=Release
#   cmake --build build -j8
#
# 产物：
#   build/dms_geo      几何判据主程序（实时 / 离线）
#   build/dms_demo     分类器链路（对照方案）
#   build/dms_probe    模型体检
#   build/dms_debug    中间图导出（-DDMS_BUILD_DEVTOOLS=OFF 可关闭）
#   build/dms_compare  裁脸方案对比（同上）
# =============================================================================

cmake_minimum_required(VERSION 3.16)
project(dms VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(DMS_BUILD_DEVTOOLS "构建调试工具 dms_debug / dms_compare" ON)

# ---- 依赖 ---------------------------------------------------------------
# objdetect 提供 cv::dnn::NMSBoxes，用于检测后处理；YuNet 本身走 NPU，不走 OpenCV dnn。
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio objdetect dnn highgui)

# RKNN 运行库。板端 librknnrt.so 位于 /usr/lib，头文件见 third_party/rknn。
set(RKNN_ROOT "/usr" CACHE PATH "librknnrt.so 所在目录")
find_library(RKNN_LIB NAMES rknnrt
             PATHS "${RKNN_ROOT}/lib" "${RKNN_ROOT}/lib/aarch64-linux-gnu"
             NO_DEFAULT_PATH)
if(NOT RKNN_LIB)
  message(FATAL_ERROR "未找到 librknnrt.so，请检查 RKNN_ROOT=${RKNN_ROOT}")
endif()

set(DMS_PUBLIC_INCLUDE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/core"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/rknn/include"
    ${OpenCV_INCLUDE_DIRS})

message(STATUS "OpenCV   : ${OpenCV_VERSION}")
message(STATUS "librknnrt: ${RKNN_LIB}")
message(STATUS "version  : ${PROJECT_VERSION}")

# ---- 核心库 -------------------------------------------------------------
# 检测 / 关键点 / 几何判定 / PERCLOS / 分类。纯算法，不含 I/O 与界面。
add_library(dms_core STATIC
    src/core/face_detector.cpp
    src/core/face_landmark.cpp
    src/core/geo_judge.cpp
    src/core/perclos.cpp
    src/core/classifier.cpp)
target_include_directories(dms_core PUBLIC ${DMS_PUBLIC_INCLUDE})
target_link_libraries(dms_core PUBLIC ${OpenCV_LIBS} ${RKNN_LIB})

# ---- 主程序 -------------------------------------------------------------
# 几何判据链路：检测 → 关键点 → EAR / MAR / 头姿 → 分级
add_executable(dms_geo src/apps/dms_geo.cpp)
target_link_libraries(dms_geo PRIVATE dms_core)

# 分类器链路：检测 → 分类 → PERCLOS 时间窗。保留用于对照。
add_executable(dms_demo src/apps/dms_demo.cpp)
target_link_libraries(dms_demo PRIVATE dms_core)

# 模型体检：加载 .rknn，打印输入输出，验证推理结果。更换模型或板卡时先执行。
add_executable(dms_probe src/apps/dms_probe.cpp)
target_link_libraries(dms_probe PRIVATE dms_core)

# ---- 调试工具 -----------------------------------------------------------
if(DMS_BUILD_DEVTOOLS)
  # 全流程中间图导出：检测 / 裁脸 / 补边 / 缩放 / 转色，逐步落图。
  add_executable(dms_debug src/apps/dms_debug.cpp)
  target_link_libraries(dms_debug PRIVATE dms_core)

  # 单图三方案裁脸对比，五列并排输出。
  add_executable(dms_compare src/apps/dms_compare.cpp)
  target_link_libraries(dms_compare PRIVATE dms_core)
endif()
