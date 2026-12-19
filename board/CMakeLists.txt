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
# 产物：build/dms 一个可执行文件，按 argv[0] 或子命令分派到五个入口。
# 构建时在旁边生成 dms_geo / dms_demo / dms_probe / dms_debug / dms_compare 软链，
# 原有调用方式（脚本、文档、板端部署）全部不用改。
# =============================================================================

cmake_minimum_required(VERSION 3.16)
project(dms VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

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
    src/core/head_pose_whenet.cpp
    src/core/geo_judge.cpp
    src/core/judge_config.cpp
    src/core/perclos.cpp
    src/core/legacy_classifier.cpp)
target_include_directories(dms_core PUBLIC ${DMS_PUBLIC_INCLUDE})
target_link_libraries(dms_core PUBLIC ${OpenCV_LIBS} ${RKNN_LIB})

# ---- 可执行文件 -----------------------------------------------------------
# 五个入口编进同一个二进制：公共的参数解析、模型路径、NPU 初始化只维护一份，
# 启动名由软链决定，行为与单编五个程序时完全一致。
add_executable(dms
    src/apps/app_main.cpp
    src/apps/dms_geo.cpp
    src/apps/dms_demo.cpp
    src/apps/dms_probe.cpp
    src/apps/dms_debug.cpp
    src/apps/dms_compare.cpp
    src/apps/dms_bench.cpp)
target_link_libraries(dms PRIVATE dms_core)

# 生成同名软链：./build/dms_geo 仍然可用
if(UNIX)
  foreach(alias dms_geo dms_demo dms_probe dms_debug dms_compare dms_bench)
    add_custom_command(TARGET dms POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E rm -f "$<TARGET_FILE_DIR:dms>/${alias}"
        COMMAND ${CMAKE_COMMAND} -E create_symlink dms "$<TARGET_FILE_DIR:dms>/${alias}")
  endforeach()
endif()
