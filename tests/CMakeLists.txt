# 宿主侧单元测试（不依赖 NPU / RKNN）
#
# 只编译纯判定模块 geo_judge.cpp，可以在普通电脑或 GitHub Actions 上运行：
#   cmake -S tests -B build-tests -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-tests -j4
#   ctest --test-dir build-tests --output-on-failure

cmake_minimum_required(VERSION 3.16)
project(dms_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED COMPONENTS core calib3d)

add_executable(test_geo_judge
    test_geo_judge.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../board/src/core/geo_judge.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../board/src/core/judge_config.cpp)
target_include_directories(test_geo_judge PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../board/src/core
    ${OpenCV_INCLUDE_DIRS})
target_link_libraries(test_geo_judge PRIVATE ${OpenCV_LIBS})

enable_testing()
add_test(NAME geo_judge COMMAND test_geo_judge)