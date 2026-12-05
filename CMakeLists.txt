# =============================================================================
# RK3588 DMS — 仓库根构建入口
#
# 在仓库根目录执行：
#   cmake -B build -DCMAKE_BUILD_TYPE=Release
#   cmake --build build -j8
#
# 产物统一输出到根 build/，与 models/、configs/ 同级，
# 因此可以直接在仓库根目录运行 ./build/dms_geo，运行时路径无需改动。
# =============================================================================

cmake_minimum_required(VERSION 3.16)
project(rk3588_dms LANGUAGES CXX)

# 子目录中的可执行文件同样输出到根 build/，避免出现 build/board/dms_geo。
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

add_subdirectory(board)
