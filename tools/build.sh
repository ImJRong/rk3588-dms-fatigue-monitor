#!/usr/bin/env sh
# 板端一键构建（Release）：只产出一个 build/dms，dms_geo / dms_bench / dms_probe 等是它的软链
# 用法：sh tools/build.sh        或       sh tools/build.sh Debug（不推荐，推理会慢数倍）
set -eu

cd "$(dirname "$0")/.."
BUILD_TYPE="${1:-Release}"

cmake -B build -DCMAKE_BUILD_TYPE="${BUILD_TYPE}"
cmake --build build -j"$(nproc)"

echo "构建完成（${BUILD_TYPE}）：build/dms"
ls -1 build/dms_* 2>/dev/null | sed 's/^/  /' || true