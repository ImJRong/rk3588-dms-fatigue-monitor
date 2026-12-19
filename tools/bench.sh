#!/bin/sh
# 标准 benchmark：绑大核运行 dms_bench，前后打印 CPU 频率与温度。
#
# 用法：
#   sh tools/bench.sh data/videos/rec_20261208_123420.mp4
#   sh tools/bench.sh data/videos/rec_20261208_123420.mp4 --pipeline --csv outputs/bench/rec_pipeline.csv
#
# 绑核：默认 taskset -c 4-7（RK3588 的 4 个大核），可用 BENCH_CPUS 覆盖，例如 BENCH_CPUS=0-7；
# BENCH_CPUS=none 表示不绑核，直接用默认调度。
# 环境记录：policy0/4/6 的当前频率、soc-thermal / npu-thermal 温度（读不到就跳过）。

set -u
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd) || exit 1
cd "$ROOT" || exit 1
BIN=./build/dms_bench
if [ ! -x "$BIN" ]; then
  echo "[错误] 找不到 $BIN，先在板端编译：cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j8"
  exit 1
fi

snap() {
  printf '[%s] ' "$1"
  for p in 0 4 6; do
    f="/sys/devices/system/cpu/cpufreq/policy$p/scaling_cur_freq"
    if [ -r "$f" ]; then
      printf 'cpu%s %s MHz  ' "$p" "$(( $(cat "$f") / 1000 ))"
    fi
  done
  for z in /sys/class/thermal/thermal_zone*; do
    [ -r "$z/type" ] || continue
    t=$(cat "$z/type")
    case "$t" in
      soc-thermal|npu-thermal) printf '%s %s°C  ' "$t" "$(( $(cat "$z/temp") / 1000 ))" ;;
    esac
  done
  echo
}

snap 前

# NPU 利用率：只有 /sys/kernel/debug/rknpu/load 是真实读数，且仅 root 可读
# （/sys/class/devfreq/fdab0000.npu/load 这块板空闲时也恒报 100%，不可信，不用它）。
# 用 sudo sh tools/bench.sh ... 跑时会自动在后台每 0.2 s 采一次，原始读数存到 outputs/bench/npu_load.txt。
NPU_NODE=/sys/kernel/debug/rknpu/load
NPU_RAW=outputs/bench/npu_load.txt
NPU_PID=""
mkdir -p outputs/bench
if [ -r "$NPU_NODE" ]; then
  : > "$NPU_RAW"
  ( while :; do cat "$NPU_NODE" >> "$NPU_RAW" 2>/dev/null; sleep 0.2; done ) &
  NPU_PID=$!
else
  echo "[npu] 读不到 $NPU_NODE（仅 root 可读；用 sudo sh tools/bench.sh ... 才会自动采样）"
fi

CPUS="${BENCH_CPUS:-4-7}"
if [ "$CPUS" = "none" ] || [ "$CPUS" = "off" ]; then
  "$BIN" "$@"
elif command -v taskset >/dev/null 2>&1; then
  taskset -c "$CPUS" "$BIN" "$@"
else
  "$BIN" "$@"
fi
rc=$?

if [ -n "$NPU_PID" ]; then
  kill "$NPU_PID" 2>/dev/null
  wait "$NPU_PID" 2>/dev/null
  lines=$(wc -l < "$NPU_RAW" 2>/dev/null || echo 0)
  echo "[npu] 采样 ${lines} 次（0.2 s 间隔），原始读数 $NPU_RAW"
  if [ "$lines" -gt 0 ]; then
    # 典型格式：NPU load:  Core0:  12%, Core1:  30%, Core2:   0%,
    # 按 "CoreN:" 拆开取百分比；格式不匹配时 awk 不输出，原文仍在 NPU_RAW 里
    awk '{
      n = split($0, a, "Core");
      for (i = 2; i <= n; i++) {
        split(a[i], b, ":");
        c = b[1]; gsub(/[^0-9]/, "", c);
        rest = b[2];
        if (match(rest, /[0-9]+/)) {
          v = substr(rest, RSTART, RLENGTH) + 0;
          sum[c] += v; cnt[c]++; if (v > mx[c]) mx[c] = v;
        }
      }
    }
    END {
      for (c in sum) printf "[npu] Core%s: mean %.1f%%  max %d%%  (n=%d)\n", c, sum[c] / cnt[c], mx[c], cnt[c];
    }' "$NPU_RAW" | sort
  fi
fi

snap 后
exit $rc