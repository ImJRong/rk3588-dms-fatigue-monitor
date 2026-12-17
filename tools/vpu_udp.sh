#!/bin/sh
# DMS 推流（UDP/MPEG-TS）：采集 → ROI 裁切与 OSD → H.264 → 上位机 udp_view.py
#
# 用法: sh vpu_udp.sh [default|720p|help]
#   default  640x480 YUYV  ROI 480  输出 480x592  3 Mbps  30 fps
#   720p     1280x720 MJPG ROI 720  输出 720x832  6 Mbps  25 fps
#
# 可覆盖环境变量: DMS_ROI DMS_BPS DMS_GOP DMS_FPS DMS_PRESET DMS_ENC DMS_DEST DMS_W DMS_H DMS_FMT

set -u

MODE="${1:-default}"

W=640
H=480
FMT=YUYV
BPS=3000000
FPS=30
PRESET=veryfast

case "$MODE" in
    default|roi) ;;
    720p)  W=1280; H=720;  FMT=MJPG; BPS=6000000; FPS=25; PRESET=ultrafast ;;
    help|-h|--help)
        sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'
        exit 0
        ;;
    *)
        printf '[参数错误] 未知模式: %s\n可运行 sh %s help 查看用法\n' "$MODE" "$0"
        exit 1
        ;;
esac

W="${DMS_W:-$W}"
H="${DMS_H:-$H}"
FMT="${DMS_FMT:-$FMT}"
BPS="${DMS_BPS:-$BPS}"
# ROI 边长跟短边等比走：640x480 时就是 480，720p 时是 720，取景不变、只是更清楚。
if [ -n "${DMS_ROI:-}" ]; then
    ROI="$DMS_ROI"
elif [ "$W" -lt "$H" ]; then
    ROI="$W"
else
    ROI="$H"
fi
# 时间戳帧率须与相机实际出帧一致：720p MJPG 实测约 26 fps，标 30 会使时间轴快 15%。
FPS="${DMS_FPS:-$FPS}"
# 关键帧间隔，25 fps 下约 0.6 s。间隔过大时丢包后须等下一个 I 帧才恢复。
GOP="${DMS_GOP:-15}"
# 720p 用 ultrafast（720x832 实测 4.7 倍实时余量）；480 用 veryfast，约半个核。
PRESET="${DMS_PRESET:-$PRESET}"
ENC="${DMS_ENC:-x264}"
# 接收端地址，格式 <IP>:<端口>。跨机推流时必须显式设置 DMS_DEST。
DEST="${DMS_DEST:-127.0.0.1:5000}"

export DMS_W="$W" DMS_H="$H" DMS_FMT="$FMT"
if [ "$ROI" -ge 128 ] 2>/dev/null; then
    export DMS_ROI="$ROI"
    OUT_W="$ROI"
    OUT_H=$((ROI + 112))   # 上方 112 px 状态栏，下方为画面
else
    unset DMS_ROI
    OUT_W="$W"
    OUT_H="$H"
fi

cd "$HOME/dms" || exit 1

# ---- 单实例保护 ----
# 清理上一轮残留进程：多实例会争用 /dev/video0 与同一输出设备，导致花屏、延迟累积。
pkill -f "[m]pi_enc_test" 2>/dev/null
pkill -f "[b]uild/dms_geo" 2>/dev/null
pkill -f "[f]fmpeg .*dms_udp" 2>/dev/null
pkill -f "[f]fmpeg .*rawvideo" 2>/dev/null

# 等待旧 dms_geo 释放 /dev/video0。摄像头仅支持单进程打开，否则启动即失败。
i=0
while pgrep -f "[b]uild/dms_geo" > /dev/null 2>&1 && [ "$i" -lt 10 ]; do
    sleep 0.5
    i=$((i + 1))
done

cleanup() {
    pkill -f "[b]uild/dms_geo" 2>/dev/null
    pkill -f "[f]fmpeg .*dms_udp" 2>/dev/null
    pkill -f "[f]fmpeg .*rawvideo" 2>/dev/null
    pkill -f "[m]pi_enc_test" 2>/dev/null
    rm -f /tmp/dms_udp_in.fifo /tmp/dms_udp_out.fifo
}
trap cleanup EXIT INT TERM

printf '[vpu-udp] capture=%sx%s  output=%sx%s  fps=%s  enc=%s  bps=%s  → %s\n' \
    "$W" "$H" "$OUT_W" "$OUT_H" "$FPS" "$ENC" "$BPS" "$DEST"

# 默认目标为板端本机，跨机观看时需显式指定
case "$DEST" in
    127.0.0.1:*|localhost:*)
        printf '[vpu-udp] 目标为本机，上位机观看请设置 DMS_DEST=<PC IP>:5000\n'
        ;;
esac

if [ "$ENC" = "mpp" ]; then
    # 原链路（回退用）：NV12 → MPP 硬编 → H.264 → 再封装
    MPP_BIN="${DMS_MPP_BIN:-$HOME/mpp/mpp-1.0.6/build_native}"
    if [ ! -x "$MPP_BIN/test/mpi_enc_test" ]; then
        printf '[vpu-udp] encoder not found: %s/test/mpi_enc_test\n' "$MPP_BIN"
        exit 1
    fi
    FIFO_IN=/tmp/dms_udp_in.fifo
    FIFO_OUT=/tmp/dms_udp_out.fifo
    rm -f "$FIFO_IN" "$FIFO_OUT"
    mkfifo "$FIFO_IN" "$FIFO_OUT"

    LD_LIBRARY_PATH="$MPP_BIN/mpp" "$MPP_BIN/test/mpi_enc_test" \
        -w "$OUT_W" -h "$OUT_H" -t 7 -g "$GOP" -n 2000000 -bps "$BPS" \
        -i "$FIFO_IN" -o "$FIFO_OUT" > outputs/mpp_enc.log 2>&1 &

    # 裸 H.264 无时间戳，-framerate 必须显式指定；默认 25 会使时间轴快 20%。
    ffmpeg -hide_banner -loglevel error \
        -fflags nobuffer -flags low_delay \
        -framerate "$FPS" -f h264 -i "$FIFO_OUT" -c:v copy \
        -muxdelay 0 -muxpreload 0 -flush_packets 1 \
        -f mpegts "udp://${DEST}?pkt_size=1316" &

    DMS_PIPE=1 stdbuf -oL ./build/dms_geo 0 2>outputs/pipe.log | \
    ffmpeg -hide_banner -loglevel error \
        -fflags nobuffer -flags low_delay \
        -f rawvideo -pix_fmt bgr24 -s "${OUT_W}x${OUT_H}" -framerate "$FPS" -i - \
        -pix_fmt nv12 -f rawvideo - > "$FIFO_IN"
else
    # 单进程：BGR → x264 零延迟编码 → MPEG-TS/UDP
    # tune=zerolatency 关闭 B 帧、lookahead 与帧级多线程，编码延迟约 1 帧。
    # sc_threshold=0 禁止场景切换插入 I 帧，避免画面变动时产生突发码率导致丢包。
    # bufsize 取码率的一半，限制 VBV 缓冲，避免积压。
    DMS_PIPE=1 stdbuf -oL ./build/dms_geo 0 2>outputs/pipe.log | \
    ffmpeg -hide_banner -loglevel error \
        -fflags nobuffer -flags low_delay \
        -f rawvideo -pix_fmt bgr24 -s "${OUT_W}x${OUT_H}" -framerate "$FPS" -i - \
        -c:v libx264 -preset "$PRESET" -tune zerolatency -bf 0 -g "$GOP" -sc_threshold 0 \
        -b:v "$BPS" -maxrate "$BPS" -bufsize $((BPS / 2)) \
        -muxdelay 0 -muxpreload 0 -flush_packets 1 \
        -f mpegts "udp://${DEST}?pkt_size=1316"
fi

printf '[vpu-udp] stopped\n'
