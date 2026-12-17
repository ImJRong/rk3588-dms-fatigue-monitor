#!/bin/sh
# DMS 推流（RTSP/WebRTC）：采集 → ROI 裁切与 OSD → H.264 → MediaMTX → 浏览器 :8081
#
# 用法: sh vpu_browser.sh [default|720p|help]
#   default  640x480 YUYV  ROI 480  输出 480x592  3 Mbps  30 fps
#   720p     1280x720 MJPG ROI 720  输出 720x832  6 Mbps  25 fps
#
# 可覆盖环境变量: DMS_ROI DMS_BPS DMS_GOP DMS_FPS DMS_PRESET DMS_ENC DMS_RTSP DMS_W DMS_H DMS_FMT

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
# ROI 边长取采集短边：640x480 → 480，1280x720 → 720。各模式取景一致，仅分辨率不同。
if [ -n "${DMS_ROI:-}" ]; then
    ROI="$DMS_ROI"
elif [ "$W" -lt "$H" ]; then
    ROI="$W"
else
    ROI="$H"
fi
# 时间戳帧率须与相机实际出帧一致：720p MJPG 实测约 26 fps，标 30 会使时间轴快 15%，
# WebRTC 按 PTS 排队时会造成积压。
FPS="${DMS_FPS:-$FPS}"
GOP="${DMS_GOP:-15}"
# 720p 用 ultrafast（720x832 实测 4.7 倍实时余量）；480 用 veryfast，约半个核。
PRESET="${DMS_PRESET:-$PRESET}"
ENC="${DMS_ENC:-x264}"

MPP_BIN="${DMS_MPP_BIN:-$HOME/mpp/mpp-1.0.6/build_native}"
MTX_DIR="${DMS_MTX_DIR:-$HOME/mtx}"
DEST="${DMS_RTSP:-rtsp://127.0.0.1:8554/dms}"

export DMS_W="$W" DMS_H="$H" DMS_FMT="$FMT"
if [ "$ROI" -ge 128 ] 2>/dev/null; then
    export DMS_ROI="$ROI"
    OUT_W="$ROI"
    OUT_H=$((ROI + 112))
else
    unset DMS_ROI
    OUT_W="$W"
    OUT_H="$H"
fi

cd "${DMS_ROOT:-$HOME/dms}" || exit 1

# ---- 单实例保护 ----
# 清理上一轮残留进程：多实例会争用 /dev/video0 与同一输出设备，导致花屏、延迟累积。
pkill -f "[m]pi_enc_test" 2>/dev/null
pkill -f "[b]uild/dms_geo" 2>/dev/null
pkill -f "[f]fmpeg .*dms_udp" 2>/dev/null
pkill -f "[f]fmpeg .*rawvideo" 2>/dev/null
pkill -f "[c]trl_page.py" 2>/dev/null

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
    pkill -f "[c]trl_page.py" 2>/dev/null
    rm -f /tmp/dms_udp_in.fifo /tmp/dms_udp_out.fifo
}
trap cleanup EXIT INT TERM

# 控制页：内嵌播放器 + 校准按钮
python3 tools/ctrl_page.py --port 8081 > outputs/ctrl_page.log 2>&1 &

IP=$(hostname -I 2>/dev/null | awk '{print $1}')
printf '[vpu] 浏览器打开 http://%s:8081  （C 校准 / R 重置）\n' "${IP:-<板端IP>}"
printf '[vpu] capture=%sx%s  output=%sx%s  fps=%s  enc=%s  bps=%s  → MediaMTX :8554\n' \
    "$W" "$H" "$OUT_W" "$OUT_H" "$FPS" "$ENC" "$BPS"

# MediaMTX 未运行则拉起（提供 RTSP/WebRTC 与播放页）
if ! pgrep -x mediamtx > /dev/null 2>&1; then
    if [ -x "$MTX_DIR/mediamtx" ]; then
        ( cd "$MTX_DIR" && setsid ./mediamtx > mtx.log 2>&1 < /dev/null & )
        sleep 2
    fi
fi

if [ "$ENC" = "mpp" ]; then
    # 原链路（回退用）：NV12 → MPP 硬编 → H.264 → RTSP 封装
    if [ ! -x "$MPP_BIN/test/mpi_enc_test" ]; then
        printf '[vpu] encoder not found: %s/test/mpi_enc_test\n' "$MPP_BIN"
        exit 1
    fi
    FIFO_IN=/tmp/dms_udp_in.fifo
    FIFO_OUT=/tmp/dms_udp_out.fifo
    rm -f "$FIFO_IN" "$FIFO_OUT"
    mkfifo "$FIFO_IN" "$FIFO_OUT"

    LD_LIBRARY_PATH="$MPP_BIN/mpp" "$MPP_BIN/test/mpi_enc_test" \
        -w "$OUT_W" -h "$OUT_H" -t 7 -g "$GOP" -n 2000000 -bps "$BPS" \
        -i "$FIFO_IN" -o "$FIFO_OUT" > outputs/mpp_enc.log 2>&1 &

    ffmpeg -hide_banner -loglevel error \
        -fflags nobuffer -flags low_delay \
        -framerate "$FPS" -f h264 -i "$FIFO_OUT" -c:v copy \
        -f rtsp -rtsp_transport tcp "$DEST" &

    DMS_PIPE=1 stdbuf -oL ./build/dms_geo 0 2>outputs/pipe.log | \
    ffmpeg -hide_banner -loglevel error \
        -fflags nobuffer -flags low_delay \
        -f rawvideo -pix_fmt bgr24 -s "${OUT_W}x${OUT_H}" -framerate "$FPS" -i - \
        -pix_fmt nv12 -f rawvideo - > "$FIFO_IN"
else
    # 单进程：BGR → x264 零延迟编码 → RTSP/TCP 回环 → MediaMTX
    # tune=zerolatency 关闭 B 帧、lookahead 与帧级多线程，编码延迟约 1 帧。
    # sc_threshold=0 禁止场景切换插入 I 帧，避免突发码率导致丢包。
    # RTSP 走 TCP 回环，杜绝本机环路的 UDP 丢包。
    DMS_PIPE=1 stdbuf -oL ./build/dms_geo 0 2>outputs/pipe.log | \
    ffmpeg -hide_banner -loglevel error \
        -fflags nobuffer -flags low_delay \
        -f rawvideo -pix_fmt bgr24 -s "${OUT_W}x${OUT_H}" -framerate "$FPS" -i - \
        -c:v libx264 -preset "$PRESET" -tune zerolatency -bf 0 -g "$GOP" -sc_threshold 0 \
        -b:v "$BPS" -maxrate "$BPS" -bufsize $((BPS / 2)) \
        -f rtsp -rtsp_transport tcp "$DEST"
fi

printf '[vpu] stopped\n'

