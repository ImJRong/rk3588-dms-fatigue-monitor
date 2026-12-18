# -*- coding: utf-8 -*-
"""DMS 观看端：接收板端 H.264 流，并可远程触发校准

按键：
    C  发送 calib（用板端最近 2 秒的画面确定睁眼基线）
    R  发送 reset（清空校准状态，重新校准）
    Q / ESC  退出

用法：
    python tools/udp_view.py                      UDP，端口 5000
    python tools/udp_view.py --rtsp               走 RTSP/TCP 到 MediaMTX，不丢包
    python tools/udp_view.py --ctrl-host <板端IP> --ctrl-port 5001
    python tools/udp_view.py --url <自定义地址>

板端地址也可用环境变量 DMS_CTRL_HOST 指定，默认 127.0.0.1。
用 --ctrl-host 连其他机器时，板端需先设 DMS_CTRL_BIND=0.0.0.0 放开控制口。
控制协议：TCP 单行文本，一次连接一条命令，板端回一行结果。
"""

import argparse
import os
import socket
import threading
import time

import cv2


def send_ctrl(host, port, cmd, timeout=2.0):
    """发一条控制命令，返回板端回执；失败时返回以 ERR 开头的描述。"""
    try:
        with socket.create_connection((host, port), timeout=timeout) as sock:
            sock.sendall((cmd + "\n").encode("ascii"))
            sock.settimeout(timeout)
            data = sock.recv(256)
        return data.decode("utf-8", "ignore").strip() or "EMPTY"
    except OSError as exc:
        return "ERR %s" % exc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5000, help="视频流端口")
    ap.add_argument("--ctrl-host", default=os.environ.get("DMS_CTRL_HOST", "127.0.0.1"),
                    help="板端地址，默认取环境变量 DMS_CTRL_HOST")
    ap.add_argument("--ctrl-port", type=int, default=5001, help="控制口端口")
    ap.add_argument("--title", default="DMS live")
    ap.add_argument("--rtsp", action="store_true",
                    help="改走 RTSP/TCP（不丢包、不花屏）；板端需先跑 sh vpu_browser.sh")
    ap.add_argument("--url", default="", help="自定义取流地址")
    args = ap.parse_args()

    # OpenCV 的环境变量方式给 ffmpeg 传参（CAP_PROP_BUFFERSIZE 对 ffmpeg 后端无效）：
    # nobuffer + low_delay 关掉解码侧的预读，probesize/analyzeduration 让起播不用等分析。
    base_opts = "fflags;nobuffer|flags;low_delay|probesize;32|analyzeduration;0"

    if args.url:
        url = args.url
    elif args.rtsp:
        # MediaMTX 转一路 RTSP/TCP：丢包由 TCP 重传兜住，代价是几毫秒的往返
        url = "rtsp://%s:8554/dms" % args.ctrl_host
    else:
        # fifo_size 单位为 188 字节的包，非字节。
        #   256 包仅 48 KB：6 Mbps 下约 64 ms，单个 I 帧即撑满，尾部包全部丢弃，
        #   表现为画面底部宏块花屏。
        #   2048 包 = 384 KB，可容纳数个关键帧的突发；稳态下读取快于到达，环会排空，
        #   不会像 3 MB 配置那样把延迟永久维持在数秒。
        url = ("udp://0.0.0.0:%d?overrun_nonfatal=1&fifo_size=2048&buffer_size=1048576"
               % args.port)

    if url.startswith("rtsp"):
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|" + base_opts
    else:
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = base_opts
    # 优先启用 D3D11 硬件解码：软件解码每帧约 25 ms，硬解约 5 ms，
    # 这段差异直接体现为画面延迟。解码不可用时回退到软件解码。
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG,
                           [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY])
    if not cap.isOpened():
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        print("[stream] open failed: %s" % url)
        print("  板端需先运行: sh vpu_udp.sh -- 或 sh vpu_browser.sh 后加 --rtsp")
        try:
            input()
        except EOFError:
            pass
        return 1

    print("[stream] opened %s" % url)
    print("[keys] C=calib  R=reset  Q/ESC=quit")

    # 采集线程：解码后只保留最新一帧。
    # 若在主循环里逐帧 read+imshow，解码速度稍慢于到达速度时队列会持续变长，
    # 延迟随之无限累加（实测跑一分钟画面落后两秒以上）。
    # 这里主动丢弃旧帧，代价是帧率可能低于 30，收益是延迟恒定在 1~2 帧。
    latest = {"frame": None, "seq": 0}
    lock = threading.Lock()

    def reader():
        while True:
            ok, img = cap.read()
            if not ok:
                time.sleep(0.005)
                continue
            with lock:
                latest["frame"] = img
                latest["seq"] += 1

    threading.Thread(target=reader, daemon=True).start()

    note = ""
    note_t = 0.0
    last_seq = -1

    while True:
        with lock:
            frame, seq = latest["frame"], latest["seq"]
        if frame is None or seq == last_seq:
            time.sleep(0.003)
            continue
        last_seq = seq

        if note and time.time() - note_t < 3.0:
            cv2.putText(frame, note, (12, frame.shape[0] - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 230, 90), 2, cv2.LINE_AA)

        cv2.imshow(args.title, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        if key == ord("c"):
            note = send_ctrl(args.ctrl_host, args.ctrl_port, "calib")
            note_t = time.time()
            print("[calib] %s" % note)
        elif key == ord("r"):
            note = send_ctrl(args.ctrl_host, args.ctrl_port, "reset")
            note_t = time.time()
            print("[reset] %s" % note)

    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
