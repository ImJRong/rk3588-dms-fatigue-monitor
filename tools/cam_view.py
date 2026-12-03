# -*- coding: utf-8 -*-
"""在电脑上实时看板子的摄像头画面（含面板）

板子没有显示器，dms_geo 在摄像头模式下会不断把最新一帧（带面板）写到
outputs/live/last.jpg。本脚本用 SFTP 轮询这个文件，转成浏览器能播的
MJPEG，打开 http://localhost:8090 就能看到画面。

为什么不用 ffmpeg 推流：板子上的 ffmpeg -listen 1 只能接一个连接，
断了要重启；SSH 会话一结束还会被一起带走。轮询文件没有这个问题，
而且看到的是「处理后的画面」（带 EAR/PERCLOS/等级），比原始画面更有用。

用法（电脑上，项目根目录）：
    python tools/cam_view.py
    python tools/cam_view.py --host <板端IP> --fps 5
    密码通过 --password 或环境变量 DMS_BOARD_PASS 提供，未提供时交互输入
浏览器打开 http://localhost:8090

前置：板子上要先跑起来
    cd ~/dms && ./build/dms_geo 0
"""

import argparse
import getpass
import io
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import paramiko


class FrameBuffer:
    """最新一帧 JPEG，供 HTTP 服务取用。"""

    def __init__(self):
        self.lock = threading.Lock()
        self.frame = None
        self.count = 0
        self.last_ok = 0.0


def poller(ssh, buf, remote, interval, stop):
    """按固定间隔把板子上的快照拉下来。"""
    sftp = ssh.open_sftp()
    fail = 0
    while not stop.is_set():
        try:
            with sftp.open(remote, "rb") as f:
                data = f.read()
            # 写到一半被读会拿到残缺 JPEG，用首尾标记校验一下
            if data[:2] == b"\xff\xd8" and data[-2:] == b"\xff\xd9":
                with buf.lock:
                    buf.frame = data
                    buf.count += 1
                    buf.last_ok = time.time()
                fail = 0
        except Exception:
            fail += 1
            if fail in (5, 30):
                print("[提示] 连续 %d 次取不到快照，确认板子上 dms_geo 是否在跑" % fail)
        time.sleep(interval)


class Handler(BaseHTTPRequestHandler):
    buf = None

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            html = ("<html><head><title>DMS 实时画面</title></head>"
                    "<body style='margin:0;background:#111;text-align:center;color:#ccc'>"
                    "<img src='/stream' style='max-width:100%;height:auto'>"
                    "</body></html>").encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if self.path != "/stream":
            self.send_error(404)
            return

        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        last = -1
        try:
            while True:
                with self.buf.lock:
                    jpg, count = self.buf.frame, self.buf.count
                if jpg is not None and count != last:
                    last = count
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                    self.wfile.write(b"Content-Length: %d\r\n\r\n" % len(jpg))
                    self.wfile.write(jpg + b"\r\n")
                else:
                    time.sleep(0.02)
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("DMS_BOARD_HOST", "127.0.0.1"),
                    help="板端地址，也可用环境变量 DMS_BOARD_HOST")
    ap.add_argument("--user", default=os.environ.get("DMS_BOARD_USER", "orangepi"))
    ap.add_argument("--password", default=os.environ.get("DMS_BOARD_PASS"),
                    help="板端密码；不填则从 DMS_BOARD_PASS 读取或交互输入")
    ap.add_argument("--remote", default="/home/orangepi/dms/outputs/live/last.jpg")
    ap.add_argument("--fps", type=float, default=5.0, help="每秒取几帧，受网络和 SFTP 开销限制")
    ap.add_argument("--listen", type=int, default=8090)
    args = ap.parse_args()

    password = args.password or getpass.getpass("板端密码: ")
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(args.host, username=args.user, password=password, timeout=10)
    print("已连接 %s，轮询 %s" % (args.host, args.remote))

    buf = FrameBuffer()
    stop = threading.Event()
    th = threading.Thread(target=poller,
                          args=(ssh, buf, args.remote, 1.0 / args.fps, stop), daemon=True)
    th.start()

    t0 = time.time()
    while buf.frame is None and time.time() - t0 < 15:
        time.sleep(0.2)
    if buf.frame is None:
        print("[错误] 取不到快照。先在板子上运行： cd ~/dms && ./build/dms_geo 0")
        return 1

    Handler.buf = buf
    srv = ThreadingHTTPServer(("127.0.0.1", args.listen), Handler)
    print("就绪：浏览器打开 http://localhost:%d      Ctrl+C 结束" % args.listen)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        srv.shutdown()
        ssh.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
