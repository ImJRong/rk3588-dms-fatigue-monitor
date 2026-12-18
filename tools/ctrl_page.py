#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""浏览器观看页 + 校准按钮

页面内嵌 MediaMTX 的 WebRTC 播放器，并提供「校准 / 重置」两个按钮，
按钮通过本服务转发到板端 dms_geo 的控制口（TCP 5001，默认 127.0.0.1）。

为什么需要这一层：
    浏览器无法直接发 TCP 命令，MediaMTX 也不提供控制接口，
    因此用一个极小的 HTTP 服务做转发。播放与控制同源，无需处理跨域。

用法（板子上，由 vpu_browser.sh 自动拉起）：
    python3 tools/ctrl_page.py --port 8081
浏览器：http://<板端IP>:8081
"""

import argparse
import socket
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>DMS</title>
<style>
  html,body{margin:0;height:100%;background:#111;overflow:hidden;font-family:system-ui,sans-serif}
  iframe{display:block;width:100%;height:100%;border:0}
  #bar{position:fixed;left:16px;bottom:16px;display:flex;gap:10px;align-items:center}
  button{font-size:15px;padding:9px 18px;border:0;border-radius:8px;cursor:pointer;
         background:rgba(40,40,40,.85);color:#eee}
  button:hover{background:rgba(70,70,70,.95)}
  #msg{color:#8ee;font-size:14px;background:rgba(0,0,0,.55);padding:8px 12px;border-radius:8px;
       min-height:18px}
</style></head>
<body>
<iframe src="/player"></iframe>
<div id="bar">
  <button onclick="cmd('calib')">校准 C</button>
  <button onclick="cmd('reset')">重置 R</button>
  <span id="msg"></span>
</div>
<script>
async function cmd(name){
  const m=document.getElementById('msg');
  m.textContent='...';
  try{
    const r=await fetch('/'+name,{cache:'no-store'});
    m.textContent=await r.text();
  }catch(e){ m.textContent='失败: '+e; }
  clearTimeout(window._t);
  window._t=setTimeout(()=>{m.textContent='';},5000);
}
document.addEventListener('keydown',e=>{
  const k=e.key.toLowerCase();
  if(k==='c')cmd('calib');
  if(k==='r')cmd('reset');
});
</script>
</body></html>
"""


def send_ctrl(port, cmd, timeout=2.0):
    """向 dms_geo 控制口发一条命令，返回回执。"""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout) as sock:
            sock.sendall((cmd + "\n").encode("ascii"))
            sock.settimeout(timeout)
            return sock.recv(256).decode("utf-8", "ignore").strip() or "EMPTY"
    except OSError as exc:
        return "ERR %s" % exc


class Handler(BaseHTTPRequestHandler):
    ctrl_port = 5001
    player = "/dms"

    def log_message(self, *args):
        pass

    def _text(self, body, code=200):
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path

        if path in ("/", "/index.html"):
            data = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        # 播放器转发到同机的 MediaMTX，保持同源，避免混合内容与跨域问题
        if path == "/player":
            self.send_response(302)
            self.send_header("Location", "http://%s:8889%s" % (self.headers.get("Host", "").split(":")[0],
                                                                self.player))
            self.end_headers()
            return

        if path in ("/calib", "/reset", "/status"):
            self._text(send_ctrl(self.ctrl_port, path.lstrip("/")))
            return

        self.send_error(404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--ctrl-port", type=int, default=5001)
    ap.add_argument("--player", default="/dms", help="MediaMTX 上的流路径")
    args = ap.parse_args()

    Handler.ctrl_port = args.ctrl_port
    Handler.player = args.player
    srv = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    print("[ctrl] listen %d, player=%s" % (args.port, args.player), file=sys.stderr)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
