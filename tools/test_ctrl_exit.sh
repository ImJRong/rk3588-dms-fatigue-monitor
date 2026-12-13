#!/bin/sh
# 验证：客户端连着但不发数据时，视频跑完后进程能否正常退出（析构里 join 不能挂死）
cd "$HOME/dms2" || exit 1
DMS_AUTO_CALIB=1 ./build/dms_geo "$HOME/dms/data/videos/test3.mp4" - > /tmp/ce.log 2>&1 &
APP=$!
sleep 1
python3 -c "
import socket,time
s=socket.create_connection(('127.0.0.1',5001))
time.sleep(20)
" &
PY=$!
i=0
while kill -0 "$APP" 2>/dev/null; do
  i=$((i+1)); [ "$i" -gt 60 ] && break
  sleep 0.5
done
if kill -0 "$APP" 2>/dev/null; then
  echo "RESULT=HANG"
  kill -9 "$APP"
else
  echo "RESULT=EXIT_OK"
fi
wait "$PY" 2>/dev/null
grep -E "逐帧结果|总帧" /tmp/ce.log | tail -2
rm -f /tmp/ce.log
