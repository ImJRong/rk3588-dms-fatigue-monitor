# 在真实视频上跑一遍完整流程：人脸检测 → 状态分类 → PERCLOS 时间窗
#
# 这是整条链路的最终形态，也就是手册里写在最后的那一步。
#
# 跑法（在 D:\driver-dms 下）：
#   D:\miniconda3\envs\yolo\python.exe src\04_perclos_demo.py 视频路径
#   D:\miniconda3\envs\yolo\python.exe src\04_perclos_demo.py 视频路径 结果.mp4
#   D:\miniconda3\envs\yolo\python.exe src\04_perclos_demo.py 视频路径 结果.mp4 10    （第三个参数是 fps）
#
# 输出：视频左上角画三个仪表——单帧状态 / PERCLOS 进度条 / 报警灯。
#       另存一份 CSV，每帧的状态和 PERCLOS 值，方便画曲线写报告。

import csv
import os
import sys
import time

import cv2
import numpy as np

import perclos as pc
from importlib import import_module

# 复用 03 里的模型加载和分类函数，不重复写一遍
_m = import_module("03_pipeline")
load_models = _m.load_models
classify_face = _m.classify_face
detect_faces = _m.detect_faces
crop_face = _m.crop_face
CLASSES = _m.CLASSES
CLASS_CN = _m.CLASS_CN
CLASS_COLOR = _m.CLASS_COLOR

# ============ 配置区 ============
WINDOW_SEC = 30.0
PERCLOS_WARN = 0.15
PERCLOS_ALARM = 0.30
YAWN_WARN = 3.0
ALARM_NEED = 3           # 连续 3 次窗口判定疲劳才点亮报警灯


def _fit_text(vis, text, x, y, max_w, fs, color, thick=1):
    """画一行字，如果超出 max_w 就自动缩小字号，直到塞得进去。
    小视频（FL3D 裁出来的图只有 200 多像素宽）上不这么做文字会顶出面板。
    """
    fs = max(fs, 0.25)
    for _ in range(24):
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, thick)
        if tw <= max_w or fs <= 0.26:
            break
        fs -= 0.02
    cv2.putText(vis, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, fs, color, thick, cv2.LINE_AA)
    return fs


def draw_dashboard(vis, state, conf, info, alarm_on, fps=10.0):
    """在画面左上角画一个仪表板。

    面板尺寸跟着画面宽度走，不然小视频（FL3D 出来的图只有 200 多像素宽）会被裁掉。
    """
    h, w = vis.shape[:2]
    panel_w = min(w, 340)
    scale = panel_w / 340.0          # 画面窄就把字号等比缩小
    panel_h = int(122 * max(scale, 0.62))

    # 半透明黑底，避免压住脸
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.62, vis, 0.38, 0, vis)

    fs_big = max(0.5, 0.7 * scale)
    fs_mid = max(0.38, 0.5 * scale)
    fs_sml = max(0.38, 0.46 * scale)
    thick = 2 if scale > 0.75 else 1
    pad = int(8 * scale)

    y = int(26 * max(scale, 0.7))
    # 第一行：单帧状态（没检到脸就不写"清醒"，免得看起来像模型判断出来的）
    if state == "none":
        _fit_text(vis, "未检测到人脸", pad, y, panel_w - 2 * pad,
                  fs_big, (150, 150, 150), thick)
    else:
        color = CLASS_COLOR.get(state, (200, 200, 200))
        _fit_text(vis, "%s %.2f" % (CLASS_CN.get(state, "-"), conf), pad, y,
                  panel_w - 2 * pad, fs_big, color, thick)

    # 第二行：PERCLOS 进度条
    y += int(34 * max(scale, 0.7))
    cv2.putText(vis, "PERCLOS", (pad, y), cv2.FONT_HERSHEY_SIMPLEX, fs_mid,
                (220, 220, 220), 1, cv2.LINE_AA)
    label_w = int(84 * scale)
    pct_w = int(44 * scale)
    bar_x = label_w
    bar_w = max(30, panel_w - bar_x - pct_w)
    bar_h = max(7, int(14 * scale))
    bar_y = y - bar_h + 2
    cv2.rectangle(vis, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (90, 90, 90), 1)
    fill = int(bar_w * min(1.0, info["perclos"]))
    if info["perclos"] >= PERCLOS_ALARM:
        bar_color = (60, 60, 235)
    elif info["perclos"] >= PERCLOS_WARN:
        bar_color = (60, 170, 245)
    else:
        bar_color = (110, 210, 110)
    cv2.rectangle(vis, (bar_x, bar_y), (bar_x + fill, bar_y + bar_h), bar_color, -1)
    cv2.putText(vis, "%.0f%%" % (info["perclos"] * 100), (bar_x + bar_w + 4, y),
                cv2.FONT_HERSHEY_SIMPLEX, fs_mid, (230, 230, 230), 1, cv2.LINE_AA)

    # 第三行：报警灯 + 等级 + 哈欠次数
    y += int(32 * max(scale, 0.7))
    r = max(5, int(9 * scale))
    lamp_color = (60, 60, 235) if alarm_on else (95, 95, 95)
    cx = pad + r
    cv2.circle(vis, (cx, y - r // 2), r, lamp_color, -1)
    cv2.circle(vis, (cx, y - r // 2), r, (240, 240, 240), 1)
    # 窄画面用短名字，不然塞不下
    if scale < 0.75:
        short = {0: "正常", 1: "轻疲", 2: "重疲"}[info["level"]]
    else:
        short = pc.LEVEL_NAME[info["level"]]
    if alarm_on:
        short = "报警!" + short
    tx = cx + r + int(6 * scale)
    _fit_text(vis, "%s  哈欠%d次" % (short, info["yawns"]), tx, y,
              panel_w - tx - pad, fs_sml, (235, 235, 235), 1)

    # 预热期还没满一个窗口时，面板右下角标一句，免得看视频的人以为程序坏了
    if info.get("warmup"):
        _fit_text(vis, "预热%.0f/%.0fs" % (info["frames"] / max(fps, 1e-6), WINDOW_SEC),
                  int(panel_w * 0.55), panel_h - int(4 * max(scale, 0.7)),
                  int(panel_w * 0.45) - pad, fs_sml * 0.9, (150, 150, 150), 1)
    return vis


def main():
    if len(sys.argv) < 2:
        print("用法：04_perclos_demo.py <视频> [输出mp4] [fps]")
        raise SystemExit(1)

    video = sys.argv[1]
    out_video = sys.argv[2] if len(sys.argv) > 2 else ""
    fps_arg = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit("打不开视频：%s" % video)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = fps_arg if fps_arg > 0 else (cap.get(cv2.CAP_PROP_FPS) or 25.0)

    detector, sess, input_name = load_models()

    tracker = pc.PERCLOS(fps=fps, window_sec=WINDOW_SEC,
                         perclos_warn=PERCLOS_WARN, perclos_alarm=PERCLOS_ALARM,
                         yawn_warn=YAWN_WARN)
    alarm = pc.AlarmFilter(need=ALARM_NEED)

    writer = None
    if out_video:
        writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    csv_path = os.path.join("outputs", "perclos_" + os.path.splitext(os.path.basename(video))[0] + ".csv")
    os.makedirs("outputs", exist_ok=True)
    csv_f = open(csv_path, "w", newline="", encoding="utf-8")
    csv_w = csv.writer(csv_f)
    csv_w.writerow(["frame", "time_sec", "state", "conf", "perclos", "yawn_per_min",
                    "level", "alarm", "yawns", "warmup"])

    print("视频 %s  %dx%d  %d 帧  %.0f fps  窗口 %.0f 秒"
          % (os.path.basename(video), w, h, n_total, fps, WINDOW_SEC))
    print("PERCLOS 阈值：警告 %.0f%%，报警 %.0f%%" % (PERCLOS_WARN * 100, PERCLOS_ALARM * 100))
    print("")

    idx = 0
    alarm_frames = 0
    no_face_frames = 0
    state_count = {c: 0 for c in CLASSES}
    times = []
    # 记录报警第一次出现的时刻，写报告时有用
    first_alarm_sec = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()

        faces = detect_faces(detector, frame)
        state, conf = "alert", 0.0
        boxes = []
        no_face = True
        if len(faces) > 0:   # faces 是 numpy 数组，不能直接 if faces
            # 多张脸时只跟最大的那张（司机位）
            faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
            crop = crop_face(frame, faces[0][:4])
            if crop is not None and crop.size > 0:
                state, conf = classify_face(sess, input_name, crop)
                boxes = [faces[0][:4]]
                no_face = False

        # 没检测到脸就不喂时间窗。否则等于"假设他还清醒"，
        # 白白把 PERCLOS 稀释低，该报的警报不出来
        if no_face:
            no_face_frames += 1
            info = tracker.status()
            alarm_on = False
        else:
            info = tracker.update(state)
            alarm_on = alarm.feed(info["level"], pc.LEVEL_WARN)
            if alarm_on:
                alarm_frames += 1
                if first_alarm_sec is None:
                    first_alarm_sec = idx / fps
            state_count[state] += 1
        times.append((time.perf_counter() - t0) * 1000)

        csv_w.writerow([idx, "%.2f" % (idx / fps), "none" if no_face else state, "%.3f" % conf,
                        "%.4f" % info["perclos"], "%.2f" % info["yawn_per_min"],
                        info["level"], int(alarm_on), info["yawns"], int(info.get("warmup", False))])

        vis = frame.copy()
        # 画检测框
        for b in boxes:
            x, y, bw, bh = [int(v) for v in b]
            cv2.rectangle(vis, (x, y), (x + bw, y + bh), CLASS_COLOR[state], 2)
        vis = draw_dashboard(vis, "none" if no_face else state, conf, info, alarm_on, fps)
        if writer is not None:
            writer.write(vis)

        idx += 1
        if idx % 50 == 0:
            print("  %d/%d 帧  PERCLOS %.0f%%  %s"
                  % (idx, n_total, info["perclos"] * 100, pc.LEVEL_NAME[info["level"]]), flush=True)

    cap.release()
    if writer is not None:
        writer.release()
    csv_f.close()

    print("")
    print("处理完成：%d 帧，平均 %.1f ms/帧" % (idx, np.mean(times) if times else 0))
    print("窗口内最终 PERCLOS %.1f%%（%d 帧）" % (info["perclos"] * 100, info["frames"]))
    print("单帧状态分布：%s" % "  ".join("%s %d" % (CLASS_CN[c], state_count[c]) for c in CLASSES))
    if no_face_frames:
        print("未检测到人脸 %d 帧（%.1f%%），这些帧不参与统计"
              % (no_face_frames, 100.0 * no_face_frames / max(1, idx)))
    print("报警帧数 %d（%.1f%%）" % (alarm_frames, 100.0 * alarm_frames / max(1, idx)))
    if first_alarm_sec is not None:
        print("首次报警在 %.1f 秒" % first_alarm_sec)
    print("每帧数据已存 %s" % csv_path)
    if out_video:
        print("视频已存 %s" % out_video)


if __name__ == "__main__":
    main()
