# -*- coding: utf-8 -*-
"""UTA-RLDD 小样本试跑：验证「用清醒段定基线、再判困倦段」这条路通不通

只回答一个问题：同一受试者，清醒段和困倦段的 EAR / 闭眼比例，到底有没有差别？

做法：
    1. 取受试者的 0 类（清醒）片段，用整段 EAR 的 p95 当作这个人的睁眼基线
    2. 把基线换算成闭眼阈 / 睁开阈，固定住
    3. 用同一套阈值分别跑他的 0 类段和 10 类段
    4. 打印每段的闭眼帧比例、PERCLOS、最高等级

判定逻辑直接复用 research/05_geo_judge.py 里的函数和 Fatigue 类，
保证与主系统一致——不是另写一套。

用法：
    python tools/eval_uta.py --uta-root /path/to/UTA-RLDD --subjects 01,02 --len len60
    # 也可用环境变量 DMS_UTA_ROOT 指定数据目录
"""

import argparse
import importlib.util
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
UTA = os.environ.get("DMS_UTA_ROOT", "")

YUNET = os.path.join(ROOT, "models", "face_detection_yunet_2023mar.onnx")
LANDMARK = os.path.join(ROOT, "models", "2d106det.onnx")


def load_judge():
    """按路径导入 05_geo_judge.py（文件名以数字开头，不能直接 import）。"""
    path = os.path.join(ROOT, "research", "05_geo_judge.py")
    spec = importlib.util.spec_from_file_location("geo_judge", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def frames_to_metrics(mod, sess, det, video):
    """跑一段视频，返回每帧的 (ear, mar) 列表；无法测的帧为 nan。"""
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    ears, mars = [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        det.setInputSize((w, h))
        _, faces = det.detect(frame)
        if faces is None or len(faces) == 0:
            ears.append(np.nan)
            mars.append(np.nan)
            continue
        f = max(faces, key=lambda z: z[2] * z[3])
        x, y, bw, bh = f[:4]
        side = max(bw, bh) * 1.5
        s = 192.0 / side
        cx, cy = x + bw / 2, y + bh / 2
        m = np.array([[s, 0, 96 - s * cx], [0, s, 96 - s * cy]], dtype=np.float32)
        crop = cv2.warpAffine(frame, m, (192, 192))
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
        o = sess.run(None, {sess.get_inputs()[0].name: rgb.transpose(2, 0, 1)[None]})[0]
        pts = (o.reshape(-1, 2) + 1.0) * 96.0
        e_l = mod.eye_ear(pts, mod.EYE_SIX_L)
        e_r = mod.eye_ear(pts, mod.EYE_SIX_R)
        mar = mod.mouth_mar(pts)
        ears.append(np.nan if (e_l is None or e_r is None) else 0.5 * (e_l + e_r))
        mars.append(np.nan if mar is None else mar)
    cap.release()
    return np.array(ears), np.array(mars), fps


def judge_clip(mod, ears, mars, fps, ear_base):
    """用固定基线跑判定，返回统计。"""
    close_thr = ear_base * mod.EAR_CLOSE_RATIO
    open_thr = ear_base * mod.EAR_OPEN_RATIO
    tracker = mod.Fatigue(fps)
    closed_state = False
    n_closed = 0
    last = None
    for i, (ear, mar) in enumerate(zip(ears, mars)):
        t = i / fps
        valid = not np.isnan(ear)
        if valid:
            valid = mod.EAR_MIN <= ear <= mod.EAR_MAX
        if valid:
            closed = (ear < open_thr) if closed_state else (ear < close_thr)
            closed_state = closed
            mouth_open = (not np.isnan(mar)) and mar > mod.MAR_THR
        else:
            closed = False
            mouth_open = False
        info = tracker.update(t, closed, mouth_open, valid, closed_strict=closed)
        if closed:
            n_closed += 1
        last = info
    n = len(ears)
    return dict(n=n, n_closed=n_closed, ratio=n_closed / max(n, 1),
                perclos=last["perclos"], level=last["level"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", default="01,02,03,04,05")
    ap.add_argument("--len", default="len60", choices=["len30", "len60"])
    ap.add_argument("--clips", type=int, default=1, help="每个类别取几段")
    ap.add_argument("--uta-root", default=UTA,
                    help="UTA-RLDD Face Cropped Video 目录；也可设 DMS_UTA_ROOT")
    args = ap.parse_args()
    if not args.uta_root or not os.path.isdir(args.uta_root):
        print("[错误] 找不到 UTA-RLDD 数据目录：%s" % (args.uta_root or "未指定"))
        print("  用法：--uta-root /path/to/UTA-RLDD 或设置环境变量 DMS_UTA_ROOT")
        return 2

    mod = load_judge()
    sess = mod.ort.InferenceSession(LANDMARK, providers=["CPUExecutionProvider"])
    det = cv2.FaceDetectorYN.create(YUNET, "", (224, 224), 0.5, 0.3, 5000)

    print("%-6s %-6s %8s %8s %8s %8s %6s" %
          ("受试者", "类别", "基线", "闭眼%", "PERCLOS", "等级", "状态"))
    print("-" * 62)

    summary = []
    for sid in args.subjects.split(","):
        sdir = os.path.join(args.uta_root, args.len, sid)
        alert_dir = os.path.join(sdir, "0")
        drowsy_dir = os.path.join(sdir, "10")
        if not os.path.isdir(alert_dir):
            print("%-6s 跳过（无 0 类）" % sid)
            continue

        # ---- 用清醒段定这个人的基线 ----
        alert_clips = sorted(f for f in os.listdir(alert_dir) if f.endswith(".mp4"))
        if not alert_clips:
            continue
        base_clip = os.path.join(alert_dir, alert_clips[0])
        e_base, _, _ = frames_to_metrics(mod, sess, det, base_clip)
        # 整段 p95：清醒段里睁眼占绝大多数，p95 就是真基线；
        # 比"开头 1 秒"稳，也不受偶发闭眼影响
        valid_e = e_base[~np.isnan(e_base)]
        if len(valid_e) < 10:
            print("%-6s %-6s 关键点几乎全失败，跳过" % (sid, "0"))
            continue
        ear_base = float(np.percentile(valid_e, 95))
        ear_base = min(max(ear_base, 0.15), 0.35)   # 上下限保护

        per_class = {"0": [], "10": []}
        for label, folder in (("0", alert_dir), ("10", drowsy_dir)):
            if not os.path.isdir(folder):
                continue
            clips = sorted(f for f in os.listdir(folder) if f.endswith(".mp4"))[: args.clips]
            for c in clips:
                ears, mars, fps = frames_to_metrics(mod, sess, det, os.path.join(folder, c))
                r = judge_clip(mod, ears, mars, fps, ear_base)
                per_class[label].append(r)
                tag = "清醒" if label == "0" else "困倦"
                print("%-6s %-6s %8.3f %7.1f%% %8.1f%% %6d %s" %
                      (sid, tag, ear_base, r["ratio"] * 100, r["perclos"] * 100,
                       r["level"], c[-13:-4]))

        if per_class["0"] and per_class["10"]:
            summary.append((sid, ear_base, per_class["0"], per_class["10"]))

    print()
    print("=== 每个受试者的汇总（闭眼帧比例）===")
    print("%-6s %8s %22s %22s %8s" % ("受试者", "基线", "清醒段 均值[min~max]", "困倦段 均值[min~max]", "差值"))
    print("-" * 76)
    diffs = []
    for sid, base, al, dr in summary:
        a = np.array([r["ratio"] for r in al]) * 100
        d = np.array([r["ratio"] for r in dr]) * 100
        diffs.append(d.mean() - a.mean())
        print("%-6s %8.3f %7.1f[%5.1f~%5.1f] %7.1f[%5.1f~%5.1f] %+7.1f" %
              (sid, base, a.mean(), a.min(), a.max(), d.mean(), d.min(), d.max(),
               d.mean() - a.mean()))
    if diffs:
        print("\n平均差值 %+.1f 个百分点；差值为正的受试者 %d/%d"
              % (np.mean(diffs), sum(1 for x in diffs if x > 10), len(diffs)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
