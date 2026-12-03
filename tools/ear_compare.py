# -*- coding: utf-8 -*-
"""对比几种「眼睛张开度」算法在同一批脸上的区分度（PC 端分析，不参与部署）

现在的算法（V1）：
    10 个眼睛点里，取最左/最右两个当眼角，其余 8 个点到「眼角连线」的
    垂直距离取绝对值平均，×2 ÷ 眼宽。

V2 有符号平均：上下眼睑分开算，用「上睑平均高度 − 下睑平均高度」÷ 眼宽。
    区别在于不再取绝对值——闭眼时上下几乎重合，相减接近 0。

V3 稳健最大间距：上睑取最高的两个点的均值，下睑取最低的两个点的均值，
    两者相减 ÷ 眼宽。闭眼时这个差值会明显塌下去。

V4 最小间距（我上一轮提的那个）：上睑与下睑所有点对里最小的垂直距离。
    理论上是想「眼缝」，但眼角附近本来就贴在一起，预计会失效——用它来验证。

判据：同一批脸上，「睁眼」和「闭眼」两组的中位数比值越大，区分度越好。

用法：
    python tools/ear_compare.py            # 三张自拍 + test4 抽样帧
"""

import csv
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ONNX = os.path.join(ROOT, "models", "2d106det_fixed.onnx")
YUNET = os.path.join(ROOT, "models", "face_detection_yunet_2023mar.onnx")

IN_SIZE = 192
CROP_SCALE = 1.5
EYE_L = list(range(33, 43))   # 画面左眼
EYE_R = list(range(87, 97))   # 画面右眼


def crop_face(img, det):
    h, w = img.shape[:2]
    det.setInputSize((w, h))
    _, faces = det.detect(img)
    if faces is None or len(faces) == 0:
        return None
    f = max(faces, key=lambda z: z[2] * z[3])
    x, y, bw, bh = f[:4]
    side = max(bw, bh) * CROP_SCALE
    if side < 8:
        return None
    s = IN_SIZE / side
    cx, cy = x + bw / 2.0, y + bh / 2.0
    m = np.array([[s, 0, IN_SIZE / 2 - s * cx],
                  [0, s, IN_SIZE / 2 - s * cy]], dtype=np.float32)
    return cv2.warpAffine(img, m, (IN_SIZE, IN_SIZE))


def eye_metrics(pts, idx):
    """返回该眼的 4 种张开度指标；pts 为 106x2（192 空间）。"""
    p = pts[idx]
    i_l = int(np.argmin(p[:, 0]))
    i_r = int(np.argmax(p[:, 0]))
    lx, ly = p[i_l]
    rx, ry = p[i_r]
    dx, dy = rx - lx, ry - ly
    w = float(np.hypot(dx, dy))
    if w < 1.0:
        return None
    # 眼角连线的法向：投影值 >0 在一侧（上睑），<0 在另一侧（下睑）
    nx, ny = -dy / w, dx / w
    proj = (p[:, 0] - lx) * nx + (p[:, 1] - ly) * ny
    mask = np.ones(len(p), bool)
    mask[[i_l, i_r]] = False
    v = proj[mask]

    # V1 现行：绝对值平均 ×2
    v1 = 2.0 * np.abs(v).mean() / w

    # 统一符号方向：让大部分点为正的那一侧当「上睑」
    if np.median(v) < 0:
        v = -v

    up = v[v > 0]
    dn = v[v <= 0]
    if len(up) == 0 or len(dn) == 0:
        return None

    # V2 有符号平均
    v2 = (up.mean() - dn.mean()) / w

    # V3 稳健最大间距：上睑最高两点均值 − 下睑最低两点均值
    up_top = np.sort(up)[-2:].mean()
    dn_bot = np.sort(dn)[:2].mean()
    v3 = max(0.0, up_top - dn_bot) / w

    # V4 最小间距：所有上睑×下睑点对里最小的间距
    v4 = max(0.0, float((up[:, None] - dn[None, :]).min())) / w

    return v1, v2, v3, v4


def run(img, det, sess, iname):
    crop = crop_face(img, det)
    if crop is None:
        return None
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
    out = sess.run(None, {iname: rgb.transpose(2, 0, 1)[None]})[0].reshape(-1, 2)
    pts = (out + 1.0) * 96.0
    a = eye_metrics(pts, EYE_L)
    b = eye_metrics(pts, EYE_R)
    if a is None or b is None:
        return None
    return tuple(0.5 * (a[i] + b[i]) for i in range(4))


def main():
    det = cv2.FaceDetectorYN.create(YUNET, "", (320, 320), 0.5, 0.3, 5000)
    sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name

    print("=== 一、三张自拍（人工确认睁/闭）===")
    print("%-16s %8s %8s %8s %8s" % ("图片", "V1现行", "V2有符号", "V3最大距", "V4最小距"))
    photos = [("睁眼 alert", "data/selfie/alert/03_alert.jpg"),
              ("闭眼 microsleep", "data/selfie/microsleep/01_microsleep.jpg"),
              ("打哈欠 yawning", "data/selfie/yawning/02_yawning.jpg")]
    rows = {}
    for name, rel in photos:
        p = os.path.join(ROOT, rel)
        if not os.path.isfile(p):
            print("  缺", rel)
            continue
        img = cv2.imread(p)
        r = run(img, det, sess, iname)
        if r is None:
            print("  %-16s 检测失败" % name)
            continue
        rows[name] = r
        print("%-16s %8.3f %8.3f %8.3f %8.3f" % (name, r[0], r[1], r[2], r[3]))

    if "睁眼 alert" in rows and "闭眼 microsleep" in rows:
        o, c = rows["睁眼 alert"], rows["闭眼 microsleep"]
        print("\n睁眼/闭眼 比值（越大越好）：")
        for i, tag in enumerate(["V1 现行", "V2 有符号", "V3 最大距", "V4 最小距"]):
            print("  %-9s %.2f" % (tag, o[i] / max(c[i], 1e-6)))

    # 二、视频抽样：看两种状态的分布能不能自动分开
    vid = os.path.join(ROOT, "data", "videos", "test4.mp4")
    if os.path.isfile(vid):
        print("\n=== 二、test4 抽样 400 帧（取分布低/高分位）===")
        cap = cv2.VideoCapture(vid)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, n // 400)
        vals = []
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step == 0:
                r = run(frame, det, sess, iname)
                if r:
                    vals.append(r)
            i += 1
        cap.release()
        if vals:
            arr = np.array(vals)
            print("样本 %d 帧" % len(arr))

            def fisher(col):
                """两簇可分性：类间方差 / 类内方差。越大越容易定阈值。"""
                a, b = col.copy(), col.copy()
                thr = np.median(col)
                for _ in range(5):
                    lo = col[col <= thr]
                    hi = col[col > thr]
                    if len(lo) < 2 or len(hi) < 2:
                        return 0.0
                    thr = 0.5 * (lo.mean() + hi.mean())
                lo = col[col <= thr]
                hi = col[col > thr]
                if len(lo) < 2 or len(hi) < 2:
                    return 0.0
                return (hi.mean() - lo.mean()) ** 2 / (lo.var() + hi.var() + 1e-9)

            for i, tag in enumerate(["V1 现行", "V2 有符号", "V3 最大距", "V4 最小距"]):
                col = arr[:, i]
                lo, hi = np.percentile(col, 5), np.percentile(col, 95)
                print("  %-9s 低5%% %.3f  中位 %.3f  高95%% %.3f  比值 %.2f  可分性 %.1f"
                      % (tag, lo, np.median(col), hi, hi / max(lo, 1e-6), fisher(col)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
