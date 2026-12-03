# -*- coding: utf-8 -*-
"""
2D106 人脸关键点检查工具

用途：把任意照片/视频喂给 YuNet + 2d106det，输出「原图 + 网络输入 + 106 点」三联图，
      终端同时打印检测分数和左右眼 EAR，用来亲眼判断关键点准不准。

用法（在项目根目录 D:\\driver-dms 下）：
    python tools\\check_landmark.py 某张图.jpg
    python tools\\check_landmark.py D:\\some\\folder            # 整个目录
    python tools\\check_landmark.py 视频.mp4 --every 0.5        # 视频每 0.5 秒抽一帧

输出：
    output\\landmark\\<文件名>_check.jpg    三联图（原图+框 / 192 输入 / 106 点）
    output\\landmark\\summary.csv           每张的分数与 EAR

依赖：opencv-python、numpy、onnxruntime（conda 的 yolo 环境已具备）

说明：
  · 网络输入固定 192x192，内容为「以人脸框中心为中心、边长 max(宽,高)*1.5 的正方形」。
  · 模型内部已含 (x-127.5)/128 归一化，这里直接喂 0~255 的 RGB 原值，不要再除。
  · EAR = 眼睛高度 / 宽度。睁眼约 0.20~0.30，闭眼约 0.10 以下。
"""

import argparse
import csv
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YUNET_MODEL = os.path.join(ROOT, "models", "face_detection_yunet_2023mar.onnx")
LANDMARK_MODEL = os.path.join(ROOT, "models", "2d106det.onnx")
OUT_DIR = os.path.join(ROOT, "outputs", "landmark")

# 106 点中眼睛轮廓的索引（已用可视化核对：33-42 为画面左眼，87-96 为画面右眼）
EYE_LEFT = list(range(33, 43))
EYE_RIGHT = list(range(87, 97))
MOUTH = list(range(52, 80))

CELL_H = 320
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def imread_any(path):
    """支持中文路径的读图（cv2.imread 在 Windows 下遇到中文路径会返回 None）。"""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def imwrite_any(path, img):
    ext = os.path.splitext(path)[1] or ".jpg"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(path)
    return ok


def eye_ear(pts, idx):
    """用几何法算单只眼睛的 EAR，不依赖点的排列顺序。

    取 x 最小/最大的两个点作为左右眼角，其距离为「宽」；
    其余点投影到眼角连线的法向上，垂直距离的平均值 ×2 为「高」。
    """
    p = pts[idx]
    i_l, i_r = int(np.argmin(p[:, 0])), int(np.argmax(p[:, 0]))
    left, right = p[i_l], p[i_r]
    w = float(np.linalg.norm(right - left))
    if w < 1.0:
        return None
    d = (right - left) / w
    normal = np.array([-d[1], d[0]])
    others = np.delete(p, [i_l, i_r], axis=0)
    return float(2.0 * np.abs((others - left) @ normal).mean() / w)


def to_cell(img, h=CELL_H):
    if img is None or img.size == 0:
        return np.full((h, h, 3), 45, np.uint8)
    s = h / img.shape[0]
    return cv2.resize(img, (max(1, int(img.shape[1] * s)), h), interpolation=cv2.INTER_AREA)


def with_caption(img, text):
    bar = np.zeros((26, img.shape[1], 3), np.uint8)
    cv2.putText(bar, text, (4, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                cv2.LINE_AA)
    return np.vstack([bar, img])


def pad_width(img, w):
    if img.shape[1] >= w:
        return img
    return cv2.copyMakeBorder(img, 0, 0, 0, w - img.shape[1], cv2.BORDER_CONSTANT,
                              value=(0, 0, 0))


def process(img, sess, iname):
    """对单张 BGR 图跑完整流程，返回 (三联图, 记录字典)。无人脸时返回 (None, None)。"""
    h, w = img.shape[:2]
    det = cv2.FaceDetectorYN.create(YUNET_MODEL, "", (w, h), 0.5, 0.3, 5000)
    _, faces = det.detect(img)
    if faces is None or len(faces) == 0:
        return None, None

    f = max(faces, key=lambda z: z[2] * z[3])
    x, y, bw, bh = f[:4]
    score = float(f[-1])

    # 按 bbox 中心裁正方形，边长取 max(w,h)*1.5，缩放到 192
    side = max(bw, bh) * 1.5
    scale = 192.0 / side
    cx, cy = x + bw / 2.0, y + bh / 2.0
    m = np.array([[scale, 0, 96 - scale * cx], [0, scale, 96 - scale * cy]], dtype=np.float32)
    crop = cv2.warpAffine(img, m, (192, 192), flags=cv2.INTER_LINEAR)

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
    out = sess.run(None, {iname: rgb.transpose(2, 0, 1)[None]})[0].reshape(-1, 2)
    pts = (out + 1.0) * 96.0  # 输出范围 [-1,1]，换算成 192 像素坐标

    e_l = eye_ear(pts, EYE_LEFT)
    e_r = eye_ear(pts, EYE_RIGHT)
    valid = [v for v in (e_l, e_r) if v is not None]
    e_mean = float(np.mean(valid)) if valid else float("nan")

    # 三联图：原图带框 / 网络输入 / 106 点
    left_img = img.copy()
    cv2.rectangle(left_img, (int(x), int(y)), (int(x + bw), int(y + bh)), (0, 220, 0), 3)
    mid_img = crop.copy()

    right_img = cv2.resize(crop, (192 * 2, 192 * 2), interpolation=cv2.INTER_CUBIC)
    for i, (px, py) in enumerate(pts):
        color = (0, 255, 255)
        if i in EYE_LEFT or i in EYE_RIGHT:
            color = (0, 255, 0)
        elif i in MOUTH:
            color = (255, 0, 255)
        cv2.circle(right_img, (int(px * 2), int(py * 2)), 3, color, -1)

    c1 = with_caption(to_cell(left_img), "detect score %.3f" % score)
    c2 = with_caption(to_cell(mid_img), "net input 192x192")
    c3 = with_caption(to_cell(right_img), "106 pts  EAR %.3f" % e_mean)
    row = np.hstack([pad_width(c1, CELL_H), pad_width(c2, CELL_H), pad_width(c3, CELL_H)])

    rec = {
        "score": score,
        "ear_left": e_l if e_l is not None else float("nan"),
        "ear_right": e_r if e_r is not None else float("nan"),
        "ear_mean": e_mean,
        "box_w": int(bw),
        "box_h": int(bh),
    }
    return row, rec


def collect_inputs(path, every):
    """把输入路径展开成 [(名字, 读图函数)]，支持图片、目录、视频抽帧。"""
    items = []
    if os.path.isdir(path):
        for root, _, files in os.walk(path):  # 递归，支持按类别分子目录
            for name in sorted(files):
                if name.lower().endswith(IMG_EXT):
                    items.append((name, os.path.join(root, name)))
        return items, None

    if os.path.isfile(path) and path.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
        return [], path

    if os.path.isfile(path):
        return [(os.path.basename(path), path)], None

    return items, None


def main():
    ap = argparse.ArgumentParser(description="2D106 关键点检查：出三联图 + EAR")
    ap.add_argument("input", nargs="?",
                    default=os.path.join(ROOT, "data", "selfie"),
                    help="图片文件、图片目录或视频文件；不填默认跑 data/selfie 那三张自拍")
    ap.add_argument("--every", type=float, default=1.0, help="视频抽帧间隔（秒），默认 1.0")
    ap.add_argument("--out", default=OUT_DIR, help="输出目录")
    args = ap.parse_args()

    for p in (YUNET_MODEL, LANDMARK_MODEL):
        if not os.path.isfile(p):
            print("[错误] 找不到模型: %s" % p)
            return 1

    os.makedirs(args.out, exist_ok=True)
    sess = ort.InferenceSession(LANDMARK_MODEL, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name

    rows = []
    records = []

    items, video = collect_inputs(args.input, args.every)

    if video:
        cap = cv2.VideoCapture(video)
        if not cap.isOpened():
            print("[错误] 打不开视频: %s" % video)
            return 1
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, int(round(fps * args.every)))
        idx = 0
        stem = os.path.splitext(os.path.basename(video))[0]
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                name = "%s_%05d" % (stem, idx)
                rows.append((name, frame))
            idx += 1
        cap.release()
    else:
        if not items:
            print("[错误] 没找到可处理的图片: %s" % args.input)
            return 1
        for name, path in items:
            img = imread_any(path)
            if img is None:
                print("[跳过] 读不到: %s" % path)
                continue
            rows.append((os.path.splitext(name)[0], img))

    print("共 %d 帧待处理\n" % len(rows))
    print("%-32s %8s %8s %8s %8s" % ("名称", "检测分", "左眼EAR", "右眼EAR", "均值"))
    print("-" * 70)

    for name, img in rows:
        row, rec = process(img, sess, iname)
        if row is None:
            print("%-32s %8s %8s %8s %8s" % (name[:32], "-", "未检出人脸", "", ""))
            continue
        dst = os.path.join(args.out, name + "_check.jpg")
        imwrite_any(dst, row)
        records.append(dict(name=name, **rec))
        print("%-32s %8.3f %8.3f %8.3f %8.3f" %
              (name[:32], rec["score"], rec["ear_left"], rec["ear_right"], rec["ear_mean"]))

    if records:
        csv_path = os.path.join(args.out, "summary.csv")
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as fp:
            w = csv.DictWriter(fp, fieldnames=list(records[0].keys()))
            w.writeheader()
            w.writerows(records)
        vals = [r["ear_mean"] for r in records if not np.isnan(r["ear_mean"])]
        if vals:
            print("\nEAR 范围 %.3f ~ %.3f  中位数 %.3f" %
                  (min(vals), max(vals), float(np.median(vals))))
        print("结果目录: %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
