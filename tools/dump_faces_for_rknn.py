# -*- coding: utf-8 -*-
"""把视频逐帧裁成 192x192 人脸，供 RKNN 模拟器复算（PC 端，Windows 跑）

为什么要在 PC 上先裁好：
  RKNN 的输入就是「裁好的 192x192 RGB」，板端也是这么喂的。
  把裁脸这一步固定在 PC 做，WSL 那边就只需要 numpy + rknn，
  不用装 opencv，避免两个环境的预处理不一致。

产出（outputs/int8test/）：
  faces_rgb.npy   uint8  [N,192,192,3]  RGB 原值 0~255（模型内部自己归一化）
  onnx_pts.npy    float32[N,106,2]      ONNX 输出，范围 [-1,1]，未换算
  meta.npz        time / frame / score  每帧对应的时间与检测分

用法：
  python tools/dump_faces_for_rknn.py test3
"""

import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

ONNX = os.path.join(ROOT, "models", "2d106det_fixed.onnx")
YUNET = os.path.join(ROOT, "models", "face_detection_yunet_2023mar.onnx")
OUT_DIR = os.path.join(ROOT, "outputs", "int8test")

IN_SIZE = 192
CROP_SCALE = 1.5      # 与板端 face_landmark.cpp 保持一致
SCORE_MIN = 0.5


def crop_face(img, det):
    """按 bbox 中心裁 192x192（不旋转），返回 (裁剪图, 检测分)。"""
    h, w = img.shape[:2]
    det.setInputSize((w, h))
    _, faces = det.detect(img)
    if faces is None or len(faces) == 0:
        return None, 0.0
    f = max(faces, key=lambda z: z[2] * z[3])   # 取面积最大的脸
    x, y, bw, bh = f[:4]
    score = float(f[-1])
    side = max(bw, bh) * CROP_SCALE
    if side < 8:
        return None, score
    s = IN_SIZE / side
    cx, cy = x + bw / 2.0, y + bh / 2.0
    m = np.array([[s, 0, IN_SIZE / 2 - s * cx],
                  [0, s, IN_SIZE / 2 - s * cy]], dtype=np.float32)
    return cv2.warpAffine(img, m, (IN_SIZE, IN_SIZE)), score


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "test3"
    video = os.path.join(ROOT, "data", "videos", name + ".mp4")
    if not os.path.isfile(video):
        print("[错误] 找不到视频:", video)
        return 1

    os.makedirs(OUT_DIR, exist_ok=True)
    det = cv2.FaceDetectorYN.create(YUNET, "", (320, 320), SCORE_MIN, 0.3, 5000)
    sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name

    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    faces, pts, times, idxs, scores = [], [], [], [], []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        crop, score = crop_face(frame, det)
        if crop is not None and score >= SCORE_MIN:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.uint8)
            # ONNX 输入：NCHW、float32、0~255（模型内部做 (x-127.5)/128）
            x_in = rgb.astype(np.float32).transpose(2, 0, 1)[None]
            out = sess.run(None, {iname: x_in})[0].reshape(-1, 2)
            faces.append(rgb)
            pts.append(out.astype(np.float32))
            times.append(i / fps)
            idxs.append(i)
            scores.append(score)
        i += 1
    cap.release()

    if not faces:
        print("[错误] 一帧都没检出人脸")
        return 1

    faces = np.stack(faces)
    pts = np.stack(pts)
    np.save(os.path.join(OUT_DIR, "faces_rgb.npy"), faces)
    np.save(os.path.join(OUT_DIR, "onnx_pts.npy"), pts)
    np.savez(os.path.join(OUT_DIR, "meta.npz"),
             time=np.array(times, dtype=np.float32),
             frame=np.array(idxs, dtype=np.int32),
             score=np.array(scores, dtype=np.float32),
             fps=np.float32(fps))

    print("视频 %s：共 %d 帧，检出人脸 %d 帧，fps %.1f" % (name, i, len(faces), fps))
    print("输出目录", OUT_DIR)
    print("  faces_rgb.npy %s" % (faces.shape,))
    print("  onnx_pts.npy  %s" % (pts.shape,))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
