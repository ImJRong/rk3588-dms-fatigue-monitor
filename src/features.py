# 手工特征：只用标注里的 5 个关键点 + 图像灰度，不训练任何模型。
#
# 只有一个入口 extract(gray, landmarks)，返回 dict。特征都是无量纲的比例，
# 这样换个人、换个拍摄距离也能用。

import math

import cv2
import numpy as np


def _blur(gray):
    # 夜间画面噪点多，先轻微模糊再量亮度
    return cv2.GaussianBlur(gray, (3, 3), 0)


def _crop(img, cx, cy, hw, hh):
    h, w = img.shape[:2]
    x0 = int(max(0, cx - hw))
    x1 = int(min(w, cx + hw))
    y0 = int(max(0, cy - hh))
    y1 = int(min(h, cy + hh))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return img[y0:y1, x0:x1]


def extract(gray, landmarks):
    """landmarks = [[左眼x,左眼y], [右眼x,右眼y], [鼻尖], [左嘴角], [右嘴角]]"""
    le, re, nose, ml, mr = landmarks
    ed = math.dist(le, re)
    if ed < 8:
        return None

    img = _blur(gray)

    ec = ((le[0] + re[0]) / 2.0, (le[1] + re[1]) / 2.0)   # 两眼中点
    mc = ((ml[0] + mr[0]) / 2.0, (ml[1] + mr[1]) / 2.0)   # 嘴中点

    feat = {
        "eye_d": ed,
        "n2m": math.dist(nose, mc) / ed,                  # 鼻尖到嘴中点 / 眼距
        "mouth_w": math.dist(ml, mr) / ed,                # 嘴角间距 / 眼距
    }

    # 眼球结构：左右两侧是巩膜(白)，中间是虹膜(暗)。睁眼时两侧明显比中间亮，
    # 闭眼时三块都差不多暗。这个差值就是对「睁没睁眼」的量化。
    diffs = []
    for pt in (le, re):
        p = _crop(img, pt[0], pt[1], ed * 0.24, ed * 0.14)
        if p is None:
            continue
        p = p.astype(np.float32)
        c = p.shape[1] // 3
        if c < 2:
            continue
        side = (p[:, :c].mean() + p[:, 2 * c:].mean()) / 2.0
        mid = p[:, c:2 * c].mean()
        diffs.append(side - mid)
    if not diffs:
        return None
    feat["sclera"] = float(np.mean(diffs))

    # 嘴部：张嘴时口腔是暗的，占整个嘴部框的比例会明显变大
    mw = math.dist(ml, mr)
    mp = _crop(img, mc[0], mc[1], mw * 0.5, mw * 0.35)
    cp = _crop(img, ec[0], ec[1] + ed * 0.75, ed * 1.1, ed * 0.22)   # 脸颊当皮肤参考
    if mp is not None and cp is not None and cp.size > 20:
        skin = float(np.median(cp)) + 1.0
        feat["mouth_dark"] = float((mp < skin * 0.75).mean())
    else:
        feat["mouth_dark"] = 0.0

    return feat
