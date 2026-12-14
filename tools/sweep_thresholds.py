# 阈值扫描：在 val 上找 01_baseline.py 里那三个阈值的最佳值。
#
# 跑法（在 D:\driver-dms 下）：
#   D:\miniconda3\envs\yolo\python.exe tools\sweep_thresholds.py
#
# 只在 val 上扫，别在 test 上扫——test 是留到最后报成绩用的，
# 拿它调参就等于提前把答案看了，成绩会虚高。

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "research"))

import cv2
import numpy as np

import dataset
import features


def load_rows(split):
    rows = []
    for img_path, label, lm in dataset.load_split(split):
        gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        f = features.extract(gray, lm)
        if f is not None:
            rows.append((label, f))
    return rows


def score(rows, th_yawn, th_sleep, th_sclera, th_md):
    cm = np.zeros((3, 3), dtype=int)
    for label, f in rows:
        if f["n2m"] >= th_yawn or f["mouth_dark"] >= th_md:
            pred = "yawning"
        elif f["sclera"] <= th_sclera or f["n2m"] <= th_sleep:
            pred = "microsleep"
        else:
            pred = "alert"
        cm[dataset.CLS2ID[label], dataset.CLS2ID[pred]] += 1
    recalls = [cm[i, i] / max(1, cm[i].sum()) for i in range(3)]
    return float(np.mean(recalls)), recalls, cm


def main():
    rows = load_rows("val")
    print("val 共 %d 帧" % len(rows))

    best = (0.0, None)
    for ty in np.arange(0.68, 0.86, 0.02):
        for ts in np.arange(0.40, 0.62, 0.01):
            for tc in np.arange(-4, 7, 1.0):
                m, rec, _ = score(rows, ty, ts, tc, 0.72)
                if m > best[0]:
                    best = (m, (ty, ts, tc, rec))

    m, (ty, ts, tc, rec) = best
    print("最佳宏平均召回 %.1f%%" % (m * 100))
    print("  TH_YAWN   = %.2f" % ty)
    print("  TH_SLEEP  = %.2f" % ts)
    print("  TH_SCLERA = %.1f" % tc)
    print("  各类召回 alert %.1f%%  microsleep %.1f%%  yawning %.1f%%" % tuple(r * 100 for r in rec))


if __name__ == "__main__":
    main()
