# 手工特征基线：C 方案。
#
# 做什么：只用标注里的 5 个关键点 + 图像灰度算几个比例，再用一套阈值规则
#         判「清醒 / 微睡 / 打哈欠」。不训练任何模型，作为深度学习方案的对照下限。
#
# 跑法（在 D:\driver-dms 下）：
#   D:\miniconda3\envs\yolo\python.exe src\01_baseline.py            → 在 test 上评
#   D:\miniconda3\envs\yolo\python.exe src\01_baseline.py train      → 换成 train
#
# 输出：outputs\baseline_<split>.txt   混淆矩阵 + 每类召回率
#       outputs\baseline_<split>.csv   逐帧预测，方便后面查错

import csv
import os
import sys
import time

import cv2
import numpy as np

import dataset
import features

# ============ 配置区 ============
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "test"

# 阈值是在 val 上扫描出来的（见 tools\sweep_thresholds.py），不是随手拍的
TH_YAWN = 0.74      # n2m 高于此判打哈欠
TH_SLEEP = 0.51     # n2m 低于此判微睡（嘴巴放松下垂）
TH_SCLERA = 2.0     # sclera 低于此判「眼睛没睁开」
TH_MOUTH_DARK = 0.72  # 嘴部暗像素占比高于此，也判打哈欠

OUT_DIR = "outputs"
# ===============================

os.makedirs(OUT_DIR, exist_ok=True)


def rule(f):
    """三步判断：先看嘴是否张很大 → 再看眼睛有没有睁开 → 都不满足就是清醒"""
    if f["n2m"] >= TH_YAWN or f["mouth_dark"] >= TH_MOUTH_DARK:
        return "yawning"
    if f["sclera"] <= TH_SCLERA or f["n2m"] <= TH_SLEEP:
        return "microsleep"
    return "alert"


def main():
    items = dataset.load_split(SPLIT)
    print("划分：%s，共 %d 帧" % (SPLIT, len(items)))

    t0 = time.time()
    rows = []
    skipped = 0
    for i, (img_path, label, lm) in enumerate(items):
        gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            skipped += 1
            continue
        f = features.extract(gray, lm)
        if f is None:
            skipped += 1
            continue
        rows.append((img_path, label, rule(f), f))
        if (i + 1) % 500 == 0:
            print("  %d / %d" % (i + 1, len(items)))

    cost = time.time() - t0
    print("读完 %d 帧，跳过 %d，用时 %.1f 秒（单帧 %.1f ms）" % (
        len(rows), skipped, cost, cost / max(1, len(rows)) * 1000))

    names = dataset.CLASSES
    cm = np.zeros((3, 3), dtype=int)
    for _, label, pred, _ in rows:
        cm[dataset.CLS2ID[label], dataset.CLS2ID[pred]] += 1

    lines = []
    lines.append("划分：%s   帧数：%d   单帧耗时：%.1f ms" % (SPLIT, len(rows), cost / max(1, len(rows)) * 1000))
    lines.append("")
    lines.append("混淆矩阵（行=真实，列=预测）")
    lines.append("%-12s" % "" + "".join("%12s" % n for n in names) + "%10s" % "召回")
    for i, n in enumerate(names):
        recall = cm[i, i] / max(1, cm[i].sum())
        lines.append("%-12s" % n + "".join("%12d" % v for v in cm[i]) + "%9.1f%%" % (recall * 100))
    acc = np.trace(cm) / max(1, cm.sum())
    macro = np.mean([cm[i, i] / max(1, cm[i].sum()) for i in range(3)])
    lines.append("")
    lines.append("总准确率 %.1f%%   （注意：全判清醒也有 73%%，所以这个数字没意义）" % (acc * 100))
    lines.append("宏平均召回 %.1f%%   ← 看这个" % (macro * 100))

    text = "\n".join(lines)
    print()
    print(text)

    with open(os.path.join(OUT_DIR, "baseline_%s.txt" % SPLIT), "w", encoding="utf-8") as f:
        f.write(text + "\n")

    with open(os.path.join(OUT_DIR, "baseline_%s.csv" % SPLIT), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["image", "label", "pred", "n2m", "sclera", "mouth_w", "mouth_dark"])
        for img_path, label, pred, ft in rows:
            w.writerow([os.path.basename(img_path), label, pred,
                        "%.4f" % ft["n2m"], "%.2f" % ft["sclera"],
                        "%.4f" % ft["mouth_w"], "%.4f" % ft["mouth_dark"]])


if __name__ == "__main__":
    main()
