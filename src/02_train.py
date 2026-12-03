# 训练三分类：清醒 / 微睡 / 打哈欠（A 方案）
#
# 跑法（在 D:\driver-dms 下）：
#   D:\miniconda3\envs\yolo\python.exe src\02_train.py           → 正常训练
#   D:\miniconda3\envs\yolo\python.exe src\02_train.py 500 1     → 只拿 500 张、训 1 轮，试通管道
#
# 输出：models\best.pt          验证集宏平均召回最高那一轮的权重
#       models\last.pt          最后一轮
#       outputs\train_log.txt   训练日志（每个 epoch 一行成绩）

import io
import os
import sys
import time

import cv2
import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader, Dataset

import dataset

# ============ 配置区 ============
IMG_SIZE = 224          # 输入边长，转 RKNN 时要用同一个数
BATCH = 32
EPOCHS = 12
LR = 1e-3
WEIGHT_DECAY = 1e-4
WORKERS = 6             # 读图的子进程数，读图耗时靠它和训练重叠掉
SEED = 42

# 命令行可以临时改：02_train.py [限制张数] [epoch 数]
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 0
if len(sys.argv) > 2:
    EPOCHS = int(sys.argv[2])

MODEL_DIR = "models"
OUT_DIR = "outputs"
LOG_PATH = os.path.join(OUT_DIR, "train_log.txt")
# ===============================

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(12)


class FrameDataset(Dataset):
    """每张图现读现解码。读图慢，靠 DataLoader 的多进程和训练重叠掉。"""

    def __init__(self, items, train):
        self.items = items
        self.train = train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img_path, label, _ = self.items[i]
        bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if bgr is None:
            # 读不到的图给一张全黑的，避免整个训练崩掉
            bgr = np.zeros((IMG_SIZE, IMG_SIZE, 3), np.uint8)
        bgr = cv2.resize(bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        if self.train:
            # 只做两种最轻的增强：随机左右翻转 + 亮度抖动
            if np.random.rand() < 0.5:
                rgb = rgb[:, ::-1, :]
            rgb = rgb * np.random.uniform(0.85, 1.15)

        rgb = (rgb - MEAN) / STD
        x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
        return x, dataset.CLS2ID[label]


def class_weights(items):
    """给少的类别更大权重，解决 7 : 1.7 : 1 的不平衡。
    不这么做的话模型会全判清醒，也能有 73% 准确率。"""
    counts = np.bincount([dataset.CLS2ID[l] for _, l, _ in items], minlength=3).astype(np.int64)
    w = 1.0 / np.maximum(counts, 1).astype(np.float64)
    w = w / w.sum() * 3.0
    print("训练集每类帧数：%s" % ", ".join("%s %d" % (c, n) for c, n in zip(dataset.CLASSES, counts)))
    print("类别权重：%s（越少的类权重越大）" % np.round(w, 3))
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    cm = np.zeros((3, 3), dtype=int)
    for x, y in loader:
        pred = model(x).argmax(1).numpy()
        for t, p in zip(y.numpy(), pred):
            cm[t, p] += 1
    recalls = [cm[i, i] / max(1, cm[i].sum()) for i in range(3)]
    precisions = [cm[i, i] / max(1, cm[:, i].sum()) for i in range(3)]
    return float(np.mean(recalls)), recalls, precisions, cm


def fmt_table(cm):
    lines = ["%-12s" % "" + "".join("%12s" % n for n in dataset.CLASSES) + "%10s" % "召回"]
    for i, n in enumerate(dataset.CLASSES):
        lines.append("%-12s" % n + "".join("%12d" % v for v in cm[i])
                     + "%9.1f%%" % (cm[i, i] / max(1, cm[i].sum()) * 100))
    return lines


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    log_f = io.open(LOG_PATH, "w", encoding="utf-8", newline="\n")

    def log(msg=""):
        print(msg)
        log_f.write(msg + "\n")
        log_f.flush()

    train_items = dataset.load_split("train")
    val_items = dataset.load_split("val")
    if LIMIT:
        train_items = train_items[:LIMIT]
        val_items = val_items[:max(200, LIMIT // 5)]
    log("训练 %d 帧 / 验证 %d 帧，输入 %d×%d，batch %d，%d 轮" % (
        len(train_items), len(val_items), IMG_SIZE, IMG_SIZE, BATCH, EPOCHS))

    w = class_weights(train_items)

    train_loader = DataLoader(FrameDataset(train_items, True), batch_size=BATCH, shuffle=True,
                              num_workers=WORKERS, drop_last=True, persistent_workers=True,
                              prefetch_factor=4)
    val_loader = DataLoader(FrameDataset(val_items, False), batch_size=BATCH * 2, shuffle=False,
                            num_workers=WORKERS, persistent_workers=True)

    # 预训练权重能让小数据集收敛快很多。先在 ImageNet 上建好，
    # 再把最后那层 1000 类分类器换成 3 类——torchvision 新版不允许同时传 weights 和 num_classes
    model = torchvision.models.mobilenet_v3_small(weights="DEFAULT")
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, 3)
    # 最后一层输出 logits，不加 softmax——转 RKNN 时 softmax 会毁掉量化精度

    lossf = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    best = -1.0
    for ep in range(1, EPOCHS + 1):
        model.train()
        t0 = time.time()
        total = 0.0
        seen = 0
        for x, y in train_loader:
            opt.zero_grad()
            out = model(x)
            loss = lossf(out, y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
            seen += len(y)
        sched.step()
        train_time = time.time() - t0

        macro, recalls, precisions, cm = evaluate(model, val_loader)
        log("")
        log("第 %d/%d 轮   训练用时 %.1f 分钟   训练 loss %.4f" % (ep, EPOCHS, train_time / 60, total / max(1, seen)))
        log("  验证集宏平均召回 %.1f%%   各类召回 %s" % (
            macro * 100, " / ".join("%.1f%%" % (r * 100) for r in recalls)))
        log("  各类精确率 %s" % (" / ".join("%.1f%%" % (p * 100) for p in precisions)))
        for line in fmt_table(cm):
            log("  " + line)

        torch.save(model.state_dict(), os.path.join(MODEL_DIR, "last.pt"))
        if macro > best:
            best = macro
            torch.save(model.state_dict(), os.path.join(MODEL_DIR, "best.pt"))
            log("  ↑ 目前最好，已存 models\\best.pt")

    log("")
    log("训练结束。最好一轮的验证集宏平均召回 %.1f%%" % (best * 100))
    log_f.close()


if __name__ == "__main__":
    main()
