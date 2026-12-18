# 读 FL3D 的划分文件，返回 (图片完整路径, 标签, 关键点)。
# 标注里的 key 形如 "./classification_frames/P1043127_720/frame461.jpg"，
# 是相对 fl3d 根目录的，所以拼路径时要把开头的 "." 去掉。

import io
import json
import os

CLASSES = ["alert", "microsleep", "yawning"]
CLS2ID = {c: i for i, c in enumerate(CLASSES)}

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FL3D_ROOT = os.environ.get("DMS_FL3D_ROOT", os.path.join(ROOT, "data", "fl3d"))
FRAMES_DIR = os.path.join(FL3D_ROOT, "classification_frames")


def load_split(split):
    """split 取 train / val / test / all"""
    name = "annotations_all.json" if split == "all" else "annotations_%s.json" % split
    path = os.path.join(FRAMES_DIR, name)
    with io.open(path, encoding="utf-8") as f:
        raw = json.load(f)
    items = []
    for key, v in raw.items():
        rel = key[2:] if key.startswith("./") else key.lstrip("/")
        img_path = os.path.join(FL3D_ROOT, rel.replace("/", os.sep))
        items.append((img_path, v["driver_state"], v["landmarks"]))
    return items


def person_of(img_path):
    """从路径里取出受试者目录名，比如 P1043127_720。用它做按人划分。"""
    return os.path.basename(os.path.dirname(img_path))
