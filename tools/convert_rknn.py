"""正式转换：MobileNetV3-Small -> RKNN（2.5.0 + hybrid 量化）。

关键结论（踩出来的）：
  1. 预处理必须是「喂 RGB 图 + 均值按 RGB 顺序」，否则精度掉到 72%
  2. 纯 w8a8 量化会把 SE 模块里两层 Relu 压成 f_zero，精度掉到 72%
  3. 加 quantized_hybrid_level=1 让这两层留在 float，精度回到 99.5%
  4. toolkit 用 2.5.0（rknn20 环境），1.6.0 不支持 hybrid

跑法（在仓库根目录）：
  python tools/convert_rknn.py

数据集默认放在 data/fl3d，也可用环境变量 DMS_FL3D_ROOT 指定。
校准清单写到 outputs/calib_list.txt（本地生成，不提交）。
"""
import json
import os
import random

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

ONNX = os.path.join(ROOT, "models", "mobilenet_v3_small_224.onnx")
RKNN_OUT = os.path.join(ROOT, "models", "mobilenet_v3_small_224.rknn")
CALIB_TXT = os.path.join(ROOT, "outputs", "calib_list.txt")
CHECK_TXT = os.path.join(ROOT, "outputs", "rknn_check.txt")

FL3D_ROOT = os.environ.get("DMS_FL3D_ROOT", os.path.join(ROOT, "data", "fl3d"))
FRAMES_DIR = os.path.join(FL3D_ROOT, "classification_frames")
ANNO_TRAIN = os.path.join(FRAMES_DIR, "annotations_train.json")
ANNO_TEST = os.path.join(FRAMES_DIR, "annotations_test.json")

IMG_SIZE = 224
MEAN_RGB = [0.485, 0.456, 0.406]
STD_RGB = [0.229, 0.224, 0.225]
CLASSES = ["alert", "microsleep", "yawning"]

N_CALIB = 400
N_CHECK = 300
SEED = 42


def build_calib_list():
    """按类别均衡抽校准图。校准集必须覆盖真实分布，否则量化范围偏掉。"""
    if not os.path.isfile(ANNO_TRAIN):
        raise SystemExit(
            "找不到 FL3D 标注：%s\n请把数据集放到 data/fl3d，或设置 DMS_FL3D_ROOT。" % ANNO_TRAIN)
    os.makedirs(os.path.dirname(CALIB_TXT), exist_ok=True)
    with open(ANNO_TRAIN, encoding="utf-8") as f:
        anno = json.load(f)
    by_cls = {}
    for key, item in anno.items():
        by_cls.setdefault(item["driver_state"], []).append(key)

    rnd = random.Random(SEED)
    per_cls = N_CALIB // len(CLASSES)
    picked = []
    for cls in CLASSES:
        picked.extend(rnd.sample(by_cls[cls], min(per_cls, len(by_cls[cls]))))
    rnd.shuffle(picked)

    with open(CALIB_TXT, "w", encoding="utf-8", newline="\n") as f:
        for key in picked:
            f.write(os.path.join(FL3D_ROOT, key[1:].lstrip("/")) + "\n")

    print("校准图 %d 张 -> %s" % (len(picked), CALIB_TXT))
    return len(picked)


def convert():
    from rknn.api import RKNN

    rknn = RKNN(verbose=False)
    rknn.config(
        target_platform="rk3588",
        mean_values=[[v * 255 for v in MEAN_RGB]],
        std_values=[[v * 255 for v in STD_RGB]],
        quantized_dtype="w8a8",
        quantized_algorithm="normal",
        quantized_method="channel",
        # 关键：自动把量化后精度不够的层留在 float
        quantized_hybrid_level=1,
        auto_hybrid_cos_thresh=0.98,
        optimization_level=3,
    )

    print("加载 ONNX ...")
    if rknn.load_onnx(model=ONNX) != 0:
        raise SystemExit("load_onnx 失败")

    print("量化构建（%d 张校准图，hybrid 模式）..." % N_CALIB)
    if rknn.build(do_quantization=True, dataset=CALIB_TXT) != 0:
        raise SystemExit("build 失败")

    print("导出 %s ..." % RKNN_OUT)
    if rknn.export_rknn(RKNN_OUT) != 0:
        raise SystemExit("export_rknn 失败")

    print("完成，%.2f MB" % (os.path.getsize(RKNN_OUT) / 1024.0 / 1024.0))
    return rknn


def check(rknn, keys):
    """用 test 集验证：RKNN 模拟器 vs ONNX。"""
    import onnxruntime as ort

    # export 之后必须重新 init_runtime 才能推理
    if rknn.init_runtime() != 0:
        print("init_runtime 失败，跳过验证")
        return

    sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name

    def softmax(v):
        e = np.exp(v - v.max())
        return e / e.sum()

    n_agree = n_rknn_true = n_onnx_true = 0
    errs = []
    for key in keys:
        img = cv2.imread(os.path.join(FL3D_ROOT, key[1:].lstrip("/")))
        if img is None:
            continue
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        x = rgb.astype(np.float32) / 255.0
        x = (x - np.array(MEAN_RGB, np.float32)) / np.array(STD_RGB, np.float32)
        p_onnx = softmax(sess.run(None, {inp: x.transpose(2, 0, 1)[None]})[0][0])

        p_rk = softmax(np.reshape(rknn.inference(inputs=[rgb])[0], -1))

        n_agree += int(np.argmax(p_onnx) == np.argmax(p_rk))
        errs.append(float(np.abs(p_onnx - p_rk).max()))

    total = len(keys)
    lines = [
        "RKNN vs ONNX（test 集随机 %d 张）" % total,
        "",
        "预测类别一致：%d/%d = %.2f%%" % (n_agree, total, 100.0 * n_agree / total),
        "概率最大差：平均 %.4f，最大 %.4f" % (float(np.mean(errs)), float(np.max(errs))),
        "",
        "结论：一致率 > 99% 且概率差 < 0.05 视为转换无损。",
    ]
    with open(CHECK_TXT, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    for line in lines:
        print(line)


def main():
    build_calib_list()
    rknn = convert()

    with open(ANNO_TEST, encoding="utf-8") as f:
        test = json.load(f)
    rnd = random.Random(SEED + 1)
    keys = rnd.sample(list(test.keys()), min(N_CHECK, len(test)))

    check(rknn, keys)
    rknn.release()


if __name__ == "__main__":
    main()
