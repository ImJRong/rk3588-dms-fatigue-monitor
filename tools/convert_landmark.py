# -*- coding: utf-8 -*-
"""2d106det ONNX -> RKNN（toolkit 2.5.0）

关键点回归对量化比分类更敏感：坐标差 1~2 个像素，EAR 就会偏。
所以本脚本转完会**自动对比 ONNX 与 RKNN 的输出误差**，不通过就提示改量化方式。

几个必须遵守的点：
  1. 模型内部已含 (x-127.5)/128，此处 mean=0、std=1，外部不再归一化
  2. 校准样本必须是「以人脸框中心裁剪的 192x192」，不能用整图，
     否则量化时的输入分布和实际推理不一致，误差会被放大
  3. 输入 RGB、NHWC、uint8

跑法（WSL，用已安装 rknn-toolkit2 的 conda 环境）：
  python tools/convert_landmark.py
  # 自定义校准清单时用 --calib-list 或环境变量 DMS_CALIB_LIST
  # 默认读取 outputs/calib_list.txt（可由 convert_rknn.py 生成）

产出：
  models/2d106det.rknn
  outputs/rknn_landmark_check.txt   逐样本误差
"""

import os
import random
import shutil
import tempfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

ONNX = os.path.join(ROOT, "models", "2d106det.onnx")
# 把 batch 维固定成 1 的副本；toolkit 2.5.0 不接受动态 batch 维
ONNX_FIXED = os.path.join(ROOT, "models", "2d106det_fixed.onnx")
RKNN_OUT = os.path.join(ROOT, "models", "2d106det.rknn")
YUNET = os.path.join(ROOT, "models", "face_detection_yunet_2023mar.onnx")
CALIB_TXT = os.environ.get("DMS_CALIB_LIST",
                           os.path.join(ROOT, "outputs", "calib_list.txt"))
CHECK_TXT = os.path.join(ROOT, "outputs", "rknn_landmark_check.txt")

IN_SIZE = 192
CROP_SCALE = 1.5      # 裁剪边长 = max(bbox宽, 高) * 1.5，与板端保持一致
N_CALIB = 300
N_CHECK = 40
SEED = 42
MAX_ERR_PX = 1.5      # 关键点最大允许误差（像素）


def crop_face(img, det):
    """按 bbox 中心裁 192x192，返回 None 表示没检出脸。"""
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
    m = np.array([[s, 0, IN_SIZE / 2 - s * cx], [0, s, IN_SIZE / 2 - s * cy]],
                 dtype=np.float32)
    return cv2.warpAffine(img, m, (IN_SIZE, IN_SIZE))


def load_list(path):
    with open(path, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def main():
    import argparse
    ap = argparse.ArgumentParser(description="2d106det ONNX -> RKNN")
    ap.add_argument("--fp16", action="store_true",
                    help="不做 INT8 量化，转成 FP16（精度无损，模型约大 2 倍）")
    ap.add_argument("--calib-list", default=CALIB_TXT,
                    help="每行一个图片路径；默认 outputs/calib_list.txt")
    args = ap.parse_args()

    from rknn.api import RKNN

    if not os.path.isfile(ONNX):
        print("[错误] 找不到", ONNX)
        return 1

    det = cv2.FaceDetectorYN.create(YUNET, "", (320, 320), 0.5, 0.3, 5000)

    # ---- 1. 生成校准样本（必须是裁剪后的 192x192）----
    if not os.path.isfile(args.calib_list):
        print("[错误] 找不到校准列表：%s" % args.calib_list)
        print("  可先运行 tools/convert_rknn.py 生成 outputs/calib_list.txt，")
        print("  或用 --calib-list / 环境变量 DMS_CALIB_LIST 指定自己的清单。")
        return 1
    paths = load_list(args.calib_list)
    random.seed(SEED)
    random.shuffle(paths)

    tmp_dir = tempfile.mkdtemp(prefix="lm_calib_")
    calib_files = []
    try:
        for p in paths:
            if len(calib_files) >= N_CALIB:
                break
            if not os.path.isfile(p):
                continue
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            if img is None:
                continue
            crop = crop_face(img, det)
            if crop is None:
                continue
            dst = os.path.join(tmp_dir, "%04d.jpg" % len(calib_files))
            cv2.imwrite(dst, crop)
            calib_files.append(dst)

        print("校准样本 %d 张（从 %d 条候选中筛出）" % (len(calib_files), len(paths)))
        if len(calib_files) < 50:
            print("[错误] 有效校准样本太少，检查校准清单里的图片是否有脸")
            return 1

        # toolkit 2.5.0 的 build(dataset=...) 只接受「txt 文件路径」这个字符串，
        # 传 Python list 会在内部 os.stat 时报 TypeError: path should be string。
        # 官方要求：每行一个图片绝对路径。
        calib_txt = os.path.join(tmp_dir, "calib.txt")
        with open(calib_txt, "w", encoding="utf-8") as f:
            f.write("\n".join(calib_files))
        print("校准清单写入", calib_txt)

        # ---- 2. 转换 ----
        rknn = RKNN(verbose=False)
        # 模型内部已做 (x-127.5)/128，这里 mean=0 / std=1，不做额外归一化
        # 注意：toolkit 2.5.0 的参数名是 optimization_level，
        # 写成 optimize_level 会直接被 config 拒绝。
        cfg = dict(mean_values=[[0, 0, 0]], std_values=[[1, 1, 1]],
                   target_platform="rk3588", optimization_level=3)
        if not args.fp16:
            # 量化相关参数只在 INT8 下才设置。
            # quantized_hybrid_level 会触发「混合量化提案」，它必须要有数据集，
            # FP16 模式下 dataset=None，内部 get_input_paths 会直接抛 NoneType。
            cfg.update(quantized_dtype="w8a8", quantized_hybrid_level=1)
        rknn.config(**cfg)
        print("加载 ONNX ...")
        # 原始 ONNX 的 batch 维是动态的（None），toolkit 2.5.0 直接拒绝。
        # 已提前把输入钉成 [1,3,192,192] 存为 2d106det_fixed.onnx，
        # 所以这里不用再传 inputs / input_size_list（传了反而有 WARN）。
        model_path = ONNX_FIXED if os.path.isfile(ONNX_FIXED) else ONNX
        if rknn.load_onnx(model=model_path) != 0:
            print("[错误] load_onnx 失败")
            return 1
        print("构建 RKNN（%s，需要几分钟）..." % ("FP16" if args.fp16 else "INT8 量化"))
        # FP16 模式跳过量化：关键点回归对坐标误差敏感，INT8 偶发 2~3px 偏差会污染 EAR。
        # 代价只是模型大 2 倍、推理慢 2~3ms，25fps 仍然够用。
        if args.fp16:
            ret = rknn.build(do_quantization=False)
        else:
            ret = rknn.build(do_quantization=True, dataset=calib_txt)
        if ret != 0:
            print("[错误] build 失败")
            return 1
        if rknn.export_rknn(RKNN_OUT) != 0:
            print("[错误] export_rknn 失败")
            return 1
        print("已导出", RKNN_OUT)

        # ---- 3. 精度对比：ONNX vs RKNN ----
        try:
            import onnxruntime as ort
        except ImportError:
            print("[警告] 该环境没装 onnxruntime，跳过精度对比（模型已导出）")
            rknn.release()
            return 0
        sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
        iname = sess.get_inputs()[0].name

        if rknn.init_runtime() != 0:
            print("[警告] init_runtime 失败（可能不在板端），跳过精度对比")
            return 0

        errs = []
        lines = ["sample\tmax_err_px\tmean_err_px"]
        for i, p in enumerate(calib_files[:N_CHECK]):
            img = cv2.imread(p)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
            ref = sess.run(None, {iname: rgb.transpose(2, 0, 1)[None]})[0].reshape(-1, 2)
            out = rknn.inference(inputs=[rgb[None].astype(np.uint8)])
            got = np.array(out[0]).reshape(-1, 2)
            # 两边都在 [-1,1]，换算成 192 像素再比
            d = np.abs((ref + 1) * 96 - (got + 1) * 96)
            mx, mn = float(d.max()), float(d.mean())
            errs.append((mx, mn))
            lines.append("%s\t%.3f\t%.3f" % (os.path.basename(p), mx, mn))

        rknn.release()

        if errs:
            mx = max(e[0] for e in errs)
            mn = float(np.mean([e[1] for e in errs]))
            lines.append("")
            lines.append("最大误差 %.3f px，平均误差 %.3f px（阈值 %.1f px）" %
                         (mx, mn, MAX_ERR_PX))
            os.makedirs(os.path.dirname(CHECK_TXT), exist_ok=True)
            with open(CHECK_TXT, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))
            print("精度对比：最大 %.3f px，平均 %.3f px" % (mx, mn))
            print("明细写入", CHECK_TXT)
            if mx > MAX_ERR_PX:
                print("\n[超阈值] 量化损失过大，建议改用：")
                print("  rknn.config(..., quantized_dtype='w8a8', quantized_hybrid_level=1)")
                print("  或把 convert 改成 do_quantization=False（fp16，模型会大 2 倍）")
                return 2
            print("精度通过")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
