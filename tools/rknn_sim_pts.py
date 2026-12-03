# -*- coding: utf-8 -*-
"""用 .rknn 模型复算同一批人脸的关键点（WSL 跑，只依赖 numpy + rknn）

配合 tools/dump_faces_for_rknn.py：
  前者在 Windows 上把视频裁成 faces_rgb.npy + onnx_pts.npy，
  本脚本在 WSL 里让 .rknn（模拟器）跑同一批输入，产出 rknn_pts.npy，
  之后再回 Windows 对比两边的 EAR 与判定结果。

用法：
  cd /mnt/d/driver-dms
  ~/miniforge3/envs/rknn20/bin/python tools/rknn_sim_pts.py
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "outputs", "int8test")
RKNN_PATH = os.path.join(ROOT, "models", "2d106det.rknn")


def main():
    from rknn.api import RKNN

    faces_p = os.path.join(DATA, "faces_rgb.npy")
    if not os.path.isfile(faces_p):
        print("[错误] 缺少 %s" % faces_p)
        print("  先在 Windows 上跑：python tools/dump_faces_for_rknn.py test3")
        return 1
    if not os.path.isfile(RKNN_PATH):
        print("[错误] 缺少 %s，先跑转换脚本" % RKNN_PATH)
        return 1

    faces = np.load(faces_p)
    print("载入 %d 张 192x192 人脸" % len(faces))

    rknn = RKNN(verbose=False)
    # target=None → 用 PC 模拟器。模拟器会真实执行 int8 量化/反量化，
    # 因此能反映板端的量化误差（略有差异，但量级一致）。
    if rknn.load_rknn(RKNN_PATH) != 0:
        print("[错误] load_rknn 失败")
        return 1
    if rknn.init_runtime() != 0:
        print("[错误] init_runtime 失败")
        rknn.release()
        return 1

    outs = []
    for i, img in enumerate(faces):
        o = rknn.inference(inputs=[img])
        outs.append(np.array(o[0]).reshape(-1, 2))
        if (i + 1) % 200 == 0:
            print("  已处理 %d / %d" % (i + 1, len(faces)))

    rknn.release()

    pts = np.stack(outs).astype(np.float32)
    dst = os.path.join(DATA, "rknn_pts.npy")
    np.save(dst, pts)
    print("完成：%s  %s" % (dst, (pts.shape,)))
    ref = np.load(os.path.join(DATA, "onnx_pts.npy"))
    if ref.shape == pts.shape:
        d = np.abs((ref + 1) * 96 - (pts + 1) * 96)
        print("关键点误差：最大 %.3f px，平均 %.3f px" % (d.max(), d.mean()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
