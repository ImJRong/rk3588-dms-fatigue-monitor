# -*- coding: utf-8 -*-
"""YuNet (face_detection_yunet_2023mar) ONNX -> RKNN（toolkit 2.5.0，INT8 w8a8）

仓库里原先没留 YuNet 的转换脚本，这份是后补的，配方与交付的
models/face_detection_yunet_2023mar.rknn 对齐：

  1. ONNX 原始输入带动态高宽，这里用 load_onnx(inputs=..., input_size_list=...)
     把输入钉成 [1,3,640,640]（与板端 letterbox 画布一致）
  2. 输入 BGR uint8、NHWC，模型内部不做归一化：mean=0 / std=1
  3. 输出 12 个张量：cls/obj/bbox/kps × stride 8/16/32，顺序与后处理见
     board/src/core/face_detector.cpp（不依赖 OpenCV 的 FaceDetectorYN）
  4. 量化：w8a8（普通量化，不是 hybrid）。板端以 UINT8 喂入、输出 want_float=1

跑法（WSL，conda activate rknn20）：
  python tools/convert_yunet.py
  python tools/convert_yunet.py --calib-list outputs/quant_ab/hybrid/calib.txt

校准集：每行一张图的路径（和 tools/convert_landmark.py 相同的清单格式）。
交付权重当时用的是 FL3D 400 张、按 alert / microsleep / yawning 均衡抽的
清单（tools/convert_rknn.py 生成 outputs/calib_list.txt）。
自测过：用 experiments/whenet/calib.txt（400 张 224×224 裁脸）也能转通，
产物 792,332 字节，和仓库里交付的权重同尺寸；sha256 不同（产物内嵌构建
信息，同配方重转也不是逐字节一致）。换校准集只影响量化参数，不影响接口。
"""

import os
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

ONNX = os.path.join(ROOT, "models", "face_detection_yunet_2023mar.onnx")
RKNN_OUT = os.path.join(ROOT, "models", "face_detection_yunet_2023mar.rknn")
CALIB_TXT = os.path.join(ROOT, "outputs", "calib_list.txt")
IN_HW = 640


def main():
    ap = argparse.ArgumentParser(description="YuNet ONNX -> RKNN（INT8）")
    ap.add_argument("--calib-list", default=CALIB_TXT,
                    help="校准清单，每行一张图；默认 outputs/calib_list.txt")
    ap.add_argument("--out", default=RKNN_OUT, help="输出 .rknn 路径")
    args = ap.parse_args()

    if not os.path.isfile(ONNX):
        print("[错误] 找不到", ONNX)
        return 1
    if not os.path.isfile(args.calib_list):
        print("[错误] 找不到校准清单：%s" % args.calib_list)
        print("  可用 --calib-list 指定；清单格式见文件头")
        return 1

    from rknn.api import RKNN

    rknn = RKNN(verbose=False)
    # 模型内部不做归一化：外部直接喂 BGR uint8 原值
    rknn.config(mean_values=[[0, 0, 0]], std_values=[[1, 1, 1]],
                target_platform="rk3588", optimization_level=3,
                quantized_dtype="w8a8")

    # 原始 ONNX 的输入高宽是动态的，必须钉死成 640×640
    if rknn.load_onnx(model=ONNX, inputs=["input"],
                      input_size_list=[[1, 3, IN_HW, IN_HW]]) != 0:
        print("[错误] load_onnx 失败")
        return 1
    if rknn.build(do_quantization=True, dataset=args.calib_list) != 0:
        print("[错误] build 失败")
        return 1
    if rknn.export_rknn(args.out) != 0:
        print("[错误] export_rknn 失败")
        return 1
    rknn.release()
    print("已导出", args.out, os.path.getsize(args.out), "字节")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())