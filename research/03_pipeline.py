# 两级流水线：YuNet 找人脸 → MobileNetV3 判状态（B 方案第一版）
#
# 跑法（在 D:\driver-dms 下）：
#   D:\miniconda3\envs\yolo\python.exe src\03_pipeline.py 图片路径
#   D:\miniconda3\envs\yolo\python.exe src\03_pipeline.py 视频路径
#   D:\miniconda3\envs\yolo\python.exe src\03_pipeline.py 视频路径 结果.mp4
#
# 输出：输出图/视频里每张脸一个框，框上方写状态和置信度；
#       检测不到脸的帧框上写 no face。
#       打印总帧数、检出率、平均耗时。

import os
import sys
import time

import cv2
import numpy as np

# ============ 配置区 ============
FACE_MODEL = r"models\face_detection_yunet_2023mar.onnx"
CLS_MODEL = r"models\mobilenet_v3_small_224.onnx"

IMG_SIZE = 224
FACE_TH = 0.7           # 人脸检测置信度阈值。调低更容易检到脸，但会有误检
NMS_TH = 0.3
PAD = 0.35              # 框外扩比例，YuNet 的框偏紧，外扩后更接近训练时的图
# 检测用的最大边长。实测这条很关键：同样的画面，喂 320 宽检出率 100%，
# 喂 640 宽只检出 3%。YuNet 的锚框是按小尺寸设计的，图太大脸相对就太小了。
# 所以统一先缩到这个尺寸内再检测，框再换算回原图坐标。
DET_MAX_W = 416

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

CLASSES = ["alert", "microsleep", "yawning"]
CLASS_CN = {"alert": "清醒", "microsleep": "微睡", "yawning": "打哈欠", "none": "无脸"}
CLASS_COLOR = {"alert": (100, 220, 100), "microsleep": (60, 160, 245),
               "yawning": (80, 80, 240), "none": (150, 150, 150)}

os.environ.setdefault("ORT_LOG_SEVERITY_LEVEL", "3")
import onnxruntime as ort  # noqa: E402  必须在设环境变量之后导入


def load_models():
    if not os.path.isfile(FACE_MODEL):
        raise SystemExit("找不到人脸模型：%s" % FACE_MODEL)
    if not os.path.isfile(CLS_MODEL):
        raise SystemExit("找不到分类模型：%s\n先在 Kaggle 训完，把 mobilenet_v3_small_224.onnx 放进来" % CLS_MODEL)

    detector = cv2.FaceDetectorYN.create(FACE_MODEL, "", (320, 320), FACE_TH, NMS_TH, 5000)

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(CLS_MODEL, sess_options=so, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    return detector, sess, input_name


def classify_face(sess, input_name, face_bgr):
    """一张人脸图 → (类别名, 置信度)。整条链只在 CPU 上算，不依赖 torch。"""
    x = cv2.resize(face_bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    x = x.transpose(2, 0, 1)[None].astype(np.float32)
    logits = sess.run(None, {input_name: x})[0][0]
    e = np.exp(logits - logits.max())
    prob = e / e.sum()
    idx = int(np.argmax(prob))
    return CLASSES[idx], float(prob[idx])


def detect_faces(detector, frame, max_w=DET_MAX_W):
    """在 frame 里找人脸，返回原图坐标系下的框数组（可能为空）。

    关键点：先把图缩到 max_w 以内再检测，框再按比例放大回原图。
    YuNet 直接吃大图会大量漏检（640 宽的检出率掉到 3%），必须做这一步。
    """
    h, w = frame.shape[:2]
    if max_w and w > max_w:
        scale = max_w / float(w)
        small = cv2.resize(frame, (int(w * scale), int(h * scale)),
                           interpolation=cv2.INTER_AREA)
    else:
        scale = 1.0
        small = frame

    detector.setInputSize((small.shape[1], small.shape[0]))
    _, faces = detector.detect(small)
    if faces is None or len(faces) == 0:
        return np.empty((0, 15), dtype=np.float32)

    faces = faces.copy()
    faces[:, :4] /= scale          # 框坐标换算回原图
    if faces.shape[1] >= 14:       # 5 个关键点也一起换算
        faces[:, 4:14] /= scale
    return faces


def crop_face(frame, box, pad=PAD):
    """按框裁脸，向外扩 pad 倍。越界的部分贴边，不报错。"""
    h, w = frame.shape[:2]
    x, y, bw, bh = [int(v) for v in box[:4]]  # YuNet 给的是浮点，切片必须整数
    px, py = int(bw * pad), int(bh * pad)
    x0, y0 = max(0, x - px), max(0, y - py)
    x1, y1 = min(w, x + bw + px), min(h, y + bh + py)
    if x1 <= x0 or y1 <= y0:
        return None
    return frame[y0:y1, x0:x1]


def draw(frame, faces, results):
    vis = frame.copy()
    for i, (box, (state, conf)) in enumerate(zip(faces, results)):
        x, y, bw, bh = [int(v) for v in box]
        color = CLASS_COLOR[state]
        cv2.rectangle(vis, (x, y), (x + bw, y + bh), color, 2)

        label = "%s %.2f" % (CLASS_CN[state], conf)
        # 文字底色块，避免在浅色画面上看不清
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ty = max(th + 6, y - 6)
        cv2.rectangle(vis, (x, ty - th - 6), (x + tw + 6, ty), color, -1)
        cv2.putText(vis, label, (x + 3, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    if not faces:
        cv2.putText(vis, "no face", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 80, 240), 2, cv2.LINE_AA)
    return vis


def run_image(path, detector, sess, input_name, out_path):
    frame = cv2.imread(path)
    if frame is None:
        raise SystemExit("读不了这张图：%s" % path)
    h, w = frame.shape[:2]

    t0 = time.perf_counter()
    faces = detect_faces(detector, frame)
    t_det = (time.perf_counter() - t0) * 1000

    boxes, results = [], []
    t_cls = 0.0
    for f in faces:
        crop = crop_face(frame, f[:4])
        if crop is None or crop.size == 0:
            continue
        t1 = time.perf_counter()
        state, conf = classify_face(sess, input_name, crop)
        t_cls += (time.perf_counter() - t1) * 1000
        boxes.append(f[:4])
        results.append((state, conf))

    vis = draw(frame, boxes, results)
    cv2.imwrite(out_path, vis)
    print("%s  %dx%d" % (os.path.basename(path), w, h))
    print("  检出 %d 张脸，检测 %.1f ms，分类合计 %.1f ms，平均每张脸 %.1f ms"
          % (len(boxes), t_det, t_cls, t_cls / max(1, len(boxes))))
    for i, (state, conf) in enumerate(results):
        print("    脸%d: %s %s %.3f" % (i, CLASS_CN[state], state, conf))
    print("  已存 %s" % out_path)


def run_video(path, detector, sess, input_name, out_path, stride_report=30):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit("打不开视频：%s" % path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    print("视频 %s  %dx%d  %d 帧  %.0f fps" % (os.path.basename(path), w, h, n_total, fps))

    writer = None
    if out_path:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    counts = {c: 0 for c in CLASSES}
    no_face = 0
    idx = 0
    times = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        faces = detect_faces(detector, frame)
        boxes, results = [], []
        for f in faces:
            crop = crop_face(frame, f[:4])
            if crop is None or crop.size == 0:
                continue
            state, conf = classify_face(sess, input_name, crop)
            boxes.append(f[:4])
            results.append((state, conf))
        times.append((time.perf_counter() - t0) * 1000)

        if results:
            counts[results[0][0]] += 1   # 只统计第一张脸（司机位）
        else:
            no_face += 1

        if writer is not None:
            writer.write(draw(frame, boxes, results))
        idx += 1
        if idx % stride_report == 0:
            print("  已处理 %d/%d 帧" % (idx, n_total), flush=True)

    cap.release()
    if writer is not None:
        writer.release()

    done = idx
    print("")
    print("处理完成：%d 帧，平均 %.1f ms/帧（约 %.0f fps）"
          % (done, np.mean(times), 1000.0 / max(1e-6, np.mean(times))))
    print("检出率 %.1f%%" % (100.0 * (done - no_face) / max(1, done)))
    for c in CLASSES:
        print("  %-10s %5d 帧  %.1f%%" % (CLASS_CN[c], counts[c], 100.0 * counts[c] / max(1, done)))
    if out_path:
        print("已存 %s" % out_path)


def main():
    if len(sys.argv) < 2:
        print(__doc__ if __doc__ else "用法：03_pipeline.py <图片或视频路径> [输出路径]")
        raise SystemExit(1)

    src = sys.argv[1]
    detector, sess, input_name = load_models()

    is_video = os.path.splitext(src)[1].lower() in (".mp4", ".avi", ".mov", ".mkv")
    if is_video:
        out = sys.argv[2] if len(sys.argv) > 2 else os.path.join("outputs", "pipeline_" + os.path.basename(src))
        run_video(src, detector, sess, input_name, out)
    else:
        out = sys.argv[2] if len(sys.argv) > 2 else os.path.join("outputs", "pipeline_" + os.path.basename(src))
        run_image(src, detector, sess, input_name, out)


if __name__ == "__main__":
    main()
