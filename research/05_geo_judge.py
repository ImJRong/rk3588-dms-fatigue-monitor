# -*- coding: utf-8 -*-
"""
几何判据 DMS 原型（PC 端验证用）

链路：
    YuNet 检测人脸 -> 2d106det 出 106 点 -> 算 EAR / MAR / 头部角度
    -> 有效性门控 -> 单帧状态 -> 时序规则（闭眼时长 / PERCLOS / 哈欠）
    -> 分级（L1 提示 / L2 警告 / L3 报警）

判定方式：全部是可解释的测量值 + 阈值，不做分类。

用法（项目根目录下）：
    python research/05_geo_judge.py test3
    python research/05_geo_judge.py test4 --calib 3 --no-video

输出：
    outputs/geo/<视频名>_frame.csv   逐帧数据
    outputs/geo/<视频名>_geo.mp4     带仪表板的视频（--no-video 时不生成）

参数来源见 docs/geometric_rules.md
"""

import argparse
import csv
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YUNET_MODEL = os.path.join(ROOT, "models", "face_detection_yunet_2023mar.onnx")
LANDMARK_MODEL = os.path.join(ROOT, "models", "2d106det.onnx")

# 106 点分组（已用可视化核对）
LIP_UP = list(range(52, 64))
LIP_DN = list(range(64, 80))

# ---------------- 判定参数 ----------------
# 判定阈值统一从 configs/dms.conf 读取，与板端共用同一份配置，
# 避免两边各写一套、调参后结果对不上。文件缺失时用下面的默认值。

_DEFAULTS = {
    "ear_close_ratio": 0.35,
    "ear_open_ratio": 0.90,
    "ear_min": 0.005,
    "ear_max": 0.50,
    "mar_thr": 0.50,
    "mar_min_sec": 1.00,
    "microsleep_sec": 2.00,
    "level2_sec": 3.00,
    "level3_sec": 5.00,
    "perclos_warn": 0.15,
    "perclos_alarm": 0.30,
    "window_sec": 60.0,
    "hold_l1_sec": 6.0,
    "hold_l2_sec": 8.0,
    "hold_l3_sec": 10.0,
    "blink_window_sec": 60.0,
    "blink_min_sec": 0.08,
    "blink_max_sec": 0.40,
    "close_min_sec": 0.45,
    "yaw_max": 35.0,
    "pitch_max": 35.0,
}


def load_config(path):
    """读 key = value 形式的配置，# 之后是注释；缺项保留默认值。"""
    cfg = dict(_DEFAULTS)
    try:
        with open(path, "r", encoding="utf-8") as fp:
            for line in fp:
                line = line.split("#", 1)[0].strip()
                if not line or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key, val = key.strip(), val.strip()
                if key in cfg:
                    cfg[key] = float(val)
    except FileNotFoundError:
        pass
    return cfg


CFG = load_config(os.path.join(ROOT, "configs", "dms.conf"))

EAR_CLOSE_RATIO = CFG["ear_close_ratio"]   # 闭眼阈 = 基线 × 该比例
EAR_OPEN_RATIO = CFG["ear_open_ratio"]     # 睁开阈 = 基线 × 该比例（回滞）
EAR_MIN, EAR_MAX = CFG["ear_min"], CFG["ear_max"]
MAR_THR = CFG["mar_thr"]                   # 张嘴阈值
MAR_MIN_SEC = CFG["mar_min_sec"]           # 张嘴持续多久算一次哈欠
MICROSLEEP_SEC = CFG["microsleep_sec"]     # 连续闭眼多久算微睡眠（L1）
LOAT_L2_SEC = CFG["level2_sec"]
LOAT_L3_SEC = CFG["level3_sec"]
PERCLOS_WARN = CFG["perclos_warn"]
PERCLOS_ALARM = CFG["perclos_alarm"]
WINDOW_SEC = CFG["window_sec"]
HOLD_SEC = [0.0, CFG["hold_l1_sec"], CFG["hold_l2_sec"], CFG["hold_l3_sec"]]
BLINK_WINDOW_SEC = CFG["blink_window_sec"]
BLINK_MIN_SEC = CFG["blink_min_sec"]
BLINK_MAX_SEC = CFG["blink_max_sec"]
CLOSE_MIN_SEC = CFG["close_min_sec"]       # 超过该时长的闭合才算闭眼并计入 PERCLOS
YAW_MAX = CFG["yaw_max"]
PITCH_MAX = CFG["pitch_max"]
LR_DIFF_MAX = 0.50                         # 左右眼差异上限（相对），非判定阈值
# 桌面上跑视频时无人交互，校准只能自动取开头若干帧，
# 因此保留一道下限防止「开头正好闭眼」把基线压塌。
# 板端改成人工确认校准后不再需要这个下限，故它只存在于本脚本。
EAR_BASE_FLOOR = 0.18

# 3D 参考点（通用人脸模型，单位 mm）
MODEL_3D = np.array([
    (-225.0, 170.0, -135.0),   # 右眼（画面左）
    (225.0, 170.0, -135.0),    # 左眼（画面右）
    (0.0, 0.0, 0.0),           # 鼻尖
    (-150.0, -150.0, -125.0),  # 右嘴角
    (150.0, -150.0, -125.0),   # 左嘴角
], dtype=np.float64)


# ---------------------------------------------------------------- 测量
# 六点式 EAR 的取点表：眼角 2 + 上睑 2 + 下睑 2。
# 索引已用放大标注图核对，并在 244 个样本上验证左右顺序 0 违反。
#   画面左眼：眼角 35/39，上睑 41(左) 42(右)，下睑 36(左) 37(右)
#   画面右眼：眼角 89/93，上睑 95(左) 96(右)，下睑 90(左) 91(右)
# 不用的点：33/87、40/94 是极值点（抖动大、离弦远）；34/38、88/92 是眼球中心（输出不稳）
EYE_SIX_L = dict(corner=(35, 39), up=(41, 42), dn=(36, 37))
EYE_SIX_R = dict(corner=(89, 93), up=(95, 96), dn=(90, 91))


def eye_ear(pts, spec):
    """单眼 EAR（六点式，与 dlib / MediaPipe 一致）。

    取上下眼睑各靠两侧的两个点，量两组垂直间距取平均，再除以两眼角距离。
    这样量的是眼睛中段的开口宽度：睁眼时上下睑分开，EAR 约 0.21；
    闭眼时上下睑合拢，垂直间距趋近 0，EAR 随之趋近 0，两态相差约 20 倍。

    返回 None 表示眼角距离过小（裁歪或关键点失效），本帧不可用。
    """
    (c1, c2), (u1, u2), (d1, d2) = spec["corner"], spec["up"], spec["dn"]
    w = float(np.linalg.norm(pts[c2] - pts[c1]))
    if w < 1.0:
        return None
    # 图像 y 向下：下睑 y 应大于上睑。完全闭眼时两点可能交叉，差值取 0（=全闭），
    # 不丢弃该帧——否则最该报警的时刻反而跳过。
    h1 = max(0.0, float(pts[d1][1] - pts[u1][1]))
    h2 = max(0.0, float(pts[d2][1] - pts[u2][1]))
    return 0.5 * (h1 + h2) / w


def mouth_mar(pts):
    """MAR = 上下唇最大间距 / 嘴部左右宽度。"""
    up, dn = pts[LIP_UP], pts[LIP_DN]
    allp = pts[LIP_UP + LIP_DN]
    width = float(allp[:, 0].max() - allp[:, 0].min())
    if width < 1.0:
        return None
    height = float(dn[:, 1].max() - up[:, 1].min())
    return max(0.0, height / width)


def head_euler(pts5, img_size):
    """用 5 个关键点 solvePnP 求头部欧拉角（度）。pts5 顺序：右眼左眼鼻尖右嘴角左嘴角。"""
    h, w = img_size
    cam = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)
    dist = np.zeros((4, 1))
    # 只有 5 个点，不能用默认的 ITERATIVE（要求 ≥6 点），用 EPnP（≥4 点即可）
    ok, rvec, _ = cv2.solvePnP(MODEL_3D, pts5.astype(np.float64), cam, dist,
                               flags=cv2.SOLVEPNP_EPNP)
    if not ok:
        return None
    rmat, _ = cv2.Rodrigues(rvec)
    sy = np.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2)
    if sy > 1e-6:
        pitch = np.degrees(np.arctan2(-rmat[2, 0], sy))
        yaw = np.degrees(np.arctan2(rmat[1, 0], rmat[0, 0]))
        roll = np.degrees(np.arctan2(rmat[2, 1], rmat[2, 2]))
    else:
        pitch = np.degrees(np.arctan2(-rmat[2, 0], sy))
        yaw = 0.0
        roll = np.degrees(np.arctan2(-rmat[1, 2], rmat[1, 1]))
    return pitch, yaw, roll


# ---------------------------------------------------------------- 时序
class Fatigue:
    """把逐帧测量值转成等级。所有时间都按秒记，不按帧，换帧率不影响。"""

    def __init__(self, fps):
        self.fps = fps
        self.cap = int(WINDOW_SEC * fps)
        # PERCLOS 按时间记账：每条记录带自己的时长，不数帧。
        # 摄像头帧率会漂，按帧数算的话分母和真实时长脱节，掉帧越重低估越多。
        # 字段：t 时刻 / dt 该帧时长 / closed 是否闭眼 / counted 是否已确认闭眼
        self.hist = []
        self.promoted = False      # 本次闭合是否已跨过最短时长，确认为「闭眼」
        self.ep_start = 0.0        # 本次连续闭眼的起始时刻，用于回溯记账
        self.closed_sec = 0.0
        self.closed_gap = 0.0      # 当前连续闭眼时长
        self.yawn_runs = []        # 每次哈欠的起始时间
        self.yawn_run = 0.0        # 当前连续张嘴时长
        self.in_yawn = False
        self.last_yawn_gap = 0.0
        self.warn_sec = 0.0    # PERCLOS 超过 warn 阈值的持续时长
        self.alarm_sec = 0.0   # PERCLOS 超过 alarm 阈值的持续时长
        self.hold_level = 0    # 当前对外保持的等级
        self.hold_t = 0.0      # 最近一次升级的时刻
        # 眨眼统计：闭眼结束（闭→睁）时，若时长落在眨眼区间就记一次
        self.blink_times = []
        self.closed_prev = False
        self.closed_run_sec = 0.0
        self.sess_sec = 0.0

    def update(self, t, closed, mouth_open, valid, closed_strict=None):
        """closed 为带回滞的显示状态；closed_strict 为当帧真实比较结果。

        统计一律用 closed_strict：回滞状态在半睁时会锁住不退，
        若拿它累计闭眼时长，会出现「睁着眼闭眼时长却一直涨」的误判。
        """
        """喂一帧结果，返回累计后的状态。

        参数
        ----
        t          : 当前时刻（秒）
        closed     : 本帧眼睛是否闭合（仅门控通过时有意义）
        mouth_open : 本帧嘴巴是否张开（MAR 超阈值）
        valid      : 本帧是否可用。False 时不进入任何统计——
                     否则"看不见"会被当成"清醒"，把 PERCLOS 稀释掉。

        返回 dict
        -------
        perclos    : 固定窗口内的闭眼占比 0~1（分母恒为窗口长度）
        closed_sec : 当前连续闭眼秒数
        yawns      : 窗口内哈欠次数（按 Euro NCAP 只记录、不报警）
        level      : 0 正常 / 1 轻度 / 2 中度 / 3 重度（已含保持时间）
        reason     : 触发本次等级的原因，便于调试
        conclusion : 给使用者看的结论文字
        ready      : 窗口是否已积累到一半
        """
        dt = 1.0 / self.fps

        # 无效帧不计入统计（避免"看不见"被当成"清醒"）
        stat_closed = closed if closed_strict is None else closed_strict
        if valid:
            # 先按「是否已确认闭眼」落记录，随后再做确认判定并回溯
            self.hist.append([t, dt, stat_closed, bool(stat_closed and self.promoted)])
            while self.hist and t - self.hist[0][0] > WINDOW_SEC:
                self.hist.pop(0)
            if stat_closed and not self.closed_prev:
                self.ep_start = t
                self.promoted = False
            # 眨眼：只在「闭→睁」这个跳变沿结算一次。
            # 太短是掉帧噪声，太长属于微睡（不进眨眼统计），只有中间那段算眨眼。
            if self.closed_prev and not stat_closed:
                if BLINK_MIN_SEC <= self.closed_run_sec <= BLINK_MAX_SEC:
                    self.blink_times.append(t)
                self.closed_run_sec = 0.0
            if stat_closed:
                self.closed_run_sec += dt
            # 闭合持续够久 → 确认为闭眼，并把本次从起点起的帧补进统计。
            # 没有这一步，前 CLOSE_MIN_SEC 秒会被丢掉，PERCLOS 系统性低估。
            if self.closed_sec > 0 and not self.promoted and self.closed_sec >= CLOSE_MIN_SEC:
                self.promoted = True
                for e in self.hist:
                    if e[0] >= self.ep_start - 1e-3:
                        e[3] = True
            if not stat_closed:
                self.promoted = False
            self.closed_prev = stat_closed
            self.blink_times = [s for s in self.blink_times if t - s <= BLINK_WINDOW_SEC]
            self.sess_sec = t
            if stat_closed:
                self.closed_sec += dt
                self.closed_gap = 0.0
            elif self.closed_sec > 0:
                self.closed_gap += dt
                if self.closed_gap > 0.6:
                    self.closed_sec = 0.0
                    self.closed_gap = 0.0

            # 哈欠按事件计数，允许中间断 0.15 秒
            if mouth_open:
                self.yawn_run += dt
                self.last_yawn_gap = 0.0
            else:
                self.last_yawn_gap += dt
                if self.in_yawn and self.last_yawn_gap <= 0.15:
                    pass
                else:
                    if self.yawn_run >= MAR_MIN_SEC and not self.in_yawn:
                        self.yawn_runs.append(t - self.yawn_run)
                        self.in_yawn = True
                    if self.last_yawn_gap > 0.15:
                        self.yawn_run = 0.0
                        self.in_yawn = False

        # PERCLOS 的分母恒为**固定窗口长度**，即使窗口还没填满也不缩小分母。
        # 行业定义里 PERCLOS 就是"固定窗口内的闭眼占比"；分母随已处理帧数变化时，
        # 开头几十帧里几帧闭眼就能把比例顶到 40%，比例失去可比性。
        closed_time = sum(e[1] for e in self.hist if e[3])
        hist_time = sum(e[1] for e in self.hist)
        # 分母恒为整个窗口时长，窗口没填满也不缩小
        perclos = min(1.0, closed_time / WINDOW_SEC) if WINDOW_SEC > 0 else 0.0

        # 超过阈值还要持续一段时间才升级：防止比例在阈值附近抖动导致等级乱跳
        if perclos >= PERCLOS_ALARM:
            self.alarm_sec += dt
        else:
            self.alarm_sec = 0.0
        if perclos >= PERCLOS_WARN:
            self.warn_sec += dt
        else:
            self.warn_sec = 0.0

        yawns = sum(1 for s in self.yawn_runs if t - s <= WINDOW_SEC)

        level = 0
        reason = ""
        if self.closed_sec >= LOAT_L3_SEC:
            level, reason = 3, "closed>%.0fs" % LOAT_L3_SEC
        elif self.alarm_sec >= 3.0:
            level, reason = 3, "perclos>%.0f%% %.0fs" % (PERCLOS_ALARM * 100, self.alarm_sec)
        elif self.closed_sec >= LOAT_L2_SEC:
            level, reason = 2, "closed>%.0fs" % LOAT_L2_SEC
        elif self.warn_sec >= 5.0:
            level, reason = 2, "perclos>%.0f%% %.0fs" % (PERCLOS_WARN * 100, self.warn_sec)
        elif self.closed_sec >= MICROSLEEP_SEC:
            level, reason = 1, "microsleep"
        # 哈欠按 Euro NCAP F-05 规范：只记录次数，不单独触发报警
        # （张嘴也可能是说话、咳嗽，独立报警误报率过高）

        # ---- 报警保持：升级立即生效，降级需等够 HOLD_SEC ----
        if level > self.hold_level:
            self.hold_level = level
            self.hold_t = t
        elif level < self.hold_level:
            if t - self.hold_t < HOLD_SEC[self.hold_level]:
                level = self.hold_level      # 保持期内不降级
            else:
                self.hold_level = level
                self.hold_t = t

        # 最终结论文字，直接给使用者看
        concl = ("正常驾驶", "注意休息", "请尽快休息", "请立即停车")[level]

        # 换算成「次/分」；会话不足一个窗口时按已有时长外推，避免开头永远是 0
        span = min(max(self.sess_sec, 1.0), BLINK_WINDOW_SEC)
        blink_per_min = len(self.blink_times) * 60.0 / span
        return dict(perclos=perclos, closed_sec=self.closed_sec, yawns=yawns,
                    blink_per_min=blink_per_min,
                    level=level, reason=reason, conclusion=concl,
                    ready=hist_time >= WINDOW_SEC * 0.5)


# ---------------------------------------------------------------- 渲染
def draw_panel(img, info):
    """在画面左上角叠加状态面板，原地修改 img。

    info 是 Fatigue.update() 的返回值，另需补上 state / ear / mar /
    pitch / yaw / ear_base 几个测量字段。

    全部用英文：板端 OpenCV 用 Hershey 字体，只支持 ASCII，中文会渲染成问号。
    """
    x0, y0, w, h = 8, 8, 350, 164
    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + w, y0 + h), (25, 25, 25), -1)
    cv2.addWeighted(overlay, 0.65, img, 0.35, 0, img)

    st = info["state"]
    col = {"ALERT": (120, 220, 120), "CLOSED": (60, 170, 245),
           "YAWN": (60, 60, 235), "INVALID": (150, 150, 150)}.get(st, (200, 200, 200))
    mouth = "OPEN" if info["mar"] > MAR_THR else "closed"
    cv2.putText(img, "%s  EAR %.2f  MAR %.2f(%s)" % (st, info["ear"], info["mar"], mouth),
                (x0 + 8, y0 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)

    # PERCLOS 条
    cv2.putText(img, "PERCLOS", (x0 + 8, y0 + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (210, 210, 210), 1, cv2.LINE_AA)
    bx, bw, bh, by = x0 + 92, 190, 12, y0 + 42
    cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (90, 90, 90), 1)
    p = min(1.0, info["perclos"])
    bc = (120, 220, 120)
    if p >= PERCLOS_ALARM:
        bc = (60, 60, 235)
    elif p >= PERCLOS_WARN:
        bc = (60, 170, 245)
    if p > 0:
        cv2.rectangle(img, (bx, by), (bx + int(bw * p), by + bh), bc, -1)
    cv2.putText(img, "%.0f%%" % (p * 100), (bx + bw + 6, by + 11),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)

    lv = info["level"]
    lamp = [(95, 95, 95), (60, 200, 240), (60, 170, 245), (60, 60, 235)][lv]
    cv2.circle(img, (x0 + 20, y0 + 82), 8, lamp, -1)
    cv2.circle(img, (x0 + 20, y0 + 82), 8, (240, 240, 240), 1)
    cv2.putText(img, "L%d %s  closed %.1fs  yawn %d" %
                (lv, info["reason"][:14], info["closed_sec"], info["yawns"]),
                (x0 + 36, y0 + 88), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 235, 235), 1,
                cv2.LINE_AA)
    cv2.putText(img, "pitch %.0f yaw %.0f  base EAR %.2f" %
                (info["pitch"], info["yaw"], info["ear_base"]),
                (x0 + 8, y0 + 116), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 190, 190), 1,
                cv2.LINE_AA)
    # 最终结论（英文：Hershey 字体不支持中文）
    concl_en = ("NORMAL DRIVING", "TAKE A REST", "REST SOON", "STOP NOW")
    cv2.putText(img, concl_en[info["level"]], (x0 + 8, y0 + 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, lamp, 2, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description="几何判据 DMS 原型")
    ap.add_argument("video", nargs="?", default=os.path.join(ROOT, "data", "videos", "test3.mp4"))
    ap.add_argument("--calib", type=float, default=1.0,
                    help="校准时长（秒），默认 1：取开头这段的 p90 作为睁眼基线")
    ap.add_argument("--no-video", action="store_true", help="不输出视频，只出 CSV 和曲线")
    args = ap.parse_args()

    # 输入支持三种写法：
    #   test3                -> data/test3.mp4（最常用）
    #   data/test3.mp4       -> 相对项目根
    #   D:\path\xxx.mp4      -> 绝对路径
    video = args.video
    cands = [video, os.path.join(ROOT, video)]
    if not os.path.splitext(video)[1]:
        cands += [os.path.join(ROOT, "data", "videos", video + ".mp4"),
                  os.path.join(ROOT, "data", video)]
    for c in cands:
        if os.path.isfile(c):
            video = c
            break
    else:
        print("[错误] 找不到视频: %s" % args.video)
        print("  data 下现有:", ", ".join(
            sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(ROOT, "data", "videos"))
                   if f.endswith(".mp4"))))
        return 1
    for p in (YUNET_MODEL, LANDMARK_MODEL):
        if not os.path.isfile(p):
            print("[错误] 缺少模型: %s" % p)
            return 1

    out_dir = os.path.join(ROOT, "outputs", "geo")
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(video))[0]

    sess = ort.InferenceSession(LANDMARK_MODEL, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        print("[错误] 打不开视频")
        return 1
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    det = cv2.FaceDetectorYN.create(YUNET_MODEL, "", (W, H), 0.5, 0.3, 5000)

    writer = None
    if not args.no_video:
        writer = cv2.VideoWriter(os.path.join(out_dir, stem + "_geo.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    tracker = Fatigue(fps)
    calib_ears, calib_pitches, calib_yaws = [], [], []
    ear_base, pitch0, yaw0 = 0.25, 0.0, 0.0
    calibrated = False
    calib_ok = True                 # 校准基线是否可信（False 时整段判定不可靠）
    closed_state = False            # 回滞状态：当前是否处于"闭眼"
    ear_close_thr, ear_open_thr = 0.17, 0.21   # 校准后由数据覆盖

    recs = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps

        _, faces = det.detect(frame)
        ear = mar = float("nan")
        pitch = yaw = 0.0
        valid = False
        state = "INVALID"

        if faces is not None and len(faces):
            f = max(faces, key=lambda z: z[2] * z[3])
            x, y, bw, bh = f[:4]
            score = float(f[-1])
            pts5 = f[4:14].reshape(5, 2)

            side = max(bw, bh) * 1.5
            s = 192.0 / side
            cx, cy = x + bw / 2, y + bh / 2
            m = np.array([[s, 0, 96 - s * cx], [0, s, 96 - s * cy]], dtype=np.float32)
            crop = cv2.warpAffine(frame, m, (192, 192))
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
            o = sess.run(None, {iname: rgb.transpose(2, 0, 1)[None]})[0].reshape(-1, 2)
            pts = (o + 1.0) * 96.0

            e_l, e_r = eye_ear(pts, EYE_SIX_L), eye_ear(pts, EYE_SIX_R)
            mar_v = mouth_mar(pts)
            ang = head_euler(pts5, (H, W))

            if e_l and e_r and mar_v is not None and ang:
                ear = 0.5 * (e_l + e_r)
                mar = mar_v
                if not calibrated:
                    pitch, yaw = ang[0], ang[1]
                else:
                    pitch, yaw = ang[0] - pitch0, ang[1] - yaw0

                # ---- 门控 ----
                ok_ear = EAR_MIN <= ear <= EAR_MAX
                ok_lr = abs(e_l - e_r) / max(e_l, e_r, 1e-6) <= LR_DIFF_MAX
                # 校准前不检查姿态：此时 pitch/yaw 是绝对角，没有零点参考，
                # 若用它做门控会形成死锁（角度超限 -> 无样本 -> 永远无法校准）
                ok_pose = True
                if calibrated:
                    ok_pose = abs(yaw) <= YAW_MAX and abs(pitch) <= PITCH_MAX
                valid = bool(score >= 0.5 and ok_ear and ok_lr and ok_pose)

                if not calibrated and valid:
                    calib_ears.append(ear)
                    calib_pitches.append(ang[0])
                    calib_yaws.append(ang[1])

                # 原图上画检测框（有效绿、无效灰）；106 点细节在裁切图上体现
                cv2.rectangle(frame, (int(x), int(y)), (int(x + bw), int(y + bh)),
                              (0, 220, 0) if valid else (120, 120, 120), 2)

        # ---- 校准结束：只用开头这段（人刚上车必定清醒）定睁眼基线 ----
        # 取 p90 而不是中位数/最大值：
        #   · 中位数会被偶发的半闭帧拉低
        #   · 最大值吃单帧噪声
        # 闭眼阈 = 基线 × 0.60，比例取 dlib 标准值：六点式实测睁眼 ≈0.21、闭眼 ≈0.00，
        # 相差 20 倍，中间放哪儿都安全。
        if not calibrated and t >= args.calib and len(calib_ears) >= 5:
            p90 = float(np.percentile(calib_ears, 90))
            # 校准可信度：p90 低于下限说明这 1 秒里几乎没睁眼，
            # 基线是被硬抬上去的，整段判定都不可靠，必须让使用者知道。
            calib_ok = p90 >= EAR_BASE_FLOOR
            ear_base = max(p90, EAR_BASE_FLOOR)
            ear_close_thr = ear_base * EAR_CLOSE_RATIO
            ear_open_thr = ear_base * EAR_OPEN_RATIO
            pitch0 = float(np.median(calib_pitches))
            yaw0 = float(np.median(calib_yaws))
            calibrated = True
            print("校准完成：睁眼基线 %.3f（样本 %d）→ 闭眼阈 %.3f / 睁开阈 %.3f%s"
                  % (ear_base, len(calib_ears), ear_close_thr, ear_open_thr,
                     "" if calib_ok else "  [警告] 校准期几乎没睁眼，结果不可靠"))

        ear_close = ear_close_thr
        ear_open = ear_open_thr
        if calibrated and valid:
            mouth_open = mar > MAR_THR
            # 回滞：进入闭眼看低阈值，退出看高阈值。
            # 否则 EAR 在阈值附近抖动时，状态会逐帧闪烁，闭眼时长永远累计不起来。
            closed = (ear < ear_open) if closed_state else (ear < ear_close)
            closed_state = closed
            state = "YAWN" if mouth_open else ("CLOSED" if closed else "ALERT")
        else:
            closed = False
            mouth_open = False

        info = tracker.update(t, closed, mouth_open, valid,
                              closed_strict=(valid and ear < ear_close_thr))
        info.update(dict(state=state if calibrated else "CALIB", ear=ear, mar=mar,
                         pitch=pitch, yaw=yaw, ear_base=ear_base))

        if writer is not None:
            draw_panel(frame, info)
            writer.write(frame)

        recs.append(dict(frame=idx, time_sec="%.3f" % t, state=info["state"],
                         ear="" if np.isnan(ear) else "%.4f" % ear,
                         mar="" if np.isnan(mar) else "%.4f" % mar,
                         pitch="%.1f" % pitch, yaw="%.1f" % yaw,
                         valid=int(valid), closed_sec="%.2f" % info["closed_sec"],
                         perclos="%.4f" % info["perclos"], yawns=info["yawns"],
                         blink_per_min="%.0f" % info["blink_per_min"],
                         level=info["level"], reason=info["reason"]))
        idx += 1

    cap.release()
    if writer is not None:
        writer.release()

    csv_path = os.path.join(out_dir, stem + "_frame.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=list(recs[0].keys()))
        w.writeheader()
        w.writerows(recs)

    valid_n = sum(1 for r in recs if r["valid"])
    closed_n = sum(1 for r in recs if r["state"] == "CLOSED")
    yawn_n = sum(1 for r in recs if r["state"] == "YAWN")
    lv = max((r["level"] for r in recs), default=0)
    print("\n总帧 %d，有效 %d（%.0f%%）" % (len(recs), valid_n, 100.0 * valid_n / len(recs)))
    print("闭眼帧 %d，张嘴帧 %d，最高等级 L%d" % (closed_n, yawn_n, lv))
    if recs:
        last = recs[-1]
        print("最终 PERCLOS %.1f%%，哈欠 %s 次，眨眼 %.0f 次/分" %
              (float(last["perclos"]) * 100, last["yawns"],
               float(last.get("blink_per_min") or 0)))
        if not calib_ok:
            print("[警告] 校准期几乎没睁眼，基线被抬到下限 %.2f，本次结果不可靠"
                  % EAR_BASE_FLOOR)
    print("\n输出：\n  %s" % csv_path)
    if writer is not None:
        print("  %s" % os.path.join(out_dir, stem + "_geo.mp4"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
