# PERCLOS 时间窗：把单帧判断压成"这个人现在困不困"
#
# 为什么需要它：单帧判断会抖。眨一下眼被判成 microsleep，立刻就报警，那是误报。
# PERCLOS 的做法是看最近 N 秒里"闭眼帧"占的比例，比例持续偏高才认定真的困。
#
# 这个文件只管统计逻辑，不碰图片，方便单独测试和调参。
#
# 名词（先给结论式的解释）：
#   PERCLOS = 时间窗内 microsleep 帧数 ÷ 窗口总帧数（0~1）
#             "最近 30 秒里有多少比例的时间是闭着眼"
#   打哈欠次数 = 窗口内"从非哈欠变成哈欠"的次数
#             一次哈欠会连续几十帧都判 yawning，按帧数算会把 1 次哈欠算成 30 次，
#             所以必须按"事件"算，不能按帧算

from collections import deque

# ============ 默认参数（都是工程经验值，不是标准硬规定）============
WINDOW_SEC = 30.0        # 时间窗长度。太短会抖，太长反应慢
PERCLOS_WARN = 0.15      # 超过这个比例算"轻度疲劳"（学术界常用 0.15）
PERCLOS_ALARM = 0.30     # 超过这个算"重度疲劳"
YAWN_WARN = 3.0          # 每分钟打哈欠超过 3 次算异常（文献里常用）
MIN_FRAMES = 15          # 窗口里至少有这么多帧才出结论
YAWN_MIN_FRAMES = 5      # 一次 yawning 至少要连续这么多帧才算"一次哈欠"（滤掉单帧抖动）
YAWN_GAP = 3             # 一次哈欠中间允许断这么多帧。真实哈欠张到最大再合上，
                         # 中间常有一两帧被模型判成清醒，不留容错会把 1 次哈欠数成 2~3 次
# 为什么要"窗口填满才敢看哈欠频率"：
#   刚开机窗口里只有 5 秒数据，中间打了 1 次哈欠，算出来就是 12 次/分，立刻误报。
#   频率 = 次数 ÷ 时长，时长不够就全是虚高。所以前 30 秒只记录、不报警。

LEVEL_NORMAL = 0
LEVEL_WARN = 1
LEVEL_ALARM = 2
LEVEL_NAME = {LEVEL_NORMAL: "正常", LEVEL_WARN: "轻度疲劳", LEVEL_ALARM: "重度疲劳"}


class PERCLOS:
    """滑动时间窗。每来一帧调一次 update()，返回当前判定。

    用法：
        p = PERCLOS(fps=10)
        for 每帧:
            state = 分类结果          # "alert" / "microsleep" / "yawning"
            info = p.update(state)
            if info["level"] >= LEVEL_WARN:
                print("报警", info)

    返回的 dict 里几个关键字段：
        level        0 正常 / 1 轻度疲劳 / 2 重度疲劳
        perclos      闭眼帧占比 0~1
        yawn_per_min 每分钟哈欠次数（按事件算）
        frames       窗口里现在有多少帧（还没填满时会小于 window_sec*fps）
    """

    def __init__(self, fps=10.0, window_sec=WINDOW_SEC,
                 perclos_warn=PERCLOS_WARN, perclos_alarm=PERCLOS_ALARM,
                 yawn_warn=YAWN_WARN, min_frames=MIN_FRAMES,
                 yawn_min_frames=YAWN_MIN_FRAMES, yawn_gap=YAWN_GAP):
        if fps <= 0:
            raise ValueError("fps 必须大于 0")
        self.fps = float(fps)
        self.window_sec = float(window_sec)
        self.perclos_warn = perclos_warn
        self.perclos_alarm = perclos_alarm
        self.yawn_warn = yawn_warn
        self.min_frames = min_frames
        self.yawn_min_frames = max(1, yawn_min_frames)
        self.yawn_gap = max(0, yawn_gap)

        # 一帧只占 1 个字符，30 秒 10fps 就是 300 个字符，内存可以忽略
        self._cap = int(self.window_sec * self.fps)
        self._buf = deque(maxlen=self._cap)

        # 打哈欠按事件记：只存"这次哈欠开始时是第几帧"
        self._yawn_starts = deque()      # 已经确认的哈欠起始帧号
        self._yawn_run = 0               # 当前这段连续 yawning 有多长
        self._gap = 0                    # 一次哈欠里已经断了多少帧
        self._in_yawn = False            # 当前是否处在一次已确认的哈欠里

        self.total_frames = 0

    def update(self, state):
        """喂一帧分类结果，返回当前统计信息。state 不是三类之一就当作 alert。"""
        if state not in ("alert", "microsleep", "yawning"):
            state = "alert"

        self._track_yawn(state)
        self._buf.append(state[0])       # 'a' / 'm' / 'y'
        self.total_frames += 1
        return self.status()

    def _track_yawn(self, state):
        """数哈欠次数：一段 yawning 满 yawn_min_frames 帧才记一次。

        关键：中途允许断 yawn_gap 帧。真实一次哈欠（尤其张到最大再合上）中间会有
        一两帧模型判成清醒，不留容错的话一次哈欠会被切成两三次。
        """
        if state == "yawning":
            self._gap = 0
            if not self._in_yawn:
                self._yawn_run += 1
                if self._yawn_run >= self.yawn_min_frames:
                    # 这次哈欠确认了，记下它开始的位置
                    self._yawn_starts.append(self.total_frames - self._yawn_run + 1)
                    self._in_yawn = True
                    self._yawn_run = 0
        else:
            if self._in_yawn:
                # 已经在一次哈欠里了：中间断几帧不算结束，超过 yawn_gap 才算
                self._gap += 1
                if self._gap > self.yawn_gap:
                    self._in_yawn = False
                    self._gap = 0
            else:
                # 还没确认成一次哈欠：断一帧就重新数，
                # 这样单帧误判不会被当成哈欠
                self._yawn_run = 0

    def _yawns_in_window(self):
        """窗口内发生的哈欠次数。窗口 = 最近 len(buf) 帧。"""
        n = len(self._buf)
        if n == 0:
            return 0
        start = self.total_frames - n
        # 清掉滑出窗口的
        while self._yawn_starts and self._yawn_starts[0] < start:
            self._yawn_starts.popleft()
        return len(self._yawn_starts)

    def status(self):
        n = len(self._buf)
        if n < self.min_frames:
            return {
                "level": LEVEL_NORMAL,
                "perclos": 0.0,
                "yawn_per_min": 0.0,
                "yawns": 0,
                "frames": n,
                "ready": False,
                "warmup": True,
                "reason": "样本不足（%d/%d 帧）" % (n, self.min_frames),
            }

        n_close = self._buf.count("m")
        seconds = n / self.fps
        # 窗口填满了没有。没填满时算出来的"次/分"会虚高（1 次哈欠 / 5 秒 = 12 次/分），
        # 所以这时候只统计次数、不给频率、不参与报警
        full = self.total_frames >= self._cap

        perclos = n_close / n
        yawns = self._yawns_in_window()
        yawn_per_min = yawns / seconds * 60.0 if (seconds > 0 and full) else 0.0

        level = LEVEL_NORMAL
        reasons = []
        if perclos >= self.perclos_alarm:
            level = LEVEL_ALARM
            reasons.append("闭眼比例 %.0f%%" % (perclos * 100))
        elif perclos >= self.perclos_warn:
            level = LEVEL_WARN
            reasons.append("闭眼比例 %.0f%%" % (perclos * 100))

        if full and yawn_per_min >= self.yawn_warn:
            # 打哈欠单独算一条线索，不会把等级直接推到 alarm
            level = max(level, LEVEL_WARN)
            reasons.append("打哈欠 %.1f 次/分" % yawn_per_min)
        elif not full and yawns > 0:
            reasons.append("已记录 %d 次哈欠（预热中，满 %.0f 秒才算频率）"
                           % (yawns, self.window_sec))

        return {
            "level": level,
            "perclos": perclos,
            "yawn_per_min": yawn_per_min,
            "yawns": yawns,
            "frames": n,
            "ready": True,
            "warmup": not full,
            "reason": "、".join(reasons) if reasons else "正常",
        }

    def reset(self):
        self._buf.clear()
        self._yawn_starts.clear()
        self._yawn_run = 0
        self._gap = 0
        self._in_yawn = False
        self.total_frames = 0


class AlarmFilter:
    """防抖：连续 need 次窗口判定都达到 need_level 才真的报，中间断一次就清零。

    真实产品必须有这一层，否则司机眨个眼、打个哈欠就报警。
    need 越大越不敏感、越不容易误报，但也越迟钝。
    """

    def __init__(self, need=3):
        self.need = need
        self._count = 0
        self.triggered = 0       # 一共触发过几次

    def feed(self, level, need_level=LEVEL_WARN):
        """喂当前等级，返回是否应当触发报警。"""
        if level >= need_level:
            self._count += 1
        else:
            self._count = 0
        on = self._count >= self.need
        if on and self._count == self.need:
            self.triggered += 1
        return on

    def reset(self):
        self._count = 0
