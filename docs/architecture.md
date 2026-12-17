# 系统架构

本文描述模块边界、数据流与线程模型。判定参数、公式与推导见 [`geometric_rules.md`](geometric_rules.md)。

## 分层

```
apps/           进程入口：参数解析、采集/解码、绘制、输出
                 编译产物只有一个 dms，按 argv[0] 分派到五个入口：
                 dms_geo  dms_demo  dms_probe  dms_debug  dms_compare
                   │
core/           纯算法，无 I/O、无界面、可单测
                 face_detector    人脸检测（YuNet）与裁脸
                 face_landmark    106 关键点（2d106det）
                 head_pose_whenet WHENet 头姿回归（224×224 RGB，输出 yaw/pitch/roll）
                 geo_judge        判定状态机（EAR/MAR/头姿/分心 → 等级与 DIST）
                 perclos          PERCLOS 时间窗（旧分类器链路用）
                 classifier       三分类（旧对照方案，主链路不使用）
                   │
third_party/    RKNN 头文件（运行库由系统提供）
```

依赖方向单向：`apps → core`，core 之间仅 `geo_judge → face_detector/face_landmark` 的类型依赖。
`core` 不读写文件、不建 socket，因此可在 PC 上用录像做离线回归。

## 数据流

```
/dev/video0 ─┐
             ├─► FrameGrabber ──► 输入队列 ──┬─► 检测线程 A（NPU 核 0）─┐
视频文件 ────┘                                └─► 检测线程 B（NPU 核 1）─┤
                                                                       ▼
                                                          按帧号归并的结果表
                                                                       │
                                                                       ▼
                                        主线程：2d106det（NPU 核 2）
                                                → WHENet（NPU 核 2，默认每 2 帧）或 2D 几何回退
                                                → GeoJudge 判定 → 顶部 112px 状态栏 + 圆盘
                                                                       │
                    ┌──────────────────────────────────────────────────┤
                    ▼                          ▼                       ▼
              stdout 原始/ROI 帧        mp4 / CSV / 事件截图       TCP 5001 控制口
                    │
                    ▼
        ffmpeg → H.264 → UDP/MPEG-TS 或浏览器
```

### 并行结构

检测与「关键点 + WHENet + 判定 + 绘制」分线程执行，检测一侧再按 NPU 核拆成两路：

- 两个检测实例各占一个 NPU 核（默认核 0、核 1），从同一输入队列取帧，谁空谁取
- 关键点与后处理留在主线程，绑核 2
- WHENet 与关键点共用核 2，顺序推理；默认 `DMS_POSE_EVERY=2`，每 2 帧跑一次，中间帧复用上一帧姿态（`ext_pose_hold=true`），不重复平滑
- 检测结果按帧号存进有序表，主线程按帧号消费：文件模式等号到齐，摄像头模式取最新
- 一帧仍要走完两道工序，单帧延迟不变；检测吞吐翻倍

队列深度按输入分：文件容量 2，按帧号消费，一帧不丢；摄像头容量 1，写满丢旧帧。
排队等待会直接转化为画面延迟，摄像头下不可接受。

环境变量（均可选）：

| 变量 | 默认 | 说明 |
|---|---|---|
| `DMS_DET_WORKERS` | 2 | 检测线程数，1 可退回单检测线程 |
| `DMS_CORE_DET` | 0 | 检测首核，第二路自动取下一核 |
| `DMS_CORE_LM` | 2 | 2d106det 绑定 NPU 核 |
| `DMS_CORE_POSE` | 2 | WHENet 绑定 NPU 核（默认与关键点同核） |
| `DMS_POSE_EVERY` | 2 | WHENet 每 N 帧推理一次，中间帧复用 |
| `DMS_AUTO_CALIB` | 未设置 | 文件/测试用：缓存满约 2 秒且有效帧足够时自动校准一次 |
| `DMS_PIPE` | 未设置 | 把处理后的帧写 stdout，日志改走 stderr，供 ffmpeg 编码 |
| `DMS_ROI` | 0 | ROI 边长；非管道模式下不裁剪，仅管道模式生效 |
| `DMS_W` / `DMS_H` / `DMS_FMT` | 640 / 480 / YUYV | 摄像头采集参数；720p 用 `1280 720 MJPG` |
| `DMS_BUFS` | 2 | V4L2 采集缓冲数 |

## 判定状态机

每帧依次经过：校准缓存 → 测量（EAR / MAR / 头姿）→ 有效性门控 → 姿态平滑 → 瞬时状态 → 时序累计 → 分级 → 保持。
分心（DIST）独立计算，不并入疲劳等级。

关键设计：

1. **头姿与眼睛解耦**。WHENet 看整张脸，闭眼、打哈欠时仍能输出 `yaw/pitch` 和圆盘；只有退回内部 2D 几何姿态时，才受眼部关键点有效性门控约束。
2. **外部姿态显式判断**。`ext_pose != nullptr` 表示 WHENet 输出（或抽帧复用）；为 `nullptr` 才走 `geo_judge` 内部 2D 四点眼角 + 鼻尖几何回退。不能用 `pose_used` 区分，因为两条路径都可能是 12。
3. **两套闭眼判据**。`closed_state_` 带回滞，仅用于面板显示；`closed_now` 为当帧真实比较，用于全部统计。混用会使半睁状态锁死为闭眼。
4. **PERCLOS 按时间统计**。用相邻帧时间差累加，分母恒为 60 秒，避免帧率漂移与开头虚高。
5. **眨眼、闭眼、哈欠分开**。闭合 0.08–0.40 秒计为眨眼；≥0.50 秒才确认闭眼并回溯计入 PERCLOS；MAR > 0.50 持续 1.2 秒计一次哈欠，只记录不报警。
6. **等级保持**。升级立即生效，降级需满足 L1/L2/L3 的 6/8/10 秒保持时长，防止提示闪烁。
7. **丢帧推进**。人脸丢失或关键点推理失败时调用 `GeoJudge::on_invalid_frame()` 推进暂停/缺测计时，避免旧的分心或疲劳进度跨缺测续命；长卡顿（`raw_dt > 0.6s`）恢复时也结算旧进度。
8. **分心暂停与冻结**。仅「有效 + 清醒睁眼 + 非张嘴」帧累计分心；闭眼、哈欠、无效帧时 3 秒计时冻结，0.40 秒内恢复则继续，超过才清零。
9. **倾角量测**。EAR 沿眼角连线的垂直方向量上下睑开合，歪头时不变形；姿态经 One Euro 滤波，单帧 >25° 跳变压住，连续 3 个新姿态确认才接受。

## 线程与资源

| 线程 | 职责 | 绑定 |
|---|---|---|
| 采集 | `cap.read()` 取帧，仅保留最新一帧 | — |
| 检测 A | YuNet 推理 + 后处理 | NPU 核 0 |
| 检测 B | YuNet 推理 + 后处理 | NPU 核 1 |
| 主线程 | 2d106det、WHENet（抽帧）、判定、绘制、编码输出 | NPU 核 2 |

控制口为 TCP 5001 单行文本协议（`calib` / `reset` / `status`），与图形界面解耦。
摄像头同一时刻仅允许一个进程打开，因此推流脚本包含单实例保护：清理残留进程并等待设备释放。

## 输出与配置

- **ROI 输出**：管道模式（`DMS_PIPE=1` 且 `DMS_ROI>=128`）写出 `side × (side + 112)` 合成图，上面是 112px 顶部状态栏、下面是人脸 ROI。640×480 采集 + `DMS_ROI=480` → 480×592；720p + `DMS_ROI=720` → 720×832。不设 `DMS_PIPE` 时离线输出整帧 `W×H`，状态栏贴顶不裁剪。
- **判定阈值**全部外置至 `configs/dms.conf`，代码内默认值与发布配置一致，缺文件时行为不变。
- **CSV 字段**：`frame,time_sec,state,ear,mar,pitch,yaw,closed_sec,perclos,yawns,blink_per_min,level,conclusion,dist_ratio,dist_sec,dist_dir,dist_alert`。离线输出 `outputs/<视频名>_geo.csv`，实时输出 `outputs/live_frames.csv`。
- **事件截图**：等级上升保存 `outputs/events/L{级别}_{帧号}_{时间}s.jpg`；分心告警保存 `outputs/events/DIST_{方向}_{帧号}_{时间}s.jpg`。
- **实时快照**：摄像头非管道模式每 3 帧写 `outputs/live/last.jpg`（原始帧，不含状态栏）。
- **控制口**：TCP 5001，单行文本，支持 `calib` / `reset` / `status`。

## 部署

仓库根目录执行 `cmake -B build`，产物落在根 `build/`，与 `models/`、`configs/` 同级，
因此编译与运行都在仓库根目录完成。`board/` 只含 C++ 源码、构建脚本与 RKNN 头文件。

构建只产出一个 `dms`，随后生成 `dms_geo`、`dms_demo`、`dms_probe`、`dms_debug`、`dms_compare`
五个软链，调用方式与各自独立成程序时一致。
主程序默认加载 `models/face_detection_yunet_2023mar.rknn`、`models/2d106det.rknn`、`models/whenet_int8_hybrid.rknn`。