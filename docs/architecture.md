# 系统架构

代码分层、数据流、线程模型和模块边界如下。判定公式见 [`rules.md`](rules.md)，部署与运行见 [`usage.md`](usage.md)。

## 分层

```
apps/           进程入口：参数解析、采集/解码、绘制、输出
                 编译产物只有一个 dms，按 argv[0] 或子命令分派到六个入口：
                 dms_geo  dms_demo  dms_probe  dms_debug  dms_compare  dms_bench
                   │
core/           纯逻辑，不直接读写文件、不建 socket、无界面，可单测
                 face_detector       人脸检测（YuNet）与裁脸
                 face_landmark       106 关键点（2d106det）
                 head_pose_whenet    WHENet 头姿回归（224×224 RGB，输出 yaw/pitch/roll）
                 geo_judge           判定状态机（EAR/MAR/头姿/分心 → 等级与 DIST）
                 judge_config        配置文本解析与参数关系校验（供 dms_geo 调用）
                 stage_prof          阶段计时钩子（dms_bench 用，默认空指针零开销）
                 legacy_classifier   旧 MobileNetV3 三分类（旧对照链路用）
                 perclos             旧分类器链路的 PERCLOS 时间窗（主链路在 geo_judge 内）
                   │
third_party/    RKNN 头文件（运行库由系统提供）
```

依赖方向单向：`apps → core`，core 之间仅 `geo_judge → face_detector/face_landmark`、`judge_config → geo_judge` 的类型依赖。
不做文件、网络和界面操作，可在 PC 上做离线回归与单元测试。每个模块文件头都写明职责与输入输出约定。

## 数据流

```
/dev/video0 ─┐
             ├─► FrameGrabber ──► 输入队列 ──┬─► 检测线程 A（NPU 核 0）─┐
视频文件 ────┘                                └─► 检测线程 B（NPU 核 1）─┘
                                                                       ▼
                                                          按帧号归并的结果表
                                                                       │
                                                                       ▼
                                        主线程：2d106det（NPU 核 2）
                                                → WHENet（NPU 核 2，默认每 2 帧）或 2D 几何回退
                                                → GeoJudge 判定 → 状态栏 + 头部方向圆盘
                                                                       │
                    ┌──────────────────────────────────────────────────┤
                    ▼                          ▼                       ▼
              stdout 原始/ROI 帧        mp4 / CSV / 事件截图       TCP 5001（默认本机）
                    │
                    ▼
        ffmpeg → H.264 → UDP/MPEG-TS 或浏览器
```

### 并行结构与队列

- 两个 `FaceDetector` 实例各绑一个 NPU 核（默认核 0、核 1），从同一输入队列取帧，谁空谁取
- 关键点、WHENet、判定和绘制留在主线程，绑核 2；WHENet 与关键点顺序推理，默认 `DMS_POSE_EVERY=2`，中间帧复用上一帧姿态
- 检测结果按帧号存进有序表，主线程按帧号消费：文件模式等号到齐，摄像头模式取最新
- 一帧仍要走完检测与后处理两道工序，单帧延迟不变；双检测线程提升的是吞吐

队列深度按输入分：文件模式容量 2，按帧号消费，不丢帧；摄像头模式容量 1，写满丢旧帧，避免积压变成画面延迟。环境变量见 [`usage.md`](usage.md#常用环境变量)。

## 判定状态机分工

每帧依次经过：校准缓存 → 测量（EAR / MAR / 头姿）→ 有效性门控 → 姿态平滑 → 瞬时状态 → 时序累计 → 分级与保持；分心（`DIST`）独立计算，不并入疲劳等级。阈值和推导见 [`rules.md`](rules.md)。

实现上的几条约定：

- **头姿与眼睛解耦**：WHENet 看整张脸，闭眼、打哈欠时仍能输出角度；只有走 2D 几何回退时才受眼部关键点有效性约束
- **外部姿态显式区分**：`ext_pose != nullptr` 表示 WHENet 输出或抽帧复用，`nullptr` 才走内部 2D 回退，不靠 `pose_used` 猜测
- **显示与统计分离**：`closed_state_` 带回滞，仅控制面板显示；`closed_now` 为当帧真实比较，用于全部统计
- **丢帧推进**：人脸丢失或关键点失败调用 `GeoJudge::on_invalid_frame()` 结算暂停与缺测计时，避免旧进度跨缺测续命
- **倾角不变**：EAR 沿眼角连线垂直方向量取上下睑开合；姿态经 One Euro 滤波与跳变确认

## 线程与资源

| 线程 | 职责 | 绑定 |
|---|---|---|
| 采集 | `cap.read()` 取帧，仅保留最新一帧 | — |
| 检测 A | YuNet 推理 + 后处理 | NPU 核 0 |
| 检测 B | YuNet 推理 + 后处理 | NPU 核 1 |
| 主线程 | 2d106det、WHENet（抽帧）、判定、绘制、编码输出 | NPU 核 2 |

控制口为 TCP 5001 单行文本协议（`calib` / `reset` / `status`），与图形界面解耦；默认只监听 `127.0.0.1`，局域网访问需设置 `DMS_CTRL_BIND=0.0.0.0`。摄像头同一时刻只允许一个进程打开，推流脚本包含单实例保护。

## 输出与配置

- **ROI 输出**：设置 `DMS_PIPE=1` 且 `DMS_ROI>=128` 时写出 `side × (side+112)` 合成图（顶部状态栏 + 人脸 ROI）；否则离线输出整帧 `W×H`，状态栏贴顶不裁剪
- **判定阈值**全部外置到 `configs/dms.conf`，代码默认值与发布配置一致，缺文件时行为不变；启动时校验数值与参数关系，写错直接报错退出，未知项警告并忽略
- **输出文件与 CSV 字段**见 [`usage.md`](usage.md#输出统计与控制口)；离线量化评测脚本为 `tools/eval_geo.py`
- **模型加载**：主程序 `dms_geo` 默认加载 `models/face_detection_yunet_2023mar.rknn`、`models/2d106det.rknn`、`models/whenet_int8_hybrid.rknn`；旧对照链路另需 `mobilenet_v3_small_224.rknn`

## 入口与构建

在仓库根目录执行 `cmake -B build`，产物落在根 `build/`，与 `models/`、`configs/` 同级。构建只产出一个 `dms`，随后生成六个软链，调用方式与各自独立成程序时一致：

| 入口 | 用途 |
|---|---|
| `dms_geo` | 主链路：检测 + 关键点 + WHENet + 规则判定 + 状态栏，离线/实时输出 |
| `dms_demo` | 旧 MobileNetV3 三分类对照链路（legacy） |
| `dms_compare` | 旧三分类对照：单张图三种裁脸方案对比（legacy） |
| `dms_debug` | 旧分类链路中间图像导出（legacy，调试用） |
| `dms_probe` | 模型体检：打印 RKNN 输入输出并跑样例图 |
| `dms_bench` | 分阶段延迟基准：serial 分解 / `--pipeline` 流水线，输出 p50/p95/p99，见 [`benchmark.md`](benchmark.md) |