# RK3588 DMS — 驾驶员疲劳与分心监测

[![lint](https://github.com/ImJRong/rk3588-dms-fatigue-monitor/actions/workflows/ci.yml/badge.svg)](https://github.com/ImJRong/rk3588-dms-fatigue-monitor/actions/workflows/ci.yml)
![C++17](https://img.shields.io/badge/C%2B%2B-17-blue)
![RKNN](https://img.shields.io/badge/RKNN-2.5.0-005CED)
![License](https://img.shields.io/badge/license-MIT-green)

**简体中文** | [English](README.en.md)

在 Orange Pi 5 Plus（RK3588）上实时监测驾驶员疲劳与分心：
YuNet 检测人脸（双 NPU 核）→ 2d106det 提取 106 关键点 → WHENet 回归头部姿态 →
`GeoJudge` 按 EAR / MAR / 头姿做时序判定，输出 L0–L3 疲劳等级和 `DIST` 分心告警。

## 效果

<p align="center">
  <img src="docs/assets/demo_fatigue.gif" width="46%">
  <img src="docs/assets/demo_distraction.gif" width="46%">
  <br>
  <sub>清醒 → 闭眼 → 打哈欠　｜　偏头 → DISTRACTED → 回正</sub>
</p>

<p align="center">
  <img src="docs/assets/state_alert.jpg" width="31%">
  <img src="docs/assets/state_closed.jpg" width="31%">
  <img src="docs/assets/state_yawn.jpg" width="31%">
  <br>
  <sub>ALERT · L0　｜　CLOSED · L2　｜　YAWN（L3 STOP）</sub>
</p>

上方 GIF 是从实时推流画面裁出的完整过程。画面顶部显示当前状态、疲劳等级、PERCLOS、分心计时和头部方向圆盘，详细说明见[使用说明](docs/usage.md)。

## 为什么不用疲劳分类模型

疲劳是时间属性：闭眼 100 ms 是眨眼，持续数秒才是疲劳。EAR / MAR 给出连续、可解释的测量值，
PERCLOS 按时间窗统计闭眼时长；换人只需重新校准基线，不必重训模型。头姿由 WHENet 回归模型单独给出，
闭眼或打哈欠时仍可测量。早期 CNN 对照数据见[开发记录](docs/dev_notes.md)，判据推导见[判定规则](docs/rules.md)。

## 架构

```mermaid
%%{init: {'theme': 'neutral', 'themeVariables': {'fontFamily': 'Arial, Microsoft YaHei, sans-serif', 'fontSize': '15px'}, 'flowchart': {'nodeSpacing': 35, 'rankSpacing': 40}}}%%
flowchart TB
    A([摄像头 / 视频])
    subgraph S1[感知层]
        B[人脸检测<br/>定位驾驶员面部] --> C[关键点定位<br/>眼睛、嘴、鼻尖]
        C --> P[头姿估计<br/>转头 / 低头抬头]
        C --> D[眼嘴度量<br/>EAR 眼开合<br/>MAR 张嘴]
    end
    subgraph S2[判定层]
        E[规则判定<br/>疲劳 L0–L3<br/>分心 DIST]
    end
    subgraph S3[输出层]
        F([显示 / 保存 / 推流])
    end
    A --> B
    P --> E
    D --> E
    E --> F
```

实时模式启动会用默认基线兜底，直接进入判定；想按本人眼睛重新校准，就按 `C` 或通过控制口发送 `calib`。检测与判定分线程并行，模块与线程细节见[系统架构](docs/architecture.md)。

## 快速开始

板端依赖与版本见[部署参数](docs/deployment.md)；编译运行、环境变量、ROI 输出、控制口、推流和故障排查见[使用说明](docs/usage.md)。

```bash
git clone https://github.com/ImJRong/rk3588-dms-fatigue-monitor.git ~/dms
cd ~/dms
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8

./build/dms_geo path/to/video.mp4 outputs/video_geo.mp4   # 离线处理
./build/dms_geo 0                                         # 实时，默认基线兜底
```

实时模式按 `C` 校准、按 `R` 重置；离线批量测试可加 `DMS_AUTO_CALIB=1`。

离线评测：先跑视频得到 `outputs/<视频名>_geo.csv`，再执行 `python3 tools/eval_geo.py outputs/<视频名>_geo.csv`；
可加 `--labels labels.csv` 计算事件精确率/召回率/F1，格式见脚本开头。

## 判定规则

疲劳按连续闭眼时长或 60 秒 PERCLOS 分 L0–L3，眨眼和哈欠只计数；分心按 yaw / pitch 同向偏转持续 3 秒触发 DIST。眼遮挡暂不处理。完整公式、阈值、校准质检与限制见[判定规则](docs/rules.md)。

## 性能

实时摄像头 640×480 可贴着 30 fps 采集上限运行，720p / 1080p MJPG 约 25 fps；文件模式分阶段延迟、NPU 利用率与测试口径见[基准测试](docs/benchmark.md)。

## 文档

- [`docs/usage.md`](docs/usage.md) — 环境、编译运行、校准、画面与状态、推流、输出与排障
- [`docs/architecture.md`](docs/architecture.md) — 模块分层、数据流、线程模型与配置
- [`docs/rules.md`](docs/rules.md) — 判定公式、阈值、校准质检、已知限制与参考文献
- [`docs/quantization.md`](docs/quantization.md) — 量化选型与对照数据：FP16 / INT8 / hybrid、单模型延迟、逐层敏感度
- [`docs/benchmark.md`](docs/benchmark.md) — 分阶段延迟与吞吐测试数据：文件模式、实时摄像头、NPU 利用率、RGA 对比、长尾帧分析
- [`docs/deployment.md`](docs/deployment.md) — 部署参数：版本、权重 sha256 与许可、算子落点、调度与状态码
- [`docs/dev_notes.md`](docs/dev_notes.md) — 开发过程、实验数据与踩坑记录
- [`models/README.md`](models/README.md) — 模型文件清单、转换方法与许可
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — 目录职责、命名与提交约定

## 许可与声明

代码采用 MIT 许可，见 [`LICENSE`](LICENSE)。

- `2d106det` 权重源自 InsightFace，仅限非商业研究用途；商业使用需另行授权
- WHENet 权重来自公开项目，商业使用前请确认上游许可
- 项目目前是研究原型，未在实车环境验证，不能直接用于量产或安全相关决策
- 仓库里没有数据集和采集素材