# RK3588 DMS — Driver Fatigue & Distraction Monitor

[![lint](https://github.com/ImJRong/rk3588-dms-fatigue-monitor/actions/workflows/ci.yml/badge.svg)](https://github.com/ImJRong/rk3588-dms-fatigue-monitor/actions/workflows/ci.yml)
![C++17](https://img.shields.io/badge/C%2B%2B-17-blue)
![RKNN](https://img.shields.io/badge/RKNN-2.5.0-005CED)
![License](https://img.shields.io/badge/license-MIT-green)

[简体中文](README.md) | **English**

Real-time driver fatigue and distraction monitoring on an Orange Pi 5 Plus (RK3588):
YuNet face detection (two NPU cores) → 2d106det 106 landmarks → WHENet head-pose regression →
`GeoJudge` temporal rules over EAR / MAR / head pose, producing fatigue levels L0–L3 and a separate
`DIST` distraction alert.

## Demo

<p align="center">
  <img src="docs/assets/demo_fatigue.gif" width="46%">
  <img src="docs/assets/demo_distraction.gif" width="46%">
  <br>
  <sub>Alert → closed eyes → yawn　｜　Head tilt → DISTRACTED → back to forward</sub>
</p>

<p align="center">
  <img src="docs/assets/state_alert.jpg" width="31%">
  <img src="docs/assets/state_closed.jpg" width="31%">
  <img src="docs/assets/state_yawn.jpg" width="31%">
  <br>
  <sub>ALERT · L0　｜　CLOSED · L2　｜　YAWN (L3 STOP)</sub>
</p>

The GIFs above are full-duration crops of the live stream. The top status bar shows the current
state, fatigue level, PERCLOS, distraction timer and head-direction dial; see the
[usage manual](docs/usage.md) for details.

## Why no fatigue classifier

Fatigue is a property of time: closed eyes for 100 ms is a blink, while several seconds is fatigue.
EAR / MAR provide continuous, explainable measurements and PERCLOS integrates closure over a time
window; a new driver only needs a baseline recalibration, not retraining. Head pose comes from the
separate WHENet regression model and remains available with closed eyes or during a yawn. Early CNN
comparison data is in the [development notes](docs/dev_notes.md); rule derivation is in
[Rules](docs/rules.md).

## Architecture

```mermaid
%%{init: {'theme': 'neutral', 'themeVariables': {'fontFamily': 'Arial, Microsoft YaHei, sans-serif', 'fontSize': '15px'}, 'flowchart': {'nodeSpacing': 35, 'rankSpacing': 40}}}%%
flowchart TB
    A([Camera / video])
    subgraph S1[Perception]
        B[Face detection<br/>locate the driver] --> C[Landmarks<br/>eyes, mouth, nose]
        C --> P[Head pose<br/>turning / nodding]
        C --> D[Eye / mouth metrics<br/>EAR eye opening<br/>MAR mouth opening]
    end
    subgraph S2[Judgement]
        E[Rule decision<br/>fatigue L0–L3<br/>distraction DIST]
    end
    subgraph S3[Output]
        F([Display / save / stream])
    end
    A --> B
    P --> E
    D --> E
    E --> F
```

Live mode starts with a default baseline so judgement works immediately; press `C` or send `calib`
over the control port to recalibrate for your own eyes. Detection and judgement run on separate
threads; see [Architecture](docs/architecture.md) for modules, queues and threads.

## Quick start

Pinned toolchain versions are in [Deployment reference](docs/deployment.md); build/run, environment variables, ROI output, control port, streaming and troubleshooting are in the [usage manual](docs/usage.md).

```bash
git clone https://github.com/ImJRong/rk3588-dms-fatigue-monitor.git ~/dms
cd ~/dms
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8

./build/dms_geo path/to/video.mp4 outputs/video_geo.mp4   # offline
./build/dms_geo 0                                         # live, starts with default baseline
```

Press `C` to calibrate and `R` to reset in live mode; set `DMS_AUTO_CALIB=1` for offline batch tests.

Offline evaluation: run a video to produce `outputs/<name>_geo.csv`, then run
`python3 tools/eval_geo.py outputs/<name>_geo.csv`; add `--labels labels.csv` for event precision/recall/F1
(the format is documented at the top of the script).

## Judgement rules

Fatigue is graded L0–L3 by continuous eye-closure time or 60 s PERCLOS; blinks and yawns are counted only. Distraction triggers DIST after 3 s of same-direction yaw / pitch deviation. Eye occlusion is not handled yet. Full formulas, thresholds, calibration checks and limitations are in [Rules](docs/rules.md).

## Performance

Live 640×480 runs up to the 30 fps capture limit; 720p / 1080p MJPG about 25 fps. Per-stage latency, NPU utilisation and methodology are in [Benchmark](docs/benchmark.md).

## Documentation

- [`docs/usage.md`](docs/usage.md) — setup, build/run, calibration, screen and states, streaming, outputs, troubleshooting
- [`docs/architecture.md`](docs/architecture.md) — layering, data flow, threading and configuration
- [`docs/rules.md`](docs/rules.md) — formulas, thresholds, calibration checks, limitations and references
- [`docs/quantization.md`](docs/quantization.md) — quantization choices and comparison data: FP16 / INT8 / hybrid, single-model latency, per-layer sensitivity
- [`docs/benchmark.md`](docs/benchmark.md) — per-stage latency and throughput data: file mode, live camera, NPU utilisation, RGA comparison, tail-latency analysis
- [`docs/deployment.md`](docs/deployment.md) — deployment parameters: versions, weight sha256 and licences, operator placement, scheduling and status codes
- [`docs/dev_notes.md`](docs/dev_notes.md) — development history, experiments and post-mortems
- [`models/README.md`](models/README.md) — model files, conversion and licences
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — directory responsibilities, naming and commit conventions

## License

Code is released under the MIT License — see [`LICENSE`](LICENSE).

- `2d106det` weights come from InsightFace and are licensed for non-commercial research only; commercial use requires a separate licence
- WHENet weights come from the public upstream project; confirm its licence before commercial use
- Research prototype; not validated in a vehicle and not for production or safety-critical decisions
- No datasets or captured footage are included in the repository