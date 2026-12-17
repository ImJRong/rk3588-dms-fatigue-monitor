# RK3588 DMS — Driver Fatigue & Distraction Monitor

[![lint](https://github.com/ImJRong/rk3588-dms-fatigue-monitor/actions/workflows/ci.yml/badge.svg)](https://github.com/ImJRong/rk3588-dms-fatigue-monitor/actions/workflows/ci.yml)
![C++17](https://img.shields.io/badge/C%2B%2B-17-blue)
![RKNN](https://img.shields.io/badge/RKNN-2.5.0-005CED)
![License](https://img.shields.io/badge/license-MIT-green)

[简体中文](README.md) | **English**

Real-time driver fatigue and distraction monitoring on an Orange Pi 5 Plus (RK3588):
YuNet face detection (two NPU cores) → 2d106det 106 landmarks → WHENet head-pose regression
(hybrid-quantised, optional frame skipping) → `GeoJudge` temporal rules over EAR / MAR / head pose,
producing fatigue levels L0–L3 and a separate `DIST` distraction alert. The 112 px top status bar
shows four rows of text plus a head-direction dial on the right.

## Demo

<p align="center">
  <img src="docs/assets/demo_fatigue.gif" width="46%">
  <img src="docs/assets/demo_distraction.gif" width="46%">
  <br>
  <sub>Fatigue: CLOSED L1 → L2 → L3 STOP → YAWN　｜　Distraction: DOWN 2.2 s → DISTRACTED (3.0 s)</sub>
</p>

<p align="center">
  <img src="docs/assets/state_alert.jpg" width="31%">
  <img src="docs/assets/state_closed.jpg" width="31%">
  <img src="docs/assets/state_yawn.jpg" width="31%">
  <br>
  <sub>ALERT · L0　｜　CLOSED · L2　｜　YAWN (L3 STOP)</sub>
</p>

Default capture is 640×480; ROI output is 480×480 face view plus the 112 px status bar = **480×592**.
The GIFs above are cropped from the live browser stream and scaled to 480×592.

Status bar contents:

- Row 1: status lamp + instantaneous state (ALERT / CLOSED / YAWN / NO FACE) + fatigue level (L0 OK / L1 TIRED / L2 REST / L3 STOP)
- Row 2: PERCLOS bar and percentage + `closed` / `yawn` / `blink`
- Row 3: distraction direction and timer (`FORWARD` / direction `x.x/x.xs` / `ALERT LEFT x.xs` / `TIMER PAUSED`) + live `yaw` / `pitch`
- Row 4: conclusion (NORMAL DRIVING / TAKE A REST / REST SOON / STOP NOW / DISTRACTED / CANNOT MEASURE) + EAR/MAR/baseline
- Right dial: centre is the calibrated forward direction; the dot moves with yaw/pitch direction and magnitude; ring colour and progress arc show the 3 s large-angle timer, a full circle triggers the distraction alert

## Why no fatigue classifier

Drowsiness is a property of a time series, not of a single image: eyes shut for 100 ms are a blink,
900 ms is a microsleep, and the two frames look identical. That is why the industry measure, PERCLOS,
was defined in time from the start — Wierwille et al. (1994) specify the proportion of a minute during
which the eyelids are at least 80% closed, and the NHTSA-funded validation by Dinges et al. (1998)
found it the most reliable alertness index tested.

A three-class CNN outputs "which state does this frame look like", not "how long have the eyes been
shut". A 4.5 s closure is 135 independent frames; a few frames scored as alert break the run — the
longest continuous run measured here was 0.5 s. To get a duration you have to count frames outside the
model, by which point the time information is no longer part of it.

Geometry yields a continuous quantity instead: eye height over eye width (EAR, Soukupová & Čech, 2016)
is one real number per frame; below 40% of baseline counts as closed, integrating it over time gives
closure duration, and dividing by the window gives PERCLOS. A new driver only needs a baseline
recalibration (p90 of the last ~2 s), not a retrain.

Head pose is now obtained separately from the lightweight **WHENet** regression model (not a fatigue
classifier), which gives stable continuous angles under frontal sitting, closed eyes and head tilt.
Eye-occlusion detection is temporarily disabled; no occlusion gating is applied for now. A lightweight
eye-state classifier is planned as future work.

## Architecture

```mermaid
%%{init: {'themeVariables': {'fontFamily': 'Times New Roman, SimSun, serif'}}}%%
flowchart TB
    A[Camera / video] --> B[YuNet × 2<br/>NPU core 0 / core 1]
    B --> C[2d106det<br/>NPU core 2]
    C --> P[WHENet head pose<br/>NPU core 2 · every 2 frames by default]
    C --> D[EAR / MAR]
    P --> E[GeoJudge state machine<br/>PERCLOS · L0–L3 · DIST]
    D --> E
    E --> F[Top 112px status bar + head dial]
    F --> G[mp4 / CSV / event snapshots]
    F --> H[x264 → UDP / browser]
    I[TCP 5001<br/>calib / reset / status] -.-> E
```

Detection and the landmark + WHENet + judgement + rendering stage run on separate threads. RK3588 has
three NPU cores: two detector instances bind to cores 0 and 1 and take turns on the same input queue,
while landmarks use core 2. WHENet shares core 2 with landmarks (sequential inference) and runs on every
second frame by default, reusing the last pose on intermediate frames. A frame still has to pass through
both stages in order, so per-frame latency is unchanged; but the next frame can start detection while
the previous one is still being post-processed, doubling detection throughput — the parallelism buys
throughput, not lower latency.

Queue depth depends on the input. Files are compared against the baseline frame by frame, so depth is 2
and results are consumed in frame order — nothing is dropped. A camera keeps only the newest frame, so
depth is 1 and a full queue drops the older one. Video is a live stream — a backlog of stale frames means
what you see was captured seconds ago; dropping a frame is invisible, a one-second delay is not. Details in
[`docs/architecture.md`](docs/architecture.md).

## Layout

| Path | Contents |
|---|---|
| `board/src/core/` | Detection, landmarks, WHENet pose, judgement (pure algorithms, no I/O); classifier kept for the legacy `dms_demo` / `dms_compare` chain only |
| `board/src/apps/` | Entry points. The build produces a single `dms` binary and every other name is a symlink to it: `dms_geo` (main), `dms_demo` (legacy reference chain), `dms_probe` (model check), debug tools |
| `board/third_party/rknn/` | RKNN headers; the runtime is provided by the system |
| `configs/dms.conf` | Judgement thresholds; edit and restart, no rebuild |
| `models/` | Weights and source ONNX files required at runtime; see [`models/README.md`](models/README.md) |
| `research/` | Python prototypes and threshold experiments |
| `tools/` | Model conversion, streaming, viewer, diagnostics |
| `docs/` | Rule derivation, architecture, development log |

## Quick start

Requirements (Ubuntu 22.04):

| Component | Version | Source |
|---|---|---|
| gcc / g++ | 11 | `sudo apt install build-essential` |
| CMake | ≥ 3.16 | `sudo apt install cmake` |
| OpenCV | 4.5.4 | `sudo apt install libopencv-dev` |
| librknnrt | 2.5.0 | `rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so` from Rockchip `rknn-toolkit2`, copy to `/usr/lib/` |

```bash
git clone https://github.com/ImJRong/rk3588-dms-fatigue-monitor.git ~/dms
cd ~/dms
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
```

The build runs in the repository root and the binaries land in the root `build/`, next to `models/` and
`configs/`, so they run from there without any path changes. Video and camera input are yours to supply.

```bash
./build/dms_geo path/to/video.mp4 outputs/video_geo.mp4       # offline, full frame + status bar
./build/dms_geo 0                                             # live, calibrate first
DMS_PIPE=1 DMS_ROI=480 ./build/dms_geo path/to/video.mp4 /tmp/out.mp4 0 > /dev/null
                                                              # offline ROI output (480×592)
```

In live mode press `C` to calibrate (face the camera, keep eyes open for ~2 s; p90 of valid EAR samples
becomes the open-eye baseline, median pose becomes zero) and `R` to reset. The same commands are on the
control port:

```bash
echo calib  | nc <board-ip> 5001
echo status | nc <board-ip> 5001
```

For offline batch tests set `DMS_AUTO_CALIB=1`: after ~2 s of buffered valid frames a single automatic
calibration is performed (file/test only; live mode still requires manual confirmation).

Streaming:

| Mode | Board | Viewer |
|---|---|---|
| LAN window | `sh tools/vpu_udp.sh [720p]` | `python tools/udp_view.py` |
| Browser | `sh tools/vpu_browser.sh [720p]` | `http://<board-ip>:8081` |

Encoding is libx264 zerolatency, muxing in the same process. Default capture is 640×480 YUYV with ROI 480,
output **480×592**; `720p` captures 1280×720 MJPG with ROI 720, output **720×832**.
The board sends to `127.0.0.1:5000` by default; add the host address to watch from another machine:

```bash
DMS_DEST=<pc-ip>:5000 sh tools/vpu_udp.sh 720p
python tools/udp_view.py --ctrl-host <board-ip>
```

## Judgement rules

### Fatigue (L0–L3)

| Metric | Threshold | Notes |
|---|---|---|
| Open-eye baseline | Manual / offline auto calibration | p90 of valid EAR samples over the last ~2 s |
| Closed-eye threshold | baseline × 0.40 | Confirmed closed after 0.5 s below it |
| Hysteresis release | baseline × 0.75 | Display de-bounce only |
| Blink | 0.08–0.40 s | Counted, excluded from PERCLOS |
| Yawn | MAR > 0.50 for 1.2 s | Counted only, not used for fatigue grading |
| L1 | 2 s of continuous closure | — |
| L2 | 3 s of continuous closure; or PERCLOS ≥ 15% held for 5 s | Either condition |
| L3 | 5 s of continuous closure; or PERCLOS ≥ 30% held for 3 s | Either condition |
| Alarm hold | L1 6 s / L2 8 s / L3 10 s | Escalation is immediate, de-escalation waits out the hold |

PERCLOS uses a 60 s time-based window; brief EAR excursions inside a closure tolerate 0.60 s.

### Distraction (DIST, independent of fatigue level)

| Metric | Threshold | Notes |
|---|---|---|
| Off-forward start angle | 15° | Head deviation above this contributes to the 30 s DIST ratio |
| Return-to-forward angle | 11° | Hysteresis to stop direction text/DIST flicker |
| Horizontal distract angle | yaw ≥ 45° | Sustained for 3 s triggers `DISTRACTED` |
| Vertical distract angle | pitch ≥ 30° | Sustained head down/up for 3 s triggers `DISTRACTED` |
| Window | 30 s | `dist_ratio` is the off-forward time fraction; the ratio alone does not alert |

The distraction timer accumulates only on valid frames where the driver is alert with eyes open and not
yawning. Closed eyes, yawning or invalid frames **freeze** the 3 s timer: if valid alert
frames resume within 0.40 s (`blink_max_sec`), the accumulated progress continues; otherwise it resets.
A normal blink therefore does not wipe the timer, while sustained closure/yawning cannot be
misread as distraction. During those pauses, `yaw` / `pitch` and the dial still display whenever WHENet
pose is available.

Formulas, landmark indices, calibration quality checks and references are in
[`docs/geometric_rules.md`](docs/geometric_rules.md).

## Performance (measured on the board)

Current version (with WHENet, `DMS_POSE_EVERY=2`):

| Item | Value | Context |
|---|---|---|
| Live capture rate | 28.4–28.5 fps | 640×480 YUYV, board live log (2026-12-17) |
| Detection (amortised) | 11.6 ms/frame | same run, two detector threads on NPU cores 0/1 |
| Landmarks + WHENet (amortised) | 16.4 ms/frame | same run, WHENet shares core 2, every 2 frames |
| Drawing | 0.9–1.1 ms/frame | same run |
| Offline test3 | 30.0 ms/frame (detection 18.5 + landmarks/WHENet 11.5) | 720×1280, 1400 frames, ROI pipe mode |

Detection and the landmark/WHENet stage run on separate threads, so per-frame figures are not additive.
Output rate is mainly limited by the source camera. 720p MJPG capture tops out around 26–28 fps.
Numbers vary with the CPU governor.

## Known limitations

- Eye occlusion detection is temporarily disabled: hands, glasses and paper occluders are not detected; 2d106det still forces 106 landmarks on occluded eyes, so EAR/angles on such frames may be unreliable. A lightweight eye-state classifier is planned as future work
- WHENet still runs only after 2d106det landmarks succeed; if landmarks fail completely the frame shows `CANNOT MEASURE` and angles are `--`
- Half-closed eyes are not reliably detectable: at 640×480 the eye is about 40×15 px, and 50% openness differs from fully closed by only 2–3 px
- A monocular camera cannot tell whether the driver faces it, so a skewed calibration pose shifts every angle-based decision
- Sunglasses break EAR and a face mask breaks MAR; occlusion detection is currently disabled
- Lighting changes are not tracked — the baseline only moves when calibration runs
- Research prototype; not validated in a vehicle and not for production or safety-critical use

## Documentation

- [`docs/architecture.md`](docs/architecture.md) — layering, data flow, threading, output and config
- [`docs/geometric_rules.md`](docs/geometric_rules.md) — EAR/MAR/WHENet pose, calibration, fatigue and distraction rules, known limitations and references
- [`docs/guide.md`](docs/guide.md) — full manual: parameters, calibration, streaming, output layout, model conversion
- [`docs/PROGRESS.md`](docs/PROGRESS.md) — stage log and post-mortems
- [`docs/board.md`](docs/board.md) — board deployment and troubleshooting
- [`docs/conventions.md`](docs/conventions.md) — directory layout, file naming, commit titles

## License

Code is released under the MIT License — see [`LICENSE`](LICENSE).

The `2d106det` weights come from InsightFace and are licensed for non-commercial research only. They are
included here solely so the experiments can be reproduced; commercial use requires a separate license from
the rights holder. WHENet weights come from the public upstream project; confirm its licence before
commercial use. No datasets or captured footage are included.

This is a research prototype. It has not been validated in a vehicle and must not be used for production
systems or safety-critical decisions.