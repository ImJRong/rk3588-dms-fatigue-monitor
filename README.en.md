# RK3588 DMS — Driver Fatigue Monitor

[![lint](https://github.com/ImJRong/rk3588-dms-fatigue-monitor/actions/workflows/ci.yml/badge.svg)](https://github.com/ImJRong/rk3588-dms-fatigue-monitor/actions/workflows/ci.yml)
![C++17](https://img.shields.io/badge/C%2B%2B-17-blue)
![RKNN](https://img.shields.io/badge/RKNN-2.5.0-005CED)
![License](https://img.shields.io/badge/license-MIT-green)

[简体中文](README.md) | **English**

Real-time driver fatigue monitoring on an Orange Pi 5 Plus (RK3588). YuNet detects the face, 2d106det
returns 106 landmarks, and EAR / MAR / head-pose rules grade the driver from L0 to L3 — no classifier
in the loop. Output can be watched in a local window or in a browser.

## Demo

<p align="center"><img src="docs/assets/demo.webp" width="560"></p>

<p align="center">
  <img src="docs/assets/state_alert.jpg" width="31%">
  <img src="docs/assets/state_closed.jpg" width="31%">
  <img src="docs/assets/state_yawn.jpg" width="31%">
  <br>
  <sub>ALERT · L0　｜　CLOSED · L2　｜　YAWN · L3</sub>
</p>

Captured at 640×480; the output is a square ROI crop (480×576).
The clip runs through alert → eyes closed → yawning.

## Why not a classifier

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
closure duration, and dividing by the window gives PERCLOS. The same number can be inspected item by
item, and a new driver only needs a baseline recalibration (p90 of the last 2 s), not a retrain.

The cost is dependence on landmark accuracy: at 640×480 an eye is about 40×15 px, where 50% open and
fully closed differ by only 2–3 px, so the half-open state cannot be resolved; beyond roughly 40° of
yaw the far-side landmarks degrade and pose gating rejects the frame. Both limits come from
resolution, not from the choice of method.

## Architecture

```mermaid
%%{init: {'themeVariables': {'fontFamily': 'Times New Roman, SimSun, serif'}}}%%
flowchart TB
    A[Camera / video] --> B[YuNet × 2<br/>NPU core 0 / core 1]
    B --> C[2d106det<br/>NPU core 2]
    C --> D[EAR / MAR / head pose]
    D --> E[Judgement state machine<br/>PERCLOS · levels · hold]
    E --> F[OSD overlay]
    F --> G[mp4 / CSV]
    F --> H[x264 → UDP / RTSP]
    I[TCP 5001<br/>calib / reset] -.-> E
```

Detection and landmark + judgement + rendering run on separate threads. RK3588 has three NPU cores: two
detector instances bind to core 0 and core 1 and take turns on the same input queue, while landmarks run on
core 2. A frame still has to pass through both stages in order, so per-frame latency is unchanged; but the
next frame can start detection while the previous one is still being post-processed, doubling detection
throughput — the parallelism buys throughput, not lower latency.

Queue depth depends on the input. Files are compared against the baseline frame by frame, so depth is 2 and
results are consumed in frame order — nothing is dropped. A camera keeps only the newest frame, so depth is 1
and a full queue drops the older one. Video is a live stream — a backlog of stale frames means what you see
was captured seconds ago; dropping a frame is invisible, a one-second delay is not. Details in
[`docs/architecture.md`](docs/architecture.md).

## Layout

| Path | Contents |
|---|---|
| `board/src/core/` | Detection, landmarks, judgement, PERCLOS (pure algorithms, no I/O); classifier kept for `dms_demo` / `dms_compare` only |
| `board/src/apps/` | Entry points. The build produces a single `dms` binary and every other name is a symlink to it: `dms_geo` (main), `dms_demo` (reference chain), `dms_probe` (model check), debug tools |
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
./build/dms_geo path/to/video.mp4 outputs/video_geo.mp4       # offline
./build/dms_geo 0                                             # live, calibrate first
```

In live mode press `C` to calibrate (p90 of the last 2 s of EAR becomes the open-eye baseline) and `R` to
reset. The same commands are on the control port:

```bash
echo calib  | nc <board-ip> 5001
echo status | nc <board-ip> 5001
```

Streaming:

| Mode | Board | Viewer |
|---|---|---|
| LAN window | `sh vpu_udp.sh [720p]` | `python tools/udp_view.py` |
| Browser | `sh vpu_browser.sh [720p]` | `http://<board-ip>:8081` |

Encoding is libx264 zerolatency, muxing in the same process, output is a square ROI. The board sends to `127.0.0.1:5000` by default; add the host address to watch from another machine:

```bash
DMS_DEST=<pc-ip>:5000 sh vpu_udp.sh 720p
python tools/udp_view.py --ctrl-host <board-ip>
```

## Judgement rules

| Metric | Threshold | Notes |
|---|---|---|
| Open-eye baseline | Manual calibration | p90 of EAR over the last 2 s |
| Closed-eye threshold | baseline × 0.40 | Confirmed closed after 0.5 s below it |
| Hysteresis release | baseline × 0.75 | Display de-bounce only |
| Blink | 0.08–0.40 s | Counted, excluded from PERCLOS |
| L1 | 2 s of continuous closure | — |
| L2 | 3 s of continuous closure; or PERCLOS ≥ 15% held for 5 s | Either condition |
| L3 | 5 s of continuous closure; or PERCLOS ≥ 30% held for 3 s | Either condition |
| Alarm hold | 6 / 8 / 10 s | Escalation is immediate, de-escalation waits out the hold |

Formulas, landmark indices and references are in [`docs/geometric_rules.md`](docs/geometric_rules.md).

## Performance (measured on the board)

| Item | Value |
|---|---|
| Face detection (single core) | 17.2–23.5 ms |
| Face detection (two cores, amortised per frame) | 7.0–11.0 ms |
| 106 landmarks | 4.5–4.9 ms |
| Per frame | 9.0–12.0 ms (84–111 fps) |
| Capture rate | 640×480 YUYV 30 fps; 1280×720 MJPG about 26 fps |

The three test clips are 1280×720, 720×1280 and 480×854; detection input is always scaled to 640×640.
Numbers vary with the CPU governor — the figures above were taken under `ondemand`. Processing is faster
than the camera, so the output rate follows the camera.

## Known limitations

- Half-closed eyes are not detectable: at 640×480 the eye is about 40×15 px, and 50% openness differs
  from fully closed by only 2–3 px
- A monocular camera cannot tell whether the driver faces it, so a skewed calibration pose shifts every
  angle-based decision
- Beyond roughly 40° of yaw the far eye loses valid landmarks and the frame is gated out as invalid
- Sunglasses break EAR and a face mask breaks MAR; neither is handled
- Lighting changes are not tracked — the baseline only moves when calibration runs

## Documentation

- [`docs/architecture.md`](docs/architecture.md) — layering, data flow, threading
- [`docs/geometric_rules.md`](docs/geometric_rules.md) — formulas, threshold provenance, references
- [`docs/guide.md`](docs/guide.md) — full manual: landmark selection, calibration, streaming, model conversion
- [`docs/PROGRESS.md`](docs/PROGRESS.md) — stage log and post-mortems
- [`docs/board.md`](docs/board.md) — board deployment and troubleshooting
- [`docs/conventions.md`](docs/conventions.md) — directory layout, file naming, commit titles

## License

Code is released under the MIT License — see [`LICENSE`](LICENSE).

The `2d106det` weights come from InsightFace and are licensed for non-commercial research only. They are
included here solely so the experiments can be reproduced; commercial use requires a separate license from
the rights holder. No datasets or captured footage are included.

This is a research prototype. It has not been validated in a vehicle and must not be used for production
systems or safety-critical decisions.
