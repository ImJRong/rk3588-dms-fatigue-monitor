# RK3588 DMS — Driver Fatigue Monitor

[![lint](https://github.com/ImJRong/rk3588-dms-fatigue-monitor/actions/workflows/ci.yml/badge.svg)](https://github.com/ImJRong/rk3588-dms-fatigue-monitor/actions/workflows/ci.yml)

[简体中文](README.md) | **English**

Real-time driver fatigue monitoring on an Orange Pi 5 Plus (RK3588). YuNet detects the face, 2d106det
returns 106 landmarks, and EAR / MAR / head-pose rules grade the driver from L0 to L3 — no classifier
in the loop. Output can be watched in a local window or in a browser.

## Why not a classifier

A three-class CNN scores well on self-collected data but does not see how long the eyes stay shut: on a
clip with a 4.5 s continuous closure the best model reported 0.5 s. Landmarks are a regression task —
they only care about facial geometry, so they hold up under lighting and scene changes. Their output is
continuous and auditable, and a new driver needs a recalibration, not a retrain.

## Architecture

```mermaid
flowchart LR
    A[Camera / video] --> B[YuNet<br/>NPU core 0]
    B --> C[2d106det<br/>NPU core 1]
    C --> D[EAR / MAR / head pose]
    D --> E[Judgement state machine<br/>PERCLOS · levels · hold]
    E --> F[OSD overlay]
    F --> G[mp4 / CSV]
    F --> H[x264 → UDP / RTSP]
    I[TCP 5001<br/>calib / reset] -.-> E
```

Detection runs as one stage and landmark + judgement + rendering as the other. The queue between them is
one frame deep and drops the oldest entry: queueing here turns directly into display latency. Per-frame
latency is unchanged; the throughput ceiling rises from about 31 fps to 60 fps. Details in
[`docs/architecture.md`](docs/architecture.md).

## Layout

| Path | Contents |
|---|---|
| `board/src/core/` | Detection, landmarks, judgement, PERCLOS, classifier (pure algorithms, no I/O) |
| `board/src/apps/` | Entry points: `dms_geo` (main), `dms_demo` (reference chain), `dms_probe` (model check), debug tools |
| `board/third_party/rknn/` | RKNN headers; the runtime is provided by the system |
| `configs/dms.conf` | Judgement thresholds; edit and restart, no rebuild |
| `models/` | Weights and source ONNX files required at runtime; see [`models/README.md`](models/README.md) |
| `src/` | Python prototypes and threshold experiments |
| `tools/` | Model conversion, streaming, viewer, diagnostics |
| `docs/` | Rule derivation, architecture, development log |

## Quick start

Requirements: OpenCV 4.5.4, librknnrt 2.5.0, gcc 11.

```bash
cd ~/dms
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
```

`board/` is self-contained — copy the directory to the board as is. It reads `models/` and `configs/`
from the repository; video and camera input are yours to supply.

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

Encoding is libx264 zerolatency, muxing in the same process, output is a square ROI with a 96 px status
bar. The board sends to `127.0.0.1:5000` by default; add the host address to watch from another machine:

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
| L1 / L2 / L3 | 2 / 3 / 5 s of continuous closure | Or PERCLOS 15% / 30% held for 5 / 3 s |
| Alarm hold | 6 / 8 / 10 s | Escalation is immediate, de-escalation waits out the hold |

Formulas, landmark indices and references are in [`docs/geometric_rules.md`](docs/geometric_rules.md).

## Performance (measured on the board)

| Item | Value |
|---|---|
| Face detection | 16.8–21.6 ms |
| 106 landmarks | 5.1–6.5 ms |
| Per frame | 22–28 ms (about 35–45 fps) |
| Capture rate | 640×480 YUYV 30 fps; 1280×720 MJPG about 26 fps |

Processing is faster than the camera, so the output rate follows the camera.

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
- [`board/docs/README.md`](board/docs/README.md) — board deployment and troubleshooting

## License

Code is released under the MIT License — see [`LICENSE`](LICENSE).

The `2d106det` weights come from InsightFace and are licensed for non-commercial research only. They are
included here solely so the experiments can be reproduced; commercial use requires a separate license from
the rights holder. No datasets or captured footage are included.

This is a research prototype. It has not been validated in a vehicle and must not be used for production
systems or safety-critical decisions.
