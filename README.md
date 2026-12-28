# FaceSense

Real-time face recognition with anti-spoofing, running in the browser against a local Python backend. The webcam feed is checked for image quality and liveness (to reject photos and phone screens) and then matched against an enrolled face gallery. It handles low light, uneven shadows, glasses, beards and face masks.

## How it works

The system has two halves:

- **Browser (`index.html`)**: shows the camera and draws a 60 FPS face-tracking box locally with MediaPipe BlazeFace. Every ~0.8–1.5 s it sends a JPEG frame to the server.
- **Server (`server.py`)**: detects the face, checks quality and liveness, and identifies the person with DeepFace (ArcFace embeddings, MTCNN detector, FasNet anti-spoofing).

Because tracking runs in the browser and recognition runs on the server, the box stays smooth while recognition happens in the background.

### Scan pipeline (`POST /api/scan`)

1. **Downscale** the frame to 280 px wide for fast detection.
2. **Low-light fix**: if the frame is dark (mean < 75, or the client sends `low_light`), the server applies Retinex-style shading correction on the Y channel (YCrCb), then CLAHE, then gamma 1.5 or 2.0.
3. **Detect and match** with `DeepFace.find` (ArcFace + MTCNN, falling back to OpenCV's detector).
4. **Geometry gate**: rejects a face narrower than 60 px (`TOO_FAR`) or larger than 65% of the frame (`TOO_CLOSE`).
5. **Quality gate** on the face crop: brightness 25–240 (`ILLUMINATION_LOW` / `ILLUMINATION_HIGH`), and Laplacian variance ≥ 12 on a 112×112 crop (`BLUR`).
6. **Mask detection**: HSV colour ratios plus YCrCb skin chrominance on the lower face (blue, green, white/KN95, black and grey masks). A hand over the mouth is not counted as a mask.
7. **Liveness**: FasNet runs on the full-resolution face, or on only the upper 55% when a mask is worn. A weak spoof score (< 0.70) combined with real skin micro-texture (Laplacian ≥ 8) counts as live. Otherwise the result is `LIVENESS_RETRY` (score < 0.70) or `SPOOF_DETECTED`. The check fails closed if the model errors (`LIVENESS_ERROR`).
8. **Identity decision**: takes each person's closest distance across all of their gallery images. It accepts when cosine distance ≤ 0.58 **and** the margin to the runner-up is ≥ 0.10 (0.05 when masked). If the margin is too small the result is `AMBIGUOUS_OCCLUSION`. Confidence is a logistic mapping of distance.

### Frontend behaviour

- Auto-scan loop with a 4-second identity hold, so brief blur or blinks don't flip the result to "Unknown".
- The red spoof alarm only fires after **2 consecutive** `SPOOF_DETECTED` frames.
- **Screen ring-light**: when scanning in the dark, the page turns fully white and the server raises the laptop backlight to 100% through Windows WMI (`/api/brightness`). It scans for up to 5 s and then restores the original brightness.
- Scan logs can be exported to Excel/CSV.

## Project structure

| File | Purpose |
| --- | --- |
| `server.py` | HTTP server and API, recognition and liveness pipeline, brightness control, gallery training (`--train`), and the auto-restarting launcher |
| `index.html` | The whole web UI (markup, styles, face-tracking overlay and logic). Scanner view at `/`, admin view at `/#admin` for enrolling people, listing profiles and exporting logs |
| `CASIA-Webface-Subset/` | Face gallery, one folder per person (git-ignored, stays local) |

## Setup

Requires Python 3.10+ and a webcam. Brightness control works on Windows laptops only; everything else is cross-platform.

```bash
python -m venv venv
venv\Scripts\activate          # Windows  (source venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
```

DeepFace downloads the ArcFace, MTCNN and FasNet weights on first run.

## Usage

```bash
python server.py
```

This starts a small supervisor that runs the server with the project's `venv` (if present) and restarts it automatically if it crashes. You can also double-click `server.py` on Windows. The server warms up the models, opens http://127.0.0.1:3000 and keeps running until you press Ctrl+C.

Use `python server.py --serve` to run the server directly without auto-restart. If port 3000 is already taken (another copy is still running), the server prints an error and exits instead of starting a second copy.

- Scanner: http://127.0.0.1:3000/
- Admin / enrollment: http://127.0.0.1:3000/#admin (or `/admin`, which redirects there)

### Enrolling and training

Enroll a person from the admin page. The server saves their photo to `CASIA-Webface-Subset/<Name>/` and refuses a face that already belongs to a different name. To make a profile robust to accessories, lighting and pose, generate augmented images and rebuild the ArcFace index:

```bash
python server.py --train          # all profiles
python server.py --train Alice    # one profile
```

Each base image gets ±5° rotations, gamma 1.3 and 1.7, a mirror flip, three eyeglass styles, nine mask variants, two mask-plus-glasses combinations, sunglasses, and two beard densities. Cached `.pkl` embeddings are deleted and rebuilt.

## API

| Method | Path | Body / Response |
| --- | --- | --- |
| `POST` | `/api/scan` | `{image: dataURL, low_light?: bool}` → `matched`, `person_name`, `confidence`, `distance`, `box`, `quality`, `liveness`, `reason_code`, `latency` |
| `POST` | `/api/register` | `{name, group?, image}` → enrolls a face |
| `POST` | `/api/brightness` | `{action: "max" \| "restore"}` |
| `GET` | `/api/profiles` | List of enrolled names |
| `GET` | `/api/status` | Profile count, model and detector |

## Tuning

The thresholds are constants at the top of `server.py`: `MATCH_THRESHOLD`, `MIN_MARGIN`, `SPOOF_CONFIDENCE_MIN`, `BLUR_MIN`, `MIN_FACE_PX`, `MAX_FACE_FRAC`, `FACE_MEAN_MIN/MAX` and `SCAN_WIDTH`.
