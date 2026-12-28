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

## Mathematical formulas

Every formula below is what the code computes, with the constants used in `server.py` and `index.html`. $I$ is an image, $(x, y, w, h)$ a face box, and $W \times H$ the frame size.

### 1. Frame preparation

The browser downscales each scan frame before upload (JPEG quality 0.65; enrollment frames are sent at full size, quality 0.95):

$$s_{\text{client}} = \min\left(1, \frac{480}{W}\right)$$

The server downscales again for detection and maps boxes back to full resolution:

$$s = \frac{280}{W}, \qquad x_{\text{full}} = x_{\text{rec}} \cdot \frac{W}{W_{\text{rec}}}$$

The box sent to the browser is normalized to $[0, 1]$: $\hat{x} = x / W_{\text{rec}}$, $\hat{y} = y / H_{\text{rec}}$, $\hat{w} = w / W_{\text{rec}}$, $\hat{h} = h / H_{\text{rec}}$.

### 2. Brightness (luma)

Grayscale conversion and the browser's brightness meter both use Rec. 601 luma. The browser averages it over a 16 × 16 thumbnail (256 pixels):

$$Y = 0.299R + 0.587G + 0.114B, \qquad \bar{Y} = \frac{1}{256}\sum_{i=1}^{256} Y_i$$

Low-light mode is used when $\bar{Y}_{\text{frame}} < 75$ on the server, or when the client sends `low_light`. In the browser, a manual scan starts the white-screen ring light when $\bar{Y} < 95$. It also starts after a failed scan when the face brightness is below 85, the frame brightness is below 120, or the server returns `ILLUMINATION_LOW`.

### 3. Illumination normalization (Retinex + CLAHE + gamma)

This works on the luma channel of YCrCb, so skin colour (Cr, Cb) is unchanged.

1. Estimate the lighting with a wide Gaussian blur and divide it out (single-scale Retinex):

$$Y' = Y + 1, \qquad L = G_\sigma * Y', \qquad \sigma = \max\left(15, \frac{w_{\text{face}}}{3}\right)$$

$$F = \frac{Y'}{L} \cdot \overline{Y'}$$

where $G_\sigma$ is a Gaussian kernel and $*$ is convolution.

2. Blend 30% of the original with 70% of the flattened image, clip to $[0, 255]$, then apply CLAHE (clip limit 2.0, 8 × 8 tiles):

$$Y'' = \operatorname{CLAHE}\big(\operatorname{clip}(0.3\,Y' + 0.7\,F,\ 0,\ 255)\big)$$

3. If the result is still dark, apply a gamma lift through a lookup table:

$$I_{\text{out}} = 255 \left(\frac{I}{255}\right)^{1/\gamma}, \qquad \gamma = \begin{cases} 2.0 & \text{if } \bar{I} < 40 \\ 1.5 & \text{if } 40 \le \bar{I} < 80 \\ \text{none} & \text{otherwise} \end{cases}$$

### 4. Geometry gates

$$w < 60\ \text{px} \Rightarrow \texttt{TOO\_FAR}, \qquad \max\left(\frac{w}{W}, \frac{h}{H}\right) > 0.65 \Rightarrow \texttt{TOO\_CLOSE}$$

### 5. Face quality

All three values are measured on the face box of the full-resolution frame.

**Brightness:** the mean gray level of the box, $\mu = \frac{1}{N}\sum Y_i$. It must satisfy $25 \le \mu \le 240$ (the lower limit is skipped in low-light mode).

**Sharpness:** the variance of the Laplacian on the crop resized to 112 × 112. OpenCV's default 3 × 3 Laplacian kernel is used:

$$\nabla^2 I = \begin{bmatrix} 0 & 1 & 0 \\ 1 & -4 & 1 \\ 0 & 1 & 0 \end{bmatrix} * I, \qquad B = \operatorname{Var}\left(\nabla^2 I\right) = \frac{1}{N}\sum_i \left(\nabla^2 I_i - \overline{\nabla^2 I}\right)^2$$

$B < 12$ is rejected as `BLUR`.

**Shadow imbalance:** the difference between the mean luma of the left and right halves. It is reported only and is not used as a gate:

$$\text{imbalance} = \frac{|\mu_L - \mu_R|}{\max(\mu_L + \mu_R,\ 1)}$$

### 6. Mask detection

This uses colour ratios on the lower face (rows 52–95%, columns 12–88% of the box). The upper face (rows 12–42%) is the skin reference. Each ratio is the fraction of pixels that meet a condition:

$$r_{\text{cond}} = \frac{1}{N}\sum_i \mathbb{1}[\text{cond}(p_i)]$$

| Ratio | Condition (OpenCV HSV: $H \in [0,179]$, $S, V \in [0,255]$) |
| --- | --- |
| blue | $85 \le H \le 135,\ S > 30$ |
| green | $35 \le H \le 85,\ S > 28$ |
| white | $V > 155,\ S < 45$ |
| black | $V < 55$ |
| grey | $S < 25,\ 50 \le V \le 160$ |
| skin (YCrCb) | $130 \le Cr \le 175,\ 75 \le Cb \le 130$ |
| lips (BGR) | $R - G > 18,\ R - B > 18$ |

These are the decision rules, checked in order:

| Result | Rule |
| --- | --- |
| surgical blue | $r_{\text{blue}} > 0.20$ |
| surgical green | $r_{\text{green}} > 0.20$ |
| KN95 white | $r_{\text{white}} > 0.35$ and $r_{\text{skin,low}} < 0.45$ |
| black cloth | $r_{\text{black}} > 0.35$ and $r_{\text{skin,low}} < 0.45$ |
| grey cloth | $r_{\text{grey}} > 0.40$ and $r_{\text{skin,low}} < 0.45$ and $r_{\text{lips}} < 0.02$ |
| generic mask | $r_{\text{skin,low}} < 0.35$ and $r_{\text{skin,up}} > 0.50$ and $r_{\text{lips}} < 0.02$ |

A hand over the mouth keeps a normal skin chrominance, so it fails these rules and is not counted as a mask.

### 7. Liveness (anti-spoofing)

FasNet returns a verdict and a confidence $s \in [0, 1]$. When a mask is detected, it analyzes only the top 55% of the face ($h_{\text{ocular}} = \max(20, 0.55h)$). Skin micro-texture is measured as the variance of the Laplacian on the raw face crop. Unlike the blur check, this crop is not resized.

$$T = \operatorname{Var}\left(\nabla^2 I_{\text{face}}\right)$$

If FasNet says "spoof" but is not confident and the texture looks like real skin, the frame is treated as live:

$$\text{spoof} \wedge s < 0.70 \wedge T \ge 8 \Rightarrow \text{live}$$

Otherwise a "spoof" verdict gives:

$$\text{result} = \begin{cases} \texttt{LIVENESS\_RETRY} & s < 0.70 \\ \texttt{SPOOF\_DETECTED} & s \ge 0.70 \end{cases}$$

The browser raises the red alarm only after 2 consecutive `SPOOF_DETECTED` frames.

### 8. Face embedding (ArcFace)

ArcFace maps an aligned 112 × 112 face to a 512-dimensional vector $\mathbf{e} \in \mathbb{R}^{512}$. The network was trained (not by this project) with the additive angular margin loss. This loss pulls a face's embedding toward its own identity's centre $\mathbf{W}_{y}$ by an extra angle $m$:

$$\mathcal{L} = -\log \frac{e^{\,s\cos(\theta_{y} + m)}}{e^{\,s\cos(\theta_{y} + m)} + \sum_{j \ne y} e^{\,s\cos\theta_j}}, \qquad \cos\theta_j = \frac{\mathbf{W}_j^\top \mathbf{e}}{\|\mathbf{W}_j\|\,\|\mathbf{e}\|}$$

Typical values are $s = 64$ and $m = 0.5$ rad. Because of this training, the angle between embeddings measures identity.

### 9. Matching and the identity decision

**Cosine distance** between the probe embedding $\mathbf{a}$ and a gallery embedding $\mathbf{b}$:

$$d(\mathbf{a}, \mathbf{b}) = 1 - \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\|\,\|\mathbf{b}\|} \in [0, 2]$$

**Per-person distance:** each person's closest image wins. Gallery faces narrower than 40 px are ignored.

$$d_p = \min_{\mathbf{b} \in \mathcal{G}_p} d(\mathbf{a}, \mathbf{b})$$

**Best match and margin**, with people sorted so that $d_{(1)} \le d_{(2)} \le \dots$ ($d_{(2)} = 2$ if only one person is enrolled):

$$m = d_{(2)} - d_{(1)}$$

**Decision:**

$$\text{accept} \iff d_{(1)} \le \tau \ \wedge\ m \ge m_{\min}, \qquad \tau = 0.58, \qquad m_{\min} = \begin{cases} 0.05 & \text{masked} \\ 0.10 & \text{otherwise} \end{cases}$$

If $d_{(1)} > \tau$ the face is Unknown. If the distance passes but the margin fails, the result is `AMBIGUOUS_OCCLUSION`.

**Displayed confidence:** a logistic curve centred on the threshold, so $d = \tau$ shows 50% and smaller distances approach 100%:

$$C(d) = \frac{100}{1 + e^{\,k(d - \tau)}}, \qquad k = 10$$

For example, $d = 0.07$ gives $C \approx 99.4\%$.

**Enrollment duplicate check:** a new photo is rejected if its best match has $d \le 0.58$ and belongs to a different name.

### 10. Gallery augmentation (`--train`)

| Variation | Formula |
| --- | --- |
| Rotation ±5° about the centre $(c_x, c_y)$ | $\begin{bmatrix} x' \\ y' \end{bmatrix} = \begin{bmatrix} \cos\theta & \sin\theta \\ -\sin\theta & \cos\theta \end{bmatrix} \begin{bmatrix} x - c_x \\ y - c_y \end{bmatrix} + \begin{bmatrix} c_x \\ c_y \end{bmatrix}$ (Lanczos interpolation, reflected border) |
| Gamma 1.3 and 1.7 | $I' = 255\,(I/255)^{1/\gamma}$ |
| Mirror flip | $I'(x, y) = I(W - 1 - x,\ y)$ |
| Sunglasses | $I' = 0.88\,O + 0.12\,I$ (tinted lens overlay $O$) |
| Beard | $I' = I\,(1 - \alpha M) + O\,\alpha M$, where $M$ is the beard mask blurred with a 15 × 15 Gaussian ($\sigma = 5$) and scaled to $[0, 1]$, and $\alpha \in \{0.45, 0.75\}$ |

Masks and eyeglasses are drawn as filled or outlined polygons and ellipses placed at fixed fractions of the detected face box (for example, a mask from $y + 0.44h$–$0.50h$ down to $y + 0.98h$).

### 11. Browser face tracker

**Video-to-screen mapping** for `object-fit` ($v_w \times v_h$ is the video size and $c_w \times c_h$ the displayed size):

$$s_x = s_y = \begin{cases} \max(c_w / v_w,\ c_h / v_h) & \text{cover} \\ \min(c_w / v_w,\ c_h / v_h) & \text{contain} \end{cases}, \qquad o_x = \frac{c_w - v_w s_x}{2}, \quad o_y = \frac{c_h - v_h s_y}{2}$$

$$x_{\text{screen}} = x\,s_x + o_x, \qquad y_{\text{screen}} = y\,s_y + o_y$$

**Box padding:** each side grows by 14%, so $x' = x - 0.14w$ and $w' = 1.28w$ (the same applies to $y$ and $h$).

**Frame-rate-independent smoothing** each animation frame, with $\Delta t$ in seconds (capped at 0.08 s):

$$\mathbf{b} \leftarrow \mathbf{b} + (\mathbf{b}_{\text{target}} - \mathbf{b})\left(1 - e^{-22\,\Delta t}\right)$$

$$\alpha \leftarrow \alpha + (\alpha_{\text{target}} - \alpha)\left(1 - e^{-r\,\Delta t}\right), \qquad r = \begin{cases} 16 & \text{fading in} \\ 3 & \text{fading out} \end{cases}$$

The box stays visible for 2.5 s after the last detection. The detection loop aims for about 30 FPS with a delay of $\max(16, \min(100, 33 - t_{\text{detect}}))$ ms between cycles. A server-provided box is used only if the local detector has found nothing for 800 ms. The scanner keeps showing a verified name for 4 s across brief failures.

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
