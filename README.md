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

Every formula below is what the code computes, with the constants used in `server.py` and `index.html`. Each one has a **Purpose** line saying why it is used and a **Where** list explaining every symbol.

Symbols used throughout:

- $I$: an image (a grid of pixel values from 0 = black to 255 = white).
- $W, H$: the frame's width and height in pixels.
- $(x, y, w, h)$: a face box, where $(x, y)$ is its top-left corner and $w, h$ are its width and height in pixels.
- A bar over a symbol (for example $\bar{Y}$) means the average of that quantity over all pixels.

### 1. Frame preparation

**Purpose:** smaller images upload and process faster. The face only needs to be large enough for detection, so frames are shrunk before recognition.

The browser shrinks each scan frame before uploading it:

$$s_{\text{client}} = \min\left(1, \frac{480}{W}\right)$$

Where:

- $s_{\text{client}}$: the scale factor applied in the browser. The frame becomes $W s_{\text{client}}$ pixels wide.
- $480$: the maximum upload width in pixels.
- $\min(1, \cdot)$: ensures the factor never goes above 1, so small frames are never enlarged.

Scan frames are sent as JPEG at quality 0.65 (small and fast). Enrollment photos are sent at full size and quality 0.95, because they become the reference images.

The server shrinks the frame again for face detection, then converts box coordinates back to the full-size frame:

$$s = \frac{280}{W}, \qquad x_{\text{full}} = x_{\text{rec}} \cdot \frac{W}{W_{\text{rec}}}$$

Where:

- $s$: the server's scale factor. 280 px wide is enough for MTCNN to find a face in about 0.25 s on a CPU.
- $W_{\text{rec}}$: the width of the shrunken "recognition" frame (280).
- $x_{\text{rec}}$: a coordinate measured on the shrunken frame.
- $x_{\text{full}}$: the same coordinate on the full-size frame. Quality and liveness checks need full detail, so they run there.

The box sent back to the browser is normalized to the range 0–1:

$$\hat{x} = \frac{x}{W_{\text{rec}}}, \quad \hat{y} = \frac{y}{H_{\text{rec}}}, \quad \hat{w} = \frac{w}{W_{\text{rec}}}, \quad \hat{h} = \frac{h}{H_{\text{rec}}}$$

Where:

- $\hat{x}, \hat{y}, \hat{w}, \hat{h}$: the box as fractions of the frame size. The browser multiplies these by its own video size, so the box lines up at any display resolution.
- $H_{\text{rec}}$: the height of the shrunken frame.

### 2. Brightness (luma)

**Purpose:** decide whether the scene is too dark, and when to switch on the white-screen "ring light".

$$Y = 0.299R + 0.587G + 0.114B, \qquad \bar{Y} = \frac{1}{256}\sum_{i=1}^{256} Y_i$$

Where:

- $R, G, B$: a pixel's red, green and blue values (0–255).
- $0.299, 0.587, 0.114$: the Rec. 601 weights. Human eyes are most sensitive to green and least to blue, so these weights match perceived brightness.
- $Y$: the pixel's perceived brightness (luma), 0–255.
- $\bar{Y}$: the average brightness of the frame. The browser computes it on a tiny 16 × 16 copy of the frame, which is 256 pixels.
- $Y_i$: the luma of pixel $i$.
- $\sum_{i=1}^{256}$: add up over all 256 pixels.

Thresholds:

- Server: low-light mode is used if the frame's average brightness is below 75, or if the browser sends `low_light`.
- Browser, manual scan: the ring light starts if $\bar{Y} < 95$.
- Browser, after a failed scan: the ring light starts if the face brightness is below 85, the frame brightness is below 120, or the server returns `ILLUMINATION_LOW`.

### 3. Illumination normalization (Retinex + CLAHE + gamma)

**Purpose:** make dark or unevenly lit faces (for example, half the face in shadow) look evenly lit, so ArcFace sees similar features in any lighting. It works only on brightness, so skin colour is not changed.

The image is converted to YCrCb, which separates brightness from colour:

- $Y$: brightness.
- $Cr, Cb$: colour (red difference and blue difference).

Only $Y$ is changed.

**Step 1: remove the lighting pattern (single-scale Retinex).** An image can be thought of as reflectance (the face itself) multiplied by illumination (the light falling on it). A heavy blur keeps only the slowly changing illumination. Dividing by it leaves mostly the face.

$$Y' = Y + 1, \qquad L = G_\sigma * Y', \qquad \sigma = \max\left(15, \frac{w_{\text{face}}}{3}\right)$$

$$F = \frac{Y'}{L} \cdot \overline{Y'}$$

Where:

- $Y'$: brightness plus 1, so later division never divides by zero.
- $G_\sigma$: a Gaussian (bell-shaped) blur kernel with spread $\sigma$.
- $*$: convolution, which slides the kernel over the image to compute a weighted average around each pixel.
- $L$: the estimated illumination map (where the light and shadows are).
- $\sigma$: the blur radius in pixels. It is at least 15, or one third of the face width, so the blur is wider than facial features and removes only lighting.
- $w_{\text{face}}$: the face width in pixels.
- $F$: the flattened image with the shading divided out.
- $\overline{Y'}$: the average of $Y'$. Multiplying by it restores the overall brightness level after the division.

**Step 2: blend and boost local contrast.**

$$Y'' = \mathrm{CLAHE}\big(\mathrm{clip}(0.3\,Y' + 0.7\,F,\ 0,\ 255)\big)$$

Where:

- $0.3\,Y' + 0.7\,F$: 30% of the original mixed with 70% of the flattened image. Pure Retinex can look unnatural, so some of the original is kept.
- $\mathrm{clip}(\cdot, 0, 255)$: limits values to the valid pixel range.
- $\mathrm{CLAHE}$: Contrast Limited Adaptive Histogram Equalization. It splits the image into 8 × 8 tiles and stretches the contrast in each one. The clip limit of 2.0 stops it from amplifying noise.
- $Y''$: the final corrected brightness.

**Step 3: gamma lift if still dark.**

$$I_{\text{out}} = 255 \left(\frac{I}{255}\right)^{1/\gamma}, \qquad \gamma = \begin{cases} 2.0 & \text{if } \bar{I} < 40 \\ 1.5 & \text{if } 40 \le \bar{I} < 80 \\ \text{none} & \text{otherwise} \end{cases}$$

Where:

- $I$: the input pixel value; $I_{\text{out}}$: the output pixel value.
- $I / 255$: scales the pixel to the range 0–1.
- $\gamma$ (gamma): the strength. Raising to the power $1/\gamma$ with $\gamma > 1$ brightens dark tones a lot and bright tones only slightly, so detail appears in shadows without washing out highlights.
- $\bar{I}$: the image's average brightness. A very dark image (below 40) gets the strong lift of 2.0, and a dim one (below 80) gets 1.5.

The formula is precomputed for all 256 possible values into a lookup table, so applying it is fast.

### 4. Geometry gates

**Purpose:** reject faces that are too small to recognize reliably, or so close that the face is cut off or distorted.

$$w < 60\ \text{px}, \qquad \max\left(\frac{w}{W}, \frac{h}{H}\right) > 0.65$$

A face that meets the first condition is rejected as `TOO_FAR`, and one that meets the second as `TOO_CLOSE`.

Where:

- $w, h$: the face box width and height on the full-size frame.
- $60$ px: the minimum face width. Smaller faces have too little detail for ArcFace.
- $w / W$ and $h / H$: the fraction of the frame width and height the face fills.
- $0.65$: the maximum fraction. If either side fills more than 65% of the frame, the face is too close.

### 5. Face quality

**Purpose:** reject frames that are too dark, overexposed or blurry before spending time on liveness and matching. All three values are measured on the face box of the full-resolution frame.

**Brightness**

$$\mu = \frac{1}{N}\sum_{i=1}^{N} Y_i, \qquad 25 \le \mu \le 240$$

Where:

- $\mu$ (mu): the average brightness of the face.
- $N$: the number of pixels in the face box.
- $Y_i$: the brightness of pixel $i$.
- $25$ and $240$: the allowed range. Below 25 is too dark (`ILLUMINATION_LOW`, skipped in low-light mode because the image was already corrected). Above 240 is overexposed (`ILLUMINATION_HIGH`).

**Sharpness (blur detection)**

$$\nabla^2 I = \begin{bmatrix} 0 & 1 & 0 \\ 1 & -4 & 1 \\ 0 & 1 & 0 \end{bmatrix} * I, \qquad B = \mathrm{Var}\left(\nabla^2 I\right) = \frac{1}{N}\sum_{i=1}^{N} \left(\nabla^2 I_i - \overline{\nabla^2 I}\right)^2$$

Where:

- $\nabla^2 I$: the Laplacian, an edge detector. For each pixel, it adds the four neighbours and subtracts 4 times the pixel itself. The result is near 0 in smooth areas and large at sharp edges.
- The 3 × 3 matrix: the Laplacian kernel used by OpenCV.
- $\mathrm{Var}$: variance, the average squared distance from the mean (how spread out the values are).
- $\overline{\nabla^2 I}$: the average Laplacian value.
- $B$: the sharpness score. A sharp face has many strong edges (high variance), and a blurry face has weak edges (low variance).

The face crop is first resized to 112 × 112 so that near and far faces are scored on the same scale. $B < 12$ is rejected as `BLUR`.

**Shadow imbalance** (reported only, not used to reject):

$$\text{imbalance} = \frac{|\mu_L - \mu_R|}{\max(\mu_L + \mu_R,\ 1)}$$

Where:

- $\mu_L, \mu_R$: the average brightness of the left and right halves of the face.
- $|\cdot|$: absolute value (the size of the difference, ignoring sign).
- $\max(\cdot, 1)$: prevents division by zero on a black image.

The result is 0 for even lighting and approaches 1 when one side is completely dark.

### 6. Mask detection

**Purpose:** detect a face mask, so liveness can check only the uncovered eyes and forehead and matching can use a looser margin. Masks have distinctive colours that skin does not.

Two regions of the face box are compared:

- Lower face: rows 52–95% and columns 12–88% of the box, where a mask sits.
- Upper face: rows 12–42%, the forehead and eyes, used as the skin reference.

Each test counts the fraction of pixels that meet a colour condition:

$$r_{\text{cond}} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{1}[\text{cond}(p_i)]$$

Where:

- $r_{\text{cond}}$: the ratio (0–1) of pixels meeting the condition.
- $p_i$: pixel $i$ of the region.
- $\mathbb{1}[\cdot]$: the indicator function, which is 1 if the condition is true and 0 if false.
- $N$: the number of pixels in the region.

The colour conditions use these colour spaces:

- HSV (OpenCV scale):
  - $H$: hue, the colour angle, from 0 to 179.
  - $S$: saturation, how vivid the colour is, from 0 to 255.
  - $V$: value, how bright it is, from 0 to 255.
- YCrCb: $Cr$ and $Cb$ are the red and blue colour differences. Human skin of every tone falls in a narrow band of $Cr, Cb$.

| Ratio | Condition | Detects |
| --- | --- | --- |
| blue | $85 \le H \le 135,\ S > 30$ | Blue surgical masks |
| green | $35 \le H \le 85,\ S > 28$ | Green or teal surgical masks |
| white | $V > 155,\ S < 45$ | White KN95 / N95 masks (bright and colourless) |
| black | $V < 55$ | Black cloth masks |
| grey | $S < 25,\ 50 \le V \le 160$ | Grey cloth masks (colourless, mid brightness) |
| skin (YCrCb) | $130 \le Cr \le 175,\ 75 \le Cb \le 130$ | Skin |
| lips (BGR) | $R - G > 18,\ R - B > 18$ | Red lips, which show the mouth is uncovered |

These are the decision rules, checked in order. $r_{\text{skin,low}}$ is the skin ratio of the lower face and $r_{\text{skin,up}}$ the skin ratio of the upper face.

| Result | Rule |
| --- | --- |
| surgical blue | $r_{\text{blue}} > 0.20$ |
| surgical green | $r_{\text{green}} > 0.20$ |
| KN95 white | $r_{\text{white}} > 0.35$ and $r_{\text{skin,low}} < 0.45$ |
| black cloth | $r_{\text{black}} > 0.35$ and $r_{\text{skin,low}} < 0.45$ |
| grey cloth | $r_{\text{grey}} > 0.40$ and $r_{\text{skin,low}} < 0.45$ and $r_{\text{lips}} < 0.02$ |
| generic mask | $r_{\text{skin,low}} < 0.35$ and $r_{\text{skin,up}} > 0.50$ and $r_{\text{lips}} < 0.02$ |

The skin checks stop false alarms: white, black and grey also appear on uncovered faces (highlights, beards, shadows), so those colours count only when the lower face has little skin. The generic rule says that if the forehead is skin but the mouth area is not, something covers the mouth. A hand over the mouth has normal skin colour, so it is not counted as a mask.

### 7. Liveness (anti-spoofing)

**Purpose:** reject presentation attacks, such as a printed photo or a face shown on a phone screen, so only a real person in front of the camera is accepted.

FasNet (a neural network trained on real and fake faces) returns a verdict, real or spoof, and a confidence $s$. When a mask is detected, FasNet looks only at the top part of the face:

$$h_{\text{ocular}} = \max(20,\ 0.55h)$$

Where:

- $h_{\text{ocular}}$: the height of the eye and forehead region, which is the top 55% of the face and at least 20 px. Mask fabric can look "fake" to FasNet, so it is left out.
- $h$: the face height.

Skin micro-texture is measured on the raw face crop (not resized):

$$T = \mathrm{Var}\left(\nabla^2 I_{\text{face}}\right)$$

Where:

- $T$: the texture score, the same Laplacian variance as the blur check (section 5). Real skin has fine pores and detail, while a screen or print smooths it out.
- $I_{\text{face}}$: the grayscale face crop.

If FasNet says "spoof" but is unsure, and the texture looks like real skin, the frame is treated as live:

$$\text{spoof} \wedge s < 0.70 \wedge T \ge 8 \Rightarrow \text{live}$$

Where:

- $s$: FasNet's confidence in its verdict, from 0 to 1.
- $0.70$: the minimum confidence for FasNet's verdict to be trusted (`SPOOF_CONFIDENCE_MIN`).
- $8$: the minimum texture score for real skin.
- $\wedge$: logical AND (all conditions must be true).

This prevents real people from being rejected because of poor room lighting or head movement. Otherwise a "spoof" verdict gives:

- $s < 0.70$: `LIVENESS_RETRY`
- $s \ge 0.70$: `SPOOF_DETECTED`

An unsure spoof verdict asks the person to hold still and try again. A confident one is reported as an attack. The browser raises the red alarm only after 2 `SPOOF_DETECTED` frames in a row, so a single bad frame cannot trigger it.

### 8. Face embedding (ArcFace)

**Purpose:** turn a face into a list of numbers (an embedding) so faces can be compared with simple maths. Photos of the same person give embeddings that point in nearly the same direction.

ArcFace takes an aligned 112 × 112 face and outputs $\mathbf{e} \in \mathbb{R}^{512}$, a vector of 512 numbers. The model was trained by its authors, not by this project, using the additive angular margin loss:

$$\mathcal{L} = -\log \frac{e^{\,s\cos(\theta_{y} + m)}}{e^{\,s\cos(\theta_{y} + m)} + \sum_{j \ne y} e^{\,s\cos\theta_j}}, \qquad \cos\theta_j = \frac{\mathbf{W}_j^\top \mathbf{e}}{\|\mathbf{W}_j\|\,\|\mathbf{e}\|}$$

Where:

- $\mathcal{L}$: the loss, which training tries to make as small as possible.
- $\mathbf{e}$: the embedding of a training face.
- $y$: the correct identity of that face; $j$: any identity.
- $\mathbf{W}_j$: a learned "centre" direction for identity $j$.
- $\mathbf{W}_j^\top \mathbf{e}$: the dot product (multiply matching entries and add them up).
- $\|\cdot\|$: the length of a vector.
- $\theta_j$: the angle between the embedding and identity $j$'s centre. A smaller angle means more similar.
- $m$: the angular margin, typically 0.5 radians (about 29°). Training must place a face closer to its own centre by this extra angle, which spreads different people far apart.
- $s$: a scale factor, typically 64, that sharpens the probabilities.
- $e^{(\cdot)}$: the exponential function. The fraction is the softmax probability of the correct identity, and $-\log$ penalizes low probabilities.

Because of this training, the angle between two embeddings measures how alike two faces are, which is what the next section uses.

### 9. Matching and the identity decision

**Purpose:** find the closest enrolled person, and accept them only if they are both close enough and clearly closer than anyone else.

**Cosine distance** between the camera face and one gallery image:

$$d(\mathbf{a}, \mathbf{b}) = 1 - \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\|\,\|\mathbf{b}\|}$$

Where:

- $\mathbf{a}$: the embedding of the face from the camera (the probe).
- $\mathbf{b}$: the embedding of one gallery image.
- $\mathbf{a} \cdot \mathbf{b}$: the dot product.
- $\|\mathbf{a}\|\,\|\mathbf{b}\|$: the product of the vector lengths. Dividing by it gives the cosine of the angle between them.
- $d$: the distance, from 0 to 2. 0 means the same direction (the same face), and larger means more different.

**Per-person distance:** each person has many gallery images (the original plus augmented versions), and the closest one counts:

$$d_p = \min_{\mathbf{b} \in \mathcal{G}_p} d(\mathbf{a}, \mathbf{b})$$

Where:

- $d_p$: person $p$'s distance to the probe.
- $\mathcal{G}_p$: the set of embeddings of person $p$'s gallery images.
- $\min$: the smallest value.

If the probe wears a mask, the masked augmented image is usually the closest. Gallery faces narrower than 40 px are ignored as likely false detections.

**Best match and margin:**

$$m = d_{(2)} - d_{(1)}$$

Where:

- $d_{(1)}$: the distance of the closest person (the best candidate).
- $d_{(2)}$: the distance of the second-closest person (the runner-up). It is set to 2 if only one person is enrolled.
- $m$: the margin, which shows how clearly the best candidate wins.

**Decision:**

$$\text{accept} \iff d_{(1)} \le \tau \ \wedge\ m \ge m_{\min}, \qquad \tau = 0.58, \qquad m_{\min} = \begin{cases} 0.05 & \text{masked} \\ 0.10 & \text{otherwise} \end{cases}$$

Where:

- $\iff$: "if and only if".
- $\tau$ (tau): the match threshold (`MATCH_THRESHOLD`). If the best person is farther than 0.58, the face is Unknown, which stops strangers from being matched to the nearest enrolled person.
- $m_{\min}$: the minimum margin (`MIN_MARGIN`). If two people are almost equally close, the system cannot be sure which one it is and returns `AMBIGUOUS_OCCLUSION`.
- With a mask, half the face is hidden and all distances get closer together, so a smaller margin of 0.05 is allowed.

**Displayed confidence:**

$$C(d) = \frac{100}{1 + e^{\,k(d - \tau)}}$$

Where:

- $C$: the confidence shown in the UI, from 0 to 100%.
- $d$: the best candidate's distance $d_{(1)}$.
- $\tau = 0.58$: the threshold. At $d = \tau$ the exponent is 0, so $C = 100 / 2 = 50\%$.
- $k = 10$: the steepness (`CONFIDENCE_STEEPNESS`), which controls how fast confidence rises as the distance shrinks.

This is a logistic (S-shaped) curve. Smaller distances approach 100%, and larger ones approach 0%. For example, $d = 0.07$ gives $C = 100 / (1 + e^{-5.1}) \approx 99.4\%$. It is a display score, not a statistical probability.

**Enrollment duplicate check:** a new photo is rejected if its best match has $d \le 0.58$ and belongs to a different name. This stops one face from being enrolled under two names.

### 10. Gallery augmentation (`--train`)

**Purpose:** create extra gallery images of each person (tilted, darker, brighter, mirrored, with glasses, masks or a beard). The camera face is then more likely to be close to at least one of them, which improves recognition with accessories and changing conditions.

| Variation | Formula | Terms |
| --- | --- | --- |
| Rotation by ±5° | See the matrix below the table | Simulates a slight head tilt |
| Gamma 1.3 and 1.7 | $I' = 255\,(I/255)^{1/\gamma}$ | Same as section 3; simulates brighter room lighting |
| Mirror flip | $I'(x, y) = I(W - 1 - x,\ y)$ | Each pixel moves to the opposite side; faces are nearly symmetric, so this is a realistic new view |
| Sunglasses | $I' = 0.88\,O + 0.12\,I$ | $O$: image with dark lenses drawn on; 88% lens and 12% original lets a little of the eyes show through |
| Beard | $I' = I\,(1 - \alpha M) + O\,\alpha M$ | $O$: image with a dark beard shape; $M$: beard mask from 0 to 1, blurred with a 15 × 15 Gaussian ($\sigma = 5$) so the edge fades softly; $\alpha$: density (0.45 stubble, 0.75 full beard) |

**Rotation:**

$$\begin{bmatrix} x' \\ y' \end{bmatrix} = \begin{bmatrix} \cos\theta & \sin\theta \\ -\sin\theta & \cos\theta \end{bmatrix} \begin{bmatrix} x - c_x \\ y - c_y \end{bmatrix} + \begin{bmatrix} c_x \\ c_y \end{bmatrix}$$

Where:

- $(x, y)$: a pixel's original position; $(x', y')$: its new position.
- $\theta$: the rotation angle, −5° or +5°.
- $(c_x, c_y)$: the image centre, which the image rotates around.
- Lanczos interpolation keeps the result sharp, and empty corners are filled by mirroring the edge.

Masks and eyeglasses are drawn as polygons and ellipses at fixed fractions of the detected face box. For example, a mask runs from $y + 0.44h$ (or up to $0.50h$) down to $y + 0.98h$.

### 11. Browser face tracker

**Purpose:** draw a smooth face box over the video at 60 FPS, independently of the slower server recognition.

**Video-to-screen mapping**

The video's pixel size differs from its size on screen, so detected boxes must be converted:

$$s_x = s_y = \begin{cases} \max(c_w / v_w,\ c_h / v_h) & \text{cover} \\ \min(c_w / v_w,\ c_h / v_h) & \text{contain} \end{cases}, \qquad o_x = \frac{c_w - v_w s_x}{2}, \quad o_y = \frac{c_h - v_h s_y}{2}$$

$$x_{\text{screen}} = x\,s_x + o_x, \qquad y_{\text{screen}} = y\,s_y + o_y$$

Where:

- $v_w, v_h$: the video's native size in pixels.
- $c_w, c_h$: its displayed size on the page.
- $s_x, s_y$: the scale from video to screen pixels.
  - "cover" fills the frame and crops the overflow, so it uses the larger scale.
  - "contain" fits the whole video and leaves bars, so it uses the smaller scale.
- $o_x, o_y$: the offsets that centre the scaled video (the cropped part, or the bars).
- $x_{\text{screen}}, y_{\text{screen}}$: where a video pixel appears on screen.

**Box padding**

$$x' = x - 0.14w, \qquad w' = w + 2(0.14w) = 1.28w$$

The same applies to $y$ and $h$. Detectors return a tight box around the facial features, and the extra 14% on each side frames the whole head.

**Smoothing**

This runs every animation frame:

$$\mathbf{b} \leftarrow \mathbf{b} + (\mathbf{b}_{\text{target}} - \mathbf{b})\left(1 - e^{-22\,\Delta t}\right)$$

$$\alpha \leftarrow \alpha + (\alpha_{\text{target}} - \alpha)\left(1 - e^{-r\,\Delta t}\right), \qquad r = \begin{cases} 16 & \text{fading in} \\ 3 & \text{fading out} \end{cases}$$

Where:

- $\mathbf{b}$: the box currently drawn, $(x, y, w, h)$.
- $\mathbf{b}_{\text{target}}$: the latest detected box.
- $\leftarrow$: "is updated to".
- $\Delta t$: the time since the previous frame in seconds, capped at 0.08 s so a pause doesn't make the box jump.
- $22$: the smoothing rate. Higher values follow the face faster, and lower values move more smoothly.
- $1 - e^{-\text{rate}\,\Delta t}$: the fraction of the remaining gap to close this frame. Because it depends on $\Delta t$, the motion looks the same at 30, 60 or 144 FPS.
- $\alpha$: the box's opacity, from 0 (invisible) to 1 (fully visible).
- $\alpha_{\text{target}}$: 1 while a face is seen, otherwise 0.
- $r$: the fade rate. It is fast when a face appears and slow when it disappears, so brief misses don't make the box flicker.

**Timing rules**

- The box stays visible for 2.5 s after the last detection.
- The detection loop aims for about 30 FPS. Between cycles it waits $\max(16, \min(100, 33 - t_{\text{detect}}))$ ms, where $t_{\text{detect}}$ is how long the last detection took. The 16 ms minimum keeps the page responsive.
- A box from the server is used only if the in-browser detector has found nothing for 800 ms.
- The scanner keeps showing a verified name for 4 s across brief failures (blinks, blur), so the result doesn't flicker to "Unknown".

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
