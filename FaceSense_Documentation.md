# FaceSense — Simple Visual Project Guide

**FaceSense** is a real-time face recognition and anti-spoofing web app. It looks through your webcam, confirms you are a real live person (not a photo or phone screen), and identifies who you are in under a second — even in dark rooms, uneven shadows, glasses, beards, or face masks.

---

## 1. Big Picture: How Everything Connects

Think of FaceSense as two halves working side by side:
- **Your Browser (The Eyes):** Shows the camera feed, draws a smooth glowing box around your face, and lights up the screen in the dark.
- **The Python Server (The Brain):** Checks image quality, spots fake photos/screens, and matches your face against saved profiles.

```mermaid
flowchart LR
    Cam["Webcam Feed"] --> Browser["Browser UI (HTML + script.js)"]
    Browser -->|"Smooth 60 FPS Box"| Tracker["face_box.js (MediaPipe BlazeFace)"]
    Browser -->|"POST /api/scan (every ~0.8-1.5s)"| Server["server.py (Python Backend)"]

    subgraph Ports["Three UI Designs Sharing One Brain"]
        P3000["Port 3000: Main Neobrutalist UI"]
        P7000["Port 7000: Classic Original UI"]
        P8000["Port 8000: Kiln Forest UI"]
    end

    Server --> Ports
    Server -->|"1. Find Face"| Det["MTCNN + OpenCV Fallback"]
    Server -->|"2. Check Real vs Fake"| Spoof["FasNet Anti-Spoof"]
    Server -->|"3. Match Face"| Rec["ArcFace ResNet-100"]
    Rec <-->|"Compare 512 Numbers"| DB["CASIA-Webface-Subset (6 Profiles, 132 Images)"]
```

---

## 2. Step-by-Step: What Happens During One Face Scan?

Every time your browser sends a webcam snapshot to `/api/scan`, the server runs a strict checklist from top to bottom. If a frame fails an early check (like being too blurry), it stops right away instead of wasting time.

```mermaid
flowchart TD
    A["Receive Webcam Frame"] --> B["Shrink Copy to 280px Wide for Fast Search"]
    B --> C{"Is Room Dark? (brightness < 75 or low_light)"}
    C -- Yes --> D["Brighten Image (Retinex + CLAHE + Gamma)"]
    C -- No --> E["Detect Face (MTCNN, fallback to OpenCV)"]
    D --> E

    E --> F{"Face Found?"}
    F -- No --> F1["Return: No Clear Face (OCCLUSION)"]
    F -- Yes --> G{"Size Check (60px to 65% of screen)"}

    G -- Too Small --> G1["Move Closer (TOO_FAR)"]
    G -- Too Big --> G2["Move Back (TOO_CLOSE)"]
    G -- Good Size --> H{"Quality Check on Face Crop"}

    H -- "Blur < 12.0" --> H1["Too Blurry (BLUR)"]
    H -- "Too Dark < 25" --> H2["Need More Light (ILLUMINATION_LOW)"]
    H -- Clear --> I["Check for Face Mask (HSV + Skin Color)"]

    I --> J["Run Anti-Spoof Check (FasNet + Skin Texture)"]
    J -- "Fake / Screen" --> J1["Block Access (SPOOF_DETECTED)"]
    J -- "Unsure" --> J2["Ask to Hold Still (LIVENESS_RETRY)"]
    J -- "Real Human" --> K["Compare Face with Database (ArcFace)"]

    K --> L{"Distance <= 0.58 and Clear Winner?"}
    L -- Yes --> M["MATCHED! Show Name & Confidence %"]
    L -- No --> N["Return: Unknown / Ambiguous"]
```

---

## 3. Why the Face Box Moves Smoothly Without Lag

If the browser waited for the Python server to send back a box every frame, the box would stutter and lag behind your head. Instead, FaceSense splits the job cleanly:

```mermaid
sequenceDiagram
    participant Cam as Webcam (30 FPS)
    participant Box as face_box.js (In Browser)
    participant UI as script.js (Dashboard)
    participant Py as server.py (AI Engine)

    Note over Cam,Box: Happens locally on your computer — super smooth!
    loop Every ~33ms (30 FPS)
        Cam->>Box: New video frame
        Box->>Box: MediaPipe BlazeFace finds face position
    end
    loop Every 16ms (60 FPS)
        Box->>Box: Smoothly glide glowing brackets to target
    end

    Note over UI,Py: Happens quietly in the background (~0.3-0.5s)
    UI->>Py: POST /api/scan (small 480px JPEG)
    Py-->>UI: Matched "Harshal" (99.4%) + Green Color
    UI->>Box: Turn box GREEN & show "Harshal (99.4%)"
```

- **Why it never freezes Chrome:** Face detection takes a short rest (`16ms–100ms`) between checks while the drawing loop glides smoothly at 60 FPS.
- **Persistent tracking (`holdMs: 2500ms`):** Even if you blink or turn slightly, the brackets stay locked for 2.5 seconds instead of flickering off.

---

## 4. Handling Difficult Real-World Conditions

### A. Low Light & Uneven Shadows (Half-Lit Face)

FaceSense fixes lighting in **two layers** — first in software, and then using your own monitor as a flash if the room is truly dark.

```mermaid
flowchart LR
    subgraph Soft["1. Software Fix (normalize_illumination)"]
        S1["Split Brightness (Y) from Color (Cr, Cb)"] --> S2["Estimate Shadow Map via Blur"]
        S2 --> S3["Divide Brightness by Shadow Map (Retinex Flattening)"]
        S3 --> S4["Boost Local Contrast (CLAHE 8x8 tiles)"]
        S4 --> S5{"Still Dark?"}
        S5 -- "< 40" --> G2["Apply Heavy Gamma 2.0"]
        S5 -- "< 80" --> G1["Apply Medium Gamma 1.5"]
    end

    subgraph Hard["2. Hardware Ring-Light (When Scan Pressed in Dark)"]
        H1["Sample Webcam Brightness (< 95)"] --> H2["Turn Entire Screen Pure White (#FFFFFF)"]
        H2 --> H3["Boost Laptop Backlight to 100% (Windows WMI)"]
        H3 --> H4["Scan Up to 5 Seconds Until Matched"]
        H4 --> H5["Restore Original Brightness & Hide White Screen"]
    end
```

> **Why convert to `YCrCb` first?** Changing brightness directly on RGB pixels makes skin look washed-out or weirdly tinted. Separating brightness (`Y`) lets FaceSense brighten dark shadows while keeping natural skin colors untouched.

---

### B. Blurry Faces

Instead of trying to "un-blur" smeared motion photos (which often invents fake facial details), FaceSense measures sharpness first and ignores bad frames:

1. Crops the face and shrinks it to a standard **`112 × 112`** square (so standing closer or farther doesn't skew the test).
2. Runs a **Laplacian Edge Filter**, which looks for crisp edges around the eyes, eyebrows, nose, and lips.
3. Calculates the **Variance** (how strong those edges are).
   - **Variance `< 12.0` (`BLUR_MIN`):** Frame is rejected immediately with `BLUR`.
   - **UI Stability (4-Second Grace Window):** If you were already verified a moment ago, moving slightly won't make your name flash to `Unknown` unless no face is seen for several seconds.

---

### C. Anti-Spoofing & Wearing a Mask

How does FaceSense block someone holding up a photo or phone video of you, **without** falsely blocking you when you wear a surgical or cloth mask?

```mermaid
flowchart TD
    Face["Detected Face (Full Resolution)"] --> MaskCheck{"Wearing a Mask? (HSV & Skin Color Check)"}

    MaskCheck -- "Yes (Blue/Green/White/Black/Grey Mask)" --> CropTop["Inspect ONLY Upper 55% (Eyes + Forehead)"]
    MaskCheck -- "No (Bare Face or Hand)" --> CropFull["Inspect Full Face Box"]

    CropTop --> Fas["Run FasNet Anti-Spoof Model"]
    CropFull --> Fas

    Fas --> RealCheck{"FasNet Says Real?"}
    RealCheck -- Yes --> Pass["Liveness PASSED -> Run ArcFace Match"]
    RealCheck -- No --> ConfCheck{"Spoof Score >= 0.70?"}

    ConfCheck -- "No (Weak / Unsure < 0.70)" --> TexCheck{"Real Skin Micro-Texture >= 8.0?"}
    TexCheck -- Yes --> Pass
    TexCheck -- No --> Retry["Ask User to Hold Still (LIVENESS_RETRY)"]

    ConfCheck -- "Yes (High Confidence >= 0.70)" --> Spoof["Block Frame (SPOOF_DETECTED)"]
```

- **Why keep full resolution for FasNet?** Resizing shrinks away tiny clues like phone pixel grids, screen moiré lines, and glossy paper glare.
- **2-Frame Frontend Consensus:** In live auto-scan mode, the UI waits for **2 back-to-back `SPOOF_DETECTED` results** before flashing the red security alarm, preventing one-frame camera glitches.

---

## 5. How Verification States Behave on Screen

The dashboard doesn't jump wildly between states on every single frame. Here is how the status badge updates smoothly:

```mermaid
stateDiagram-v2
    [*] --> AutoScanning
    AutoScanning --> Verified: "Face matched (dist <= 0.58)"
    Verified --> GraceHold: "Brief blur or retry (< 4 sec)"
    GraceHold --> Verified: "Matched again"
    GraceHold --> AutoScanning: "No face for > 5 sec"
    AutoScanning --> SpoofAlarm: "2 consecutive SPOOF_DETECTED frames"
    Verified --> SpoofAlarm: "2 consecutive SPOOF_DETECTED frames"
    SpoofAlarm --> AutoScanning: "Live human face returns"
```

---

## 6. Enrolling Profiles & Expanding the Dataset

When a user is added in [`admin.html`](admin.html) or enriched with [`train_gallery.py`](train_gallery.py), FaceSense prepares the profile so it still recognizes them with accessories or different lighting:

```mermaid
flowchart LR
    Base["1 Clear Enrollment Photo"] --> Gen["train_gallery.py Augmentations"]
    Gen --> A1["Head Tilt (+/- 5 deg)"]
    Gen --> A2["Lighting Shifts (Gamma 1.3 & 1.7)"]
    Gen --> A3["Mirror Flip (Left / Right)"]
    Gen --> A4["3 Glasses Styles (Black, Wire, Brown)"]
    Gen --> A5["Masks (Blue, KN95, Black, Grey, Green, Mask+Glasses)"]
    Gen --> A6["Sunglasses & Beard Variations"]

    A1 & A2 & A3 & A4 & A5 & A6 --> Cache["ArcFace Indexes All 512-D Vectors (.pkl cache)"]
```

**Current Dataset (`CASIA-Webface-Subset`):** 6 enrolled identities across 132 images (`Harshal`: 54, `Colin_Powell`: 18, `George_W_Bush`: 18, `Messi`: 14, `Ronaldo`: 14, `Sudarshan`: 14).

---

## 7. Quick Guide to Project Files

| File | Simple Role |
| :--- | :--- |
| **`server.py`** | The Python backend server running ports `3000`, `7000`, and `8000` with MTCNN, ArcFace, FasNet, image cleanup, and Windows brightness control. |
| **`index.html` & `styles.css`** | The main Neobrutalist user scanner page and its styling (including the white screen-flash overlay). |
| **`script.js`** | Runs the webcam, auto-scan loop, 5-second low-light white flash, 4-second identity hold, and Excel/CSV log export. |
| **`face_box.js`** | Draws the smooth 60 FPS face tracking brackets in the browser using MediaPipe BlazeFace. |
| **`admin.html`** | Admin portal to enroll new people via webcam, view saved profiles, and export audit logs. |
| **`train_gallery.py`** | Generates mask, glasses, beard, rotation, and lighting variations for saved profiles and rebuilds the ArcFace cache. |
| **`test_suite.py`** | Automated benchmark script testing identity match, spoof blocking, occlusion (glasses/mask/beard), latency, and stress load. |
| **`start_server.bat`** | Auto-restarting Windows launcher so the server stays running until manually closed. |
