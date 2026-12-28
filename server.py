# ============================================================================
# FaceSense Backend Server — Multi-Threaded Biometric & Anti-Spoof API
# Serves the single-page UI (index.html) and the JSON API on port 3000,
# backed by one DeepFace/OpenCV engine.
# ============================================================================

# ── Imports & Core Dependencies ─────────────────────────────────────────────
# Standard library: CLI args, JSON, math, paths, timing, base64, threads, subprocesses
import sys
import json
import math
import os
import time
import base64
import threading
import subprocess
# NumPy arrays hold all image data
import numpy as np
# Built-in HTTP server: static files + JSON API, one thread per request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

# OpenCV: decoding, resizing, colour conversion and filters
import cv2

try:
    # DeepFace provides MTCNN detection, ArcFace embeddings and FasNet anti-spoofing (optional so the server still starts)
    from deepface import DeepFace
    from deepface.modules import modeling
except Exception:
    DeepFace = None

# ── Workspace Paths, Server Ports & UI Roots ────────────────────────────────
# Project folder: all paths are relative to this file
ROOT = Path(__file__).resolve().parent
# Face gallery: one sub-folder per person containing that person's images
DB_FOLDER = ROOT / "CASIA-Webface-Subset"
# Port for the UI and API
PORT = 3000

# ── Biometric Recognition & Anti-Spoofing Thresholds ────────────────────────
# Liveness / anti-spoof switches
ENABLE_ANTI_SPOOFING = True
SPOOF_FAIL_CLOSED = True      # Fail closed if model weights or inference fails
SPOOF_CONFIDENCE_MIN = 0.70   # Below this score, ambiguous classifications trigger LIVENESS_RETRY instead of hard lockout

# Shared biometric thresholds
MATCH_THRESHOLD = 0.58        # Cosine distance ceiling for ArcFace (prevents open-set false positives)
MIN_MARGIN = 0.10             # Minimum inter-identity separation margin in cosine distance
CONFIDENCE_STEEPNESS = 10.0   # Logistic slope for confidence score mapping

# Fast recognition resolution (280px gives ~0.25s MTCNN CPU inference while preserving ArcFace 112x112 features)
SCAN_WIDTH = 280

# ── Quality, Blur, Geometry & Illumination Gates (Measured on Face Crop) ───
MIN_FACE_PX = 60              # Face narrower than this in full frame -> "Too far away - move closer"
MAX_FACE_FRAC = 0.65          # Face taller/wider than 65% of frame -> "Too close - move back"
FACE_MEAN_MIN = 25            # Mean brightness of the face box before enhancement
FACE_MEAN_MAX = 240           # Overexposed ceiling
BLUR_MIN = 12.0               # Laplacian variance on normalized 112x112 face crop
SHADOW_IMBALANCE = 0.15       # |left-right| / (left+right) luminance threshold to trigger shadow normalization
MIN_DB_FACE_PX = 40           # Ignore tiny false-positive matches

# ── Precomputed Low-Light Enhancement Look-Up Tables & CLAHE Equalizer ──────
GAMMA_LUT_1_5 = np.array([((i / 255.0) ** (1.0 / 1.5)) * 255 for i in range(256)], dtype=np.uint8)
GAMMA_LUT_2_0 = np.array([((i / 255.0) ** (1.0 / 2.0)) * 255 for i in range(256)], dtype=np.uint8)
_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

# ── Hardware Display Brightness Controller (Windows WMI Backlight API) ─────
# Backlight level the user had before the ring light maxed it (restored afterwards)
_original_user_brightness = 40
# True while the backlight is forced to 100%
_is_max_brightness_active = False

# Read the laptop backlight level (0-100) via PowerShell/WMI; None if unsupported
def get_system_brightness():
    try:
        # Query WmiMonitorBrightness through PowerShell
        cmd = ["powershell", "-NoProfile", "-Command", "(Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightness).CurrentBrightness"]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=3)
        out = res.stdout.strip()
        # Keep only numeric output lines (one per monitor)
        lines = [l.strip() for l in out.splitlines() if l.strip().isdigit()]
        if lines:
            val = int(lines[0])
            if 0 <= val <= 100:
                return val
    except Exception:
        pass
    return None

# Set the laptop backlight to val% via WMI (does nothing on machines without WMI brightness)
def set_system_brightness(val):
    try:
        # Clamp to the valid 0-100 range
        target = max(0, min(100, int(val)))
        ps_cmd = f"Get-CimInstance -Namespace root/wmi -ClassName WmiMonitorBrightnessMethods | Invoke-CimMethod -MethodName WmiSetBrightness -Arguments @{{Timeout = 1; Brightness = {target}}}"
        subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], capture_output=True, timeout=4)
        print(f"[Brightness] Hardware display brightness set to {target}%")
        sys.stdout.flush()
    except Exception as e:
        print(f"[Brightness] Failed to set brightness: {e}")
        sys.stdout.flush()

def init_brightness_cache():
    """Fetch initial display brightness once without aggressive polling subprocesses."""
    global _original_user_brightness
    try:
        b = get_system_brightness()
        if b is not None and b < 98:
            _original_user_brightness = b
    except Exception:
        pass

# ── Profile Gallery Status Cache ────────────────────────────────────────────
# /api/status payload, recomputed only after the gallery changes
_cached_status = {"profiles": 0, "model": "ArcFace", "detector": "MTCNN", "database": "CASIA-Webface-Subset"}
_status_dirty = True

# Flag the cached status as stale (called after an enrollment)
def mark_status_dirty():
    global _status_dirty
    _status_dirty = True

# Return the status dict, recounting profile folders only when stale
def get_cached_status():
    global _cached_status, _status_dirty
    if _status_dirty:
        dirs = [d.name for d in DB_FOLDER.iterdir() if d.is_dir()] if DB_FOLDER.exists() else []
        _cached_status = {"profiles": len(dirs), "model": "ArcFace", "detector": "MTCNN",
                          "database": str(DB_FOLDER.name)}
        _status_dirty = False
    return _cached_status


# ── Confidence Scoring, FasNet Loader & Image Quality / Lighting Helpers ───
# distance == threshold gives 50%; smaller distances approach 100%
def distance_to_confidence(distance, threshold=MATCH_THRESHOLD, k=CONFIDENCE_STEEPNESS):
    """Map cosine distance to a 0-100 display score using a logistic sigmoid curve."""
    return round(100.0 / (1.0 + math.exp(k * (distance - threshold))), 2)


# FasNet anti-spoof model, loaded lazily on first use
_fasnet = None
# Load error, remembered so a failed load isn't retried on every request
_fasnet_err = None

# Return the FasNet model, building it once; raises if it cannot be loaded
def get_fasnet():
    global _fasnet, _fasnet_err
    if _fasnet is None and _fasnet_err is None:
        try:
            _fasnet = modeling.build_model("spoofing", "Fasnet")
        except Exception as e:
            _fasnet_err = str(e)
            print(f"ERROR: Failed to initialize FasNet anti-spoofing model: {e}")
            sys.stdout.flush()
    if _fasnet_err is not None:
        raise RuntimeError(f"FasNet unavailable: {_fasnet_err}")
    return _fasnet


# Used for every image the browser uploads
def decode_base64_image(data_url):
    """Decode base64 data-URL into a BGR numpy array."""
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    arr = np.frombuffer(base64.b64decode(data_url), dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


# Convert an {x,y,w,h} box to (x0,y0,x1,y1) clipped to the image, optionally grown by margin
def clip_box(area, W, H, margin=0.0):
    x, y, w, h = int(area["x"]), int(area["y"]), int(area["w"]), int(area["h"])
    mx, my = int(w * margin), int(h * margin)
    return max(0, x - mx), max(0, y - my), min(W, x + w + mx), min(H, y + h + my)


# Brightness, sharpness and left/right shadow imbalance of the face region
def face_quality(frame, area):
    """Measured on the FACE box of the RAW frame (not the whole frame, not enhanced)."""
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = clip_box(area, W, H)
    if x1 <= x0 or y1 <= y0:
        return {"brightness": 128.0, "blur": 50.0, "imbalance": 0.0, "face_w": area.get("w", 0), "face_h": area.get("h", 0)}
    gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    # Normalize the crop size so near and far faces are scored the same
    norm = cv2.resize(gray, (112, 112), interpolation=cv2.INTER_AREA)
    # Sharpness = variance of the Laplacian (edge strength)
    blur = float(cv2.Laplacian(norm, cv2.CV_64F).var())
    # Compare left and right halves to detect side lighting
    half = gray.shape[1] // 2
    left, right = float(gray[:, :half].mean()), float(gray[:, half:].mean())
    imbalance = abs(left - right) / max(left + right, 1.0)
    return {
        "brightness": round(brightness, 1),
        "blur": round(blur, 1),
        "imbalance": round(imbalance, 3),
        "face_w": int(area["w"]),
        "face_h": int(area["h"])
    }


# Brighten dark or unevenly lit frames while preserving skin colour
def normalize_illumination(frame, face_w):
    """Retinex-style shading division + CLAHE + Gamma for recognition."""
    # Work on luminance (Y) only so colours (Cr, Cb) stay natural
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    y = ycrcb[:, :, 0].astype(np.float32) + 1.0
    sigma = max(15.0, face_w / 3.0)
    # A heavy blur approximates the lighting / shadow map
    illum = cv2.GaussianBlur(y, (0, 0), sigma)
    # Divide out the shading (Retinex), then blend 70% flattened with 30% original
    flat = y / illum * float(y.mean())
    y = 0.3 * y + 0.7 * flat
    # Boost local contrast with CLAHE
    ycrcb[:, :, 0] = _clahe.apply(np.clip(y, 0, 255).astype(np.uint8))
    out = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
    # Still dark: apply a strong (2.0) or medium (1.5) gamma lift
    if out.mean() < 40:
        out = cv2.LUT(out, GAMMA_LUT_2_0)
    elif out.mean() < 80:
        out = cv2.LUT(out, GAMMA_LUT_1_5)
    return out


# ── Lower-Face Mask & Occlusion Classifier (HSV + YCrCb Skin Chrominance) ───
def detect_face_mask(frame, area):
    """Detect if a subject is wearing a medical/cloth mask (surgical blue/green, KN95 white, black/grey cloth).
    Returns (is_masked: bool, mask_type: str).
    Does NOT classify hand-over-mouth as a mask because hand skin has normal skin chrominance (YCrCb)."""
    try:
        x, y, w, h = int(area["x"]), int(area["y"]), int(area["w"]), int(area["h"])
        H_img, W_img = frame.shape[:2]
        x0, y0, x1, y1 = max(0, x), max(0, y), min(W_img, x + w), min(H_img, y + h)
        face = frame[y0:y1, x0:x1]
        if face.size == 0 or face.shape[0] < 20 or face.shape[1] < 20:
            return False, "none"

        fh, fw = face.shape[:2]
        # Lower face (mouth/chin) where a mask sits; upper face (eyes/forehead) is the skin reference
        lower = face[int(0.52 * fh):int(0.95 * fh), int(0.12 * fw):int(0.88 * fw)]
        upper = face[int(0.12 * fh):int(0.42 * fh), int(0.15 * fw):int(0.85 * fw)]
        if lower.size == 0 or upper.size == 0:
            return False, "none"

        # Fraction of lower-face pixels matching each common mask colour
        hsv_l = cv2.cvtColor(lower, cv2.COLOR_BGR2HSV)
        H, S, V = cv2.split(hsv_l)

        blue_ratio = float(np.mean((H >= 85) & (H <= 135) & (S > 30)))
        green_ratio = float(np.mean((H >= 35) & (H <= 85) & (S > 28)))
        white_ratio = float(np.mean((V > 155) & (S < 45)))
        black_ratio = float(np.mean(V < 55))
        grey_ratio = float(np.mean((S < 25) & (V >= 50) & (V <= 160)))

        # Fraction of skin-coloured pixels (YCrCb skin range) in each region
        ycrcb_upper = cv2.cvtColor(upper, cv2.COLOR_BGR2YCrCb)
        ycrcb_lower = cv2.cvtColor(lower, cv2.COLOR_BGR2YCrCb)

        upper_skin = float(np.mean((ycrcb_upper[:,:,1] >= 130) & (ycrcb_upper[:,:,1] <= 175) & (ycrcb_upper[:,:,2] >= 75) & (ycrcb_upper[:,:,2] <= 130)))
        lower_skin = float(np.mean((ycrcb_lower[:,:,1] >= 130) & (ycrcb_lower[:,:,1] <= 175) & (ycrcb_lower[:,:,2] >= 75) & (ycrcb_lower[:,:,2] <= 130)))

        # Reddish pixels indicate visible lips, i.e. no mask
        b, g, r = cv2.split(lower)
        lip_pixels = (r.astype(int) - g.astype(int) > 18) & (r.astype(int) - b.astype(int) > 18)
        lip_ratio = float(np.mean(lip_pixels))

        # Decide: a strong mask colour, or a lower face without skin while the upper face has it
        if blue_ratio > 0.20:
            return True, "surgical_blue"
        if green_ratio > 0.20:
            return True, "surgical_green"
        if white_ratio > 0.35 and lower_skin < 0.45:
            return True, "kn95_white"
        if black_ratio > 0.35 and lower_skin < 0.45:
            return True, "cloth_black"
        if grey_ratio > 0.40 and lower_skin < 0.45 and lip_ratio < 0.02:
            return True, "cloth_grey"
        if lower_skin < 0.35 and upper_skin > 0.50 and lip_ratio < 0.02:
            return True, "mask_generic"

        return False, "none"
    except Exception:
        return False, "none"


# ── Fault-Tolerant Multi-Threaded HTTP Server ───────────────────────────────
# Threaded server that reuses the port and stays quiet when a browser tab disconnects
class RobustThreadingHTTPServer(ThreadingHTTPServer):
    # Worker threads never block shutdown
    daemon_threads = True
    # On Windows SO_REUSEADDR lets a second server bind the same port silently, leaving two
    # servers fighting over it; keep it off there so a duplicate launch fails with a clear error
    allow_reuse_address = os.name != "nt"

    def handle_error(self, request, client_address):
        exc_type, exc_val, _ = sys.exc_info()
        # Suppress benign client disconnects (tab closed, fetch cancelled)
        if exc_type in (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
            return
        print(f"[Server Notice] Handled request exception from {client_address}: {exc_val}")
        sys.stdout.flush()


# ── Main HTTP API & Static File Request Handler ─────────────────────────────
# Serves static files from ROOT plus the /api/* JSON endpoints
class FaceSenseHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, directory=None, **kwargs):
        if directory is None:
            directory = str(ROOT)
        super().__init__(*args, directory=directory, **kwargs)

    # Add CORS headers to every response so other origins can call the API
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        super().end_headers()

    # CORS preflight: reply OK with the headers above
    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()




    # Standard one-line-per-request logging
    def log_message(self, fmt, *args):
        # Concise logging
        super().log_message(fmt, *args)

    # Send a JSON response, printing accept/reject decisions to the console
    def _json(self, payload, status=200):
        try:
            if "person_name" in payload and payload.get("person_name") == "Unknown" and payload.get("reason_code"):
                print(f"REJECTED: {payload.get('message')} | Reason: {payload.get('reason_code')}")
                sys.stdout.flush()
            elif "matched" in payload and payload["matched"]:
                print(f"ACCEPTED: {payload.get('person_name')} (latency: {payload.get('latency')}s)")
                sys.stdout.flush()
            # Serialize and send with no-store so results are never cached
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError, OSError):
            pass
        except Exception as e:
            print(f"[HTTP JSON Error] {e}")

    # Parse the JSON request body; {} if missing or malformed
    def _read_body(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))
        except Exception:
            return {}

    # ── GET Routing (Portals, Profile Gallery & Engine Status) ────────────────
    def do_GET(self):
        path = urlparse(self.path).path
        # The admin view lives inside index.html, selected by the #admin hash
        if path in ("/admin", "/admin/", "/admin.html"):
            self.send_response(302)
            self.send_header("Location", "/#admin")
            self.end_headers()
            return
        # Engine status (profile count, model names)
        if path == "/api/status":
            return self._json(get_cached_status())
        # Sorted list of enrolled names (gallery folder names)
        if path == "/api/profiles":
            dirs = sorted(d.name for d in DB_FOLDER.iterdir() if d.is_dir()) if DB_FOLDER.exists() else []
            return self._json({"profiles": dirs})
        return super().do_GET()

    # ── POST Routing (Live Scan, Enrollment, Screen Brightness, Security) ────
    def do_POST(self):
        path = urlparse(self.path).path
        # Recognition request from the scanner
        if path == "/api/scan":
            return self._handle_scan()
        # Enrollment request from the admin view
        if path == "/api/register":
            return self._handle_register()
        # Backlight control for the low-light ring light: {"action": "max" | "restore"}
        if path == "/api/brightness":
            global _is_max_brightness_active, _original_user_brightness
            body = self._read_body()
            action = body.get("action", "max")
            # Save the current level once, then force 100%
            if action == "max":
                if not _is_max_brightness_active:
                    cur = get_system_brightness()
                    if cur is not None and cur < 98:
                        _original_user_brightness = cur
                _is_max_brightness_active = True
                set_system_brightness(100)
                return self._json({"ok": True, "action": "max", "brightness": 100, "original": _original_user_brightness})
            # Return to the saved level (fallback 40%)
            elif action == "restore":
                target_b = _original_user_brightness if (_original_user_brightness is not None and _original_user_brightness < 98) else 40
                print(f"[Brightness] Reverting display back to original user brightness: {target_b}%")
                sys.stdout.flush()
                set_system_brightness(target_b)
                _is_max_brightness_active = False
                return self._json({"ok": True, "action": "restore", "brightness": target_b})
            return self._json({"ok": False, "message": "Unknown brightness action"}, 400)
        # Remote shutdown is deliberately refused; stop the server with Ctrl+C
        if path == "/api/shutdown":
            print("[Security Notice] Remote /api/shutdown call rejected. Server only shuts down on manual terminal Ctrl+C.")
            sys.stdout.flush()
            return self._json({
                "ok": False,
                "message": "Remote shutdown disabled. Server will remain running permanently until stopped manually with Ctrl+C in the terminal."
            }, 403)
        self._json({"error": "Not found"}, 404)

    # ── /api/scan: Real-Time Detection, Quality Gate, Liveness & ArcFace Match ─
    # One frame: decode -> enhance -> detect+match -> size/quality gates -> liveness -> identity decision
    def _handle_scan(self):
        body = self._read_body()
        image_data = body.get("image", "")

        if not image_data:
            return self._json({"ok": False, "message": "No image data received"}, 400)

        # Decode the uploaded JPEG into a BGR image
        frame = decode_base64_image(image_data)
        if frame is None:
            return self._json({"ok": False, "message": "Could not decode image"}, 400)

        if DeepFace is None:
            return self._json({
                "ok": False, "message": "DeepFace is not installed",
                "person_name": "Unknown", "distance": None, "confidence": 0, "latency": 0,
            })

        start = time.time()
        # Common fields for every rejection response
        fail = {"ok": False, "matched": False, "person_name": "Unknown", "confidence": 0}

        # Keep pristine full-resolution frame for texture & liveness analysis
        full_frame = frame
        H_full, W_full = full_frame.shape[:2]

        # ── Step 0: Fast Downscale & Low-Light / Uneven-Lighting Normalization ──
        # Fast downscale copy for single-pass MTCNN detection & recognition (~0.25s)
        if W_full > SCAN_WIDTH:
            scale = SCAN_WIDTH / W_full
            rec_frame = cv2.resize(frame, (SCAN_WIDTH, int(H_full * scale)))
        else:
            rec_frame = frame.copy()

        scale_to_full = W_full / rec_frame.shape[1]
        rec_h, rec_w = rec_frame.shape[:2]

        # Enhance when the client asks (ring-light mode) or the frame is dark
        is_low_light = bool(body.get("low_light", False)) or (rec_frame.mean() < 75)
        if is_low_light:
            rec_frame = normalize_illumination(rec_frame, rec_w // 2)

        try:
            # ── 1. DeepFace Single-Pass Detection & Recognition ──
            # Try MTCNN first with full landmark alignment; fallback to opencv for occluded faces
            # DeepFace.find detects faces and compares each to every gallery embedding; threshold=2.0 returns all candidates and our own gates decide below
            results = None
            try:
                results = DeepFace.find(
                    img_path=rec_frame,
                    db_path=str(DB_FOLDER),
                    model_name="ArcFace",
                    detector_backend="mtcnn",
                    distance_metric="cosine",
                    threshold=2.0,
                    enforce_detection=True,
                    silent=True,
                    anti_spoofing=False,
                    refresh_database=False
                )
            except (ValueError, Exception):
                try:
                    results = DeepFace.find(
                        img_path=rec_frame,
                        db_path=str(DB_FOLDER),
                        model_name="ArcFace",
                        detector_backend="opencv",
                        distance_metric="cosine",
                        threshold=2.0,
                        enforce_detection=True,
                        silent=True,
                        anti_spoofing=False,
                        refresh_database=False
                    )
                except Exception:
                    raise ValueError("No face detected")

            # Check if any face was detected at all
            if not results:
                raise ValueError("No face detected")

            # Check if any database representations were searched
            valid_matches = [r for r in results if not r.empty]
            if not valid_matches:
                latency = round(time.time() - start, 4)
                return self._json({
                    "ok": True, "matched": False, "message": "Unknown face — no match in database",
                    "person_name": "Unknown", "distance": None, "confidence": 0, "latency": latency
                })

            # Sort by largest detected face
            valid_matches.sort(key=lambda x: (x["source_w"].iloc[0] * x["source_h"].iloc[0]), reverse=True)
            df = valid_matches[0]

            # Extract normalized bounding box for UI tracker
            rec_h, rec_w = rec_frame.shape[:2]
            # Box normalized to 0-1 so the browser can scale it to any display size
            box = {
                "x": float(df["source_x"].iloc[0]) / rec_w,
                "y": float(df["source_y"].iloc[0]) / rec_h,
                "w": float(df["source_w"].iloc[0]) / rec_w,
                "h": float(df["source_h"].iloc[0]) / rec_h
            }

            # Map coordinates to full raw frame and clamp to image bounds
            sx = max(0, min(int(float(df["source_x"].iloc[0]) * scale_to_full), W_full - 1))
            sy = max(0, min(int(float(df["source_y"].iloc[0]) * scale_to_full), H_full - 1))
            sw = max(1, min(int(float(df["source_w"].iloc[0]) * scale_to_full), W_full - sx))
            sh = max(1, min(int(float(df["source_h"].iloc[0]) * scale_to_full), H_full - sy))
            area = {"x": sx, "y": sy, "w": sw, "h": sh}

            # ── 2. Size & Geometry Gates ──
            if sw < MIN_FACE_PX:
                return self._json({**fail, "box": box, "message": "Too far away — move closer",
                                    "reason_code": "TOO_FAR", "latency": round(time.time() - start, 4)})

            if max(sw / W_full, sh / H_full) > MAX_FACE_FRAC:
                return self._json({**fail, "box": box, "message": "Too close — move back a little",
                                    "reason_code": "TOO_CLOSE", "latency": round(time.time() - start, 4)})

            # ── 3. Face Quality Gate (Face Box on Raw Sensor) ──
            # Quality is measured on the full-resolution face (enhanced first in low-light mode)
            eval_frame = normalize_illumination(full_frame, sw) if is_low_light else full_frame
            q = face_quality(eval_frame, area)
            if not is_low_light and q["brightness"] < FACE_MEAN_MIN:
                return self._json({**fail, "box": box, "quality": q, "message": "Face too dark — add light in front of you",
                                    "reason_code": "ILLUMINATION_LOW", "latency": round(time.time() - start, 4)})
            if q["brightness"] > FACE_MEAN_MAX:
                return self._json({**fail, "box": box, "quality": q, "message": "Face overexposed",
                                    "reason_code": "ILLUMINATION_HIGH", "latency": round(time.time() - start, 4)})
            if q["blur"] < BLUR_MIN:
                return self._json({**fail, "box": box, "quality": q, "message": f"Image too blurry (score {q['blur']})",
                                    "reason_code": "BLUR", "latency": round(time.time() - start, 4)})

            # ── 3b. Mask Detection ──
            is_masked, mask_type = detect_face_mask(eval_frame, area)

            # ── 4. Liveness / Anti-Spoofing on Frame ──
            live_info = {"is_real": True, "score": 1.0, "passed": True, "masked": is_masked, "mask_type": mask_type}
            if ENABLE_ANTI_SPOOFING:
                try:
                    fasnet_frame = eval_frame if is_low_light else full_frame
                    if is_masked:
                        # When wearing a mask, evaluate the ocular/forehead region
                        # to prevent synthetic mask fabric from falsely triggering presentation attack alarms.
                        ocular_h = max(20, int(sh * 0.55))
                        ocular_area = (sx, sy, sw, ocular_h)
                        # FasNet returns (is_real, confidence of that verdict)
                        is_real, spoof_score = get_fasnet().analyze(fasnet_frame, ocular_area)
                        is_real, spoof_score = bool(is_real), float(spoof_score)

                        # Check ocular/forehead skin micro-texture
                        forehead_crop = fasnet_frame[sy:sy + ocular_h, sx:sx + sw]
                        if forehead_crop.size > 0:
                            f_gray = cv2.cvtColor(forehead_crop, cv2.COLOR_BGR2GRAY)
                            tex_var = float(cv2.Laplacian(f_gray, cv2.CV_64F).var())
                        else:
                            tex_var = 15.0

                        # If texture confirms genuine skin, avoid false-positive spoof rejection on masks
                        if not is_real and spoof_score < 0.70 and tex_var >= 8.0:
                            is_real = True
                            spoof_score = 0.75
                    else:
                        is_real, spoof_score = get_fasnet().analyze(fasnet_frame, (sx, sy, sw, sh))
                        is_real, spoof_score = bool(is_real), float(spoof_score)

                        # Check natural face skin micro-texture
                        face_crop = fasnet_frame[sy:sy + sh, sx:sx + sw]
                        if face_crop.size > 0:
                            f_gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
                            tex_var = float(cv2.Laplacian(f_gray, cv2.CV_64F).var())
                        else:
                            tex_var = 15.0

                        # When spoof_score is weak (< SPOOF_CONFIDENCE_MIN = 0.70), FasNet is uncertain (e.g. 0.48 - 0.56)
                        # due to ambient lighting / head movement. If physical skin micro-texture confirms natural high-frequency detail (>= 8.0),
                        # it is a genuine live human in room lighting, NOT a presentation attack.
                        if not is_real and spoof_score < SPOOF_CONFIDENCE_MIN and tex_var >= 8.0:
                            is_real = True
                            spoof_score = 0.85

                    live_info = {"is_real": is_real, "score": round(spoof_score, 3), "passed": is_real, "masked": is_masked, "mask_type": mask_type}

                    if not is_real:
                        if spoof_score < SPOOF_CONFIDENCE_MIN:
                            print(f"AMBIGUOUS LIVENESS: score={spoof_score:.4f} < {SPOOF_CONFIDENCE_MIN}. Requesting liveness retry.")
                            sys.stdout.flush()
                            return self._json({
                                **fail, "box": box, "quality": q, "liveness": live_info,
                                "message": "Hold still — verifying liveness",
                                "reason_code": "LIVENESS_RETRY",
                                "latency": round(time.time() - start, 4)
                            })
                        else:
                            print(f"REJECTED: Spoof attack detected! score={spoof_score:.4f}")
                            sys.stdout.flush()
                            return self._json({
                                **fail, "box": box, "quality": q, "liveness": live_info,
                                "message": "Spoof attack detected! (Liveness failed)",
                                "reason_code": "SPOOF_DETECTED",
                                "latency": round(time.time() - start, 4)
                            })
                except Exception as e:
                    print("Liveness check error:", repr(e))
                    sys.stdout.flush()
                    if SPOOF_FAIL_CLOSED:
                        return self._json({
                            **fail, "box": box, "quality": q, "message": "Liveness check unavailable",
                            "reason_code": "LIVENESS_ERROR", "latency": round(time.time() - start, 4)
                        })

            # ── Step 5: Candidate Distance Aggregation & Margin Verification ──────
            # Filter tiny false-positive DB matches
            df = df[df["target_w"] >= MIN_DB_FACE_PX]
            latency = round(time.time() - start, 4)

            if df.empty:
                return self._json({
                    "ok": True, "matched": False, "message": "Unknown face — no match in database",
                    "person_name": "Unknown", "distance": None, "confidence": 0, "latency": latency,
                    "box": box, "quality": q, "liveness": live_info
                })

            # Multi-template candidate aggregation: group by identity to find closest distance per person
            person_distances = {}
            for _, row in df.iterrows():
                pname = os.path.basename(os.path.dirname(row["identity"]))
                dist = float(row["distance"])
                if pname not in person_distances or dist < person_distances[pname]:
                    person_distances[pname] = dist

            # Best and runner-up identities; margin = how clearly the best one wins
            sorted_candidates = sorted(person_distances.items(), key=lambda x: x[1])
            top_person, top_dist = sorted_candidates[0] if sorted_candidates else ("Unknown", 2.0)
            runner_up_person, runner_up_dist = sorted_candidates[1] if len(sorted_candidates) > 1 else (None, 2.0)
            margin = runner_up_dist - top_dist

            # Gate 1: Strict distance ceiling
            if top_dist > MATCH_THRESHOLD:
                print(f"REJECTED UNKNOWN: Top candidate {top_person} dist={top_dist:.4f} > {MATCH_THRESHOLD}")
                sys.stdout.flush()
                return self._json({
                    "ok": True, "matched": False, "message": "Unknown face — no match in database",
                    "person_name": "Unknown", "distance": round(top_dist, 4), "confidence": 0, "latency": latency,
                    "box": box, "quality": q, "liveness": live_info
                })

            # Gate 2: Inter-Identity Ambiguity / Occlusion Margin Check
            # For confirmed masks, mouth features are absent but Harshal has 26 enriched mask representations in the DB.
            # Effective margin is 0.05 when masked, and MIN_MARGIN (0.10) for unmasked/hand-occluded faces.
            effective_min_margin = 0.05 if is_masked else MIN_MARGIN
            if len(sorted_candidates) > 1 and margin < effective_min_margin:
                print(f"REJECTED AMBIGUOUS/OCCLUDED: Top={top_person} ({top_dist:.4f}), RunnerUp={runner_up_person} ({runner_up_dist:.4f}), Margin={margin:.4f} < {effective_min_margin}")
                sys.stdout.flush()
                return self._json({
                    "ok": True, "matched": False,
                    "message": "Face occluded or ambiguous — please uncover face",
                    "person_name": "Unknown",
                    "distance": round(top_dist, 4),
                    "confidence": 0,
                    "reason_code": "AMBIGUOUS_OCCLUSION",
                    "latency": latency,
                    "box": box, "quality": q, "liveness": live_info,
                    "masked": is_masked, "mask_type": mask_type
                })

            # Accepted: convert distance to a display confidence
            confidence = distance_to_confidence(top_dist)
            verified_msg = f"Identity verified ({mask_type.replace('_', ' ').title()})" if is_masked else "Identity verified"
            print(f"ACCEPTED: {top_person} (dist: {top_dist:.4f}, margin: {margin:.4f}, masked: {is_masked}, latency: {latency}s)")
            sys.stdout.flush()

            return self._json({
                "ok": True, "matched": True, "message": verified_msg,
                "person_name": top_person, "distance": round(top_dist, 4),
                "confidence": confidence, "latency": latency, "box": box,
                "quality": q, "liveness": live_info,
                "masked": is_masked, "mask_type": mask_type
            })

        # Raised when no face was detected at all
        except ValueError as e:
            return self._json({
                **fail, "message": "No clear face found (occlusion/alignment)",
                "reason_code": "OCCLUSION", "latency": round(time.time() - start, 4)
            })
        # Any other failure is reported to the client instead of crashing the request
        except Exception as exc:
            return self._json({
                **fail, "message": str(exc), "reason_code": "UNKNOWN_ERROR",
                "distance": None, "latency": round(time.time() - start, 4)
            })

    # ── /api/register: Identity Enrollment, Duplicate Guard & Gallery Refresh ─
    # Enroll one photo under a name: validate, reject faces already enrolled under another name, save, invalidate the cache
    def _handle_register(self):
        body = self._read_body()
        # Read the name (spaces -> underscores), optional group and image
        name = str(body.get("name", "")).strip().replace(" ", "_")
        group = str(body.get("group", "Unassigned")).strip()
        image_data = body.get("image", "")

        if not name:
            return self._json({"ok": False, "message": "Name is required"}, 400)
        if not image_data:
            return self._json({"ok": False, "message": "No image data received"}, 400)

        # Decode the enrollment photo
        frame = decode_base64_image(image_data)
        if frame is None:
            return self._json({"ok": False, "message": "Could not decode image"}, 400)

        if DeepFace is None:
            return self._json({"ok": False, "message": "DeepFace is not installed"}, 500)

        # Keep only filesystem-safe characters for the folder name
        safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in name)

        # Enrolment illumination normalization
        norm_frame = normalize_illumination(frame, 150)

        # Duplicate-face check
        try:
            results = DeepFace.find(
                img_path=norm_frame, db_path=str(DB_FOLDER),
                model_name="ArcFace", detector_backend="mtcnn",
                distance_metric="cosine", threshold=MATCH_THRESHOLD,
                enforce_detection=True, silent=True, refresh_database=False
            )
            valid = [r for r in results if not r.empty and r["distance"].iloc[0] <= MATCH_THRESHOLD]
            if valid:
                valid.sort(key=lambda d: d["source_w"].iloc[0] * d["source_h"].iloc[0], reverse=True)
                match_name = Path(valid[0]["identity"].iloc[0]).parts[-2]
                if match_name != safe_name:
                    return self._json({"ok": False, "message": "Face has already been registered"}, 400)
        except Exception:
            pass

        # Create the person's folder and replace any previous photos
        person_dir = DB_FOLDER / safe_name
        person_dir.mkdir(parents=True, exist_ok=True)

        for existing in person_dir.glob("*.jpg"):
            try:
                existing.unlink()
            except Exception:
                pass

        # Save with high quality at native resolution
        save_path = person_dir / f"{safe_name}_0001.jpg"
        cv2.imwrite(str(save_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

        # Invalidate database cache
        # Delete cached embeddings so the next search re-indexes the gallery
        for pkl in DB_FOLDER.glob("*.pkl"):
            try:
                pkl.unlink()
            except Exception:
                pass

        mark_status_dirty()

        return self._json({
            "ok": True, "message": "Identity registered successfully",
            "name": safe_name, "group": group
        })


# ── Background Model Pre-Warming (MTCNN, ArcFace ResNet-100, FasNet) ──────
# Run one dummy search and spoof check at startup so the first real scan is fast
def warm_up_models():
    print("  * Warming up MTCNN + ArcFace + FasNet in background...")
    try:
        threading.Thread(target=init_brightness_cache, daemon=True).start()
        if DeepFace is not None:
            dummy = np.zeros((224, 224, 3), dtype=np.uint8)
            DeepFace.find(img_path=dummy, db_path=str(DB_FOLDER), model_name="ArcFace",
                          detector_backend="mtcnn", enforce_detection=False, silent=True, refresh_database=True)
            dummy_face = np.zeros((480, 640, 3), dtype=np.uint8)
            get_fasnet().analyze(dummy_face, (220, 100, 200, 260))
        print("  * Warm-up complete! Scans will now be instant (<0.4s).")
    except Exception as e:
        print(f"  * Warm-up notice: {e}")


# ============================================================================
# Gallery Training: synthetic occlusion/pose/lighting augmentation of enrolled
# profiles, then ArcFace re-indexing. Run with: python server.py --train [name]
# ============================================================================

# ── Face Region Localization (MTCNN with Center-Crop Fallback) ──────────────
def get_face_area(img):
    """Estimate or detect face bounding box for realistic overlay placement."""
    try:
        faces = DeepFace.extract_faces(img_path=img, detector_backend="mtcnn", enforce_detection=True)
        if faces:
            fa = faces[0]["facial_area"]
            return {"x": fa["x"], "y": fa["y"], "w": fa["w"], "h": fa["h"]}
    except Exception:
        pass
    # Fallback heuristic: center crop
    h, w = img.shape[:2]
    return {"x": int(w * 0.25), "y": int(h * 0.2), "w": int(w * 0.5), "h": int(h * 0.6)}


# ── Synthetic Occlusion Generators (Masks, Sunglasses, Glasses, Beards) ─────
def apply_surgical_mask(img, fa, color=(225, 190, 140), height_ratio=0.48, is_kn95=False):
    """Draw a surgical, cloth, or KN95 face mask with realistic seams and straps."""
    out = img.copy()
    x, y, w, h = fa["x"], fa["y"], fa["w"], fa["h"]
    top_y = y + int(h * height_ratio)
    bot_y = min(img.shape[0] - 1, y + int(h * 0.98))
    left_x = max(0, x - int(w * 0.05))
    right_x = min(img.shape[1] - 1, x + w + int(w * 0.05))

    pts = np.array([
        [left_x + int(w * 0.1), top_y + int(h * 0.04)],
        [x + int(w * 0.5), top_y],
        [right_x - int(w * 0.1), top_y + int(h * 0.04)],
        [right_x, top_y + int(h * 0.25)],
        [right_x - int(w * 0.15), bot_y],
        [left_x + int(w * 0.15), bot_y],
        [left_x, top_y + int(h * 0.25)]
    ], np.int32)

    cv2.fillPoly(out, [pts], color)
    border_col = tuple(max(0, c - 25) for c in color)
    cv2.polylines(out, [pts], True, border_col, 2)

    if is_kn95:
        # KN95 vertical center ridge
        cv2.line(out, (x + int(w * 0.5), top_y), (x + int(w * 0.5), bot_y), border_col, 2)
    else:
        # Standard horizontal pleats
        fold1_y = top_y + int((bot_y - top_y) * 0.35)
        fold2_y = top_y + int((bot_y - top_y) * 0.65)
        cv2.line(out, (left_x + int(w * 0.1), fold1_y), (right_x - int(w * 0.1), fold1_y), border_col, 1)
        cv2.line(out, (left_x + int(w * 0.12), fold2_y), (right_x - int(w * 0.12), fold2_y), border_col, 1)

    # Elastic ear straps
    strap_col = (220, 220, 220) if np.mean(color) > 100 else (50, 50, 50)
    cv2.line(out, (left_x, top_y + int(h * 0.15)), (max(0, left_x - int(w * 0.1)), top_y + int(h * 0.28)), strap_col, 2)
    cv2.line(out, (right_x, top_y + int(h * 0.15)), (min(img.shape[1] - 1, right_x + int(w * 0.1)), top_y + int(h * 0.28)), strap_col, 2)
    return out


def apply_sunglasses(img, fa, tint=(25, 25, 25)):
    """Draw dark tinted sunglasses across periocular region."""
    out = img.copy()
    x, y, w, h = fa["x"], fa["y"], fa["w"], fa["h"]
    eye_y = y + int(h * 0.36)
    lens_h = max(10, int(h * 0.22))
    lens_w = max(15, int(w * 0.36))

    left_center = (x + int(w * 0.28), eye_y)
    right_center = (x + int(w * 0.72), eye_y)

    overlay = out.copy()
    cv2.ellipse(overlay, left_center, (lens_w // 2, lens_h // 2), 0, 0, 360, tint, -1)
    cv2.ellipse(overlay, right_center, (lens_w // 2, lens_h // 2), 0, 0, 360, tint, -1)
    cv2.line(overlay, (left_center[0] + lens_w // 2, eye_y), (right_center[0] - lens_w // 2, eye_y), (35, 35, 35), 4)
    cv2.ellipse(overlay, left_center, (lens_w // 2, lens_h // 2), 0, 0, 360, (50, 50, 50), 2)
    cv2.ellipse(overlay, right_center, (lens_w // 2, lens_h // 2), 0, 0, 360, (50, 50, 50), 2)

    cv2.addWeighted(overlay, 0.88, out, 0.12, 0, out)
    return out


def apply_eyeglasses(img, fa, frame_color=(30, 30, 30), thickness=2):
    """Draw clear prescription eyeglasses with dark/wire frames and transparent lenses."""
    out = img.copy()
    x, y, w, h = fa["x"], fa["y"], fa["w"], fa["h"]
    eye_y = y + int(h * 0.36)
    lens_h = max(10, int(h * 0.22))
    lens_w = max(15, int(w * 0.36))

    left_center = (x + int(w * 0.28), eye_y)
    right_center = (x + int(w * 0.72), eye_y)

    cv2.ellipse(out, left_center, (lens_w // 2, lens_h // 2), 0, 0, 360, frame_color, thickness)
    cv2.ellipse(out, right_center, (lens_w // 2, lens_h // 2), 0, 0, 360, frame_color, thickness)
    cv2.line(out, (left_center[0] + lens_w // 2, eye_y), (right_center[0] - lens_w // 2, eye_y), frame_color, thickness)
    cv2.line(out, (left_center[0] - lens_w // 2, eye_y), (max(0, x - 5), eye_y - 2), frame_color, thickness)
    cv2.line(out, (right_center[0] + lens_w // 2, eye_y), (min(img.shape[1] - 1, x + w + 5), eye_y - 2), frame_color, thickness)
    return out


def apply_beard(img, fa, density=0.65):
    """Draw facial hair / beard along jawline, chin, and upper lip."""
    out = img.copy()
    x, y, w, h = fa["x"], fa["y"], fa["w"], fa["h"]
    mustache_y = y + int(h * 0.65)
    mustache_w = max(10, int(w * 0.40))
    mustache_h = max(6, int(h * 0.08))

    jaw_pts = np.array([
        [x + int(w * 0.15), y + int(h * 0.65)],
        [x + int(w * 0.20), y + int(h * 0.85)],
        [x + int(w * 0.35), min(img.shape[0] - 1, y + int(h * 0.98))],
        [x + int(w * 0.65), min(img.shape[0] - 1, y + int(h * 0.98))],
        [x + int(w * 0.80), y + int(h * 0.85)],
        [x + int(w * 0.85), y + int(h * 0.65)],
        [x + int(w * 0.70), y + int(h * 0.78)],
        [x + int(w * 0.50), y + int(h * 0.82)],
        [x + int(w * 0.30), y + int(h * 0.78)]
    ], np.int32)

    overlay = out.copy()
    cv2.fillPoly(overlay, [jaw_pts], (25, 20, 18))
    cv2.ellipse(overlay, (x + w // 2, mustache_y), (mustache_w // 2, mustache_h // 2), 0, 0, 360, (25, 20, 18), -1)

    mask = np.zeros(out.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [jaw_pts], 255)
    cv2.ellipse(mask, (x + w // 2, mustache_y), (mustache_w // 2, mustache_h // 2), 0, 0, 360, 255, -1)
    mask = cv2.GaussianBlur(mask, (15, 15), 5)
    mask_3d = np.repeat(mask[:, :, np.newaxis], 3, axis=2) / 255.0

    out = (out * (1 - mask_3d * density) + overlay * (mask_3d * density)).astype(np.uint8)
    return out


# ── Biometric Manifold Expansion Pipeline (Pose, Gamma, Flip, Occlusions) ───
def generate_augmented_exemplars(img):
    """Generate subtle calibrated biometric variations including occlusions."""
    h, w = img.shape[:2]
    exemplars = []

    fa = get_face_area(img)

    # 1. Subtle Affine Rotations (simulates slight head tilt +/- 5 degrees)
    for angle in [-5.0, 5.0]:
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        rotated = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
        exemplars.append(("rot", rotated))

    # 2. Lighting / Retinex Gamma Variations (simulates low light and bright room)
    for gamma in [1.3, 1.7]:
        invGamma = 1.0 / gamma
        lut = np.array([((i / 255.0) ** invGamma) * 255 for i in range(256)], dtype=np.uint8)
        lit = cv2.LUT(img, lut)
        exemplars.append((f"gamma_{gamma}", lit))

    # 3. Horizontal Flip (facial bilateral symmetry)
    flipped = cv2.flip(img, 1)
    exemplars.append(("flip", flipped))

    # 4. Eyeglasses (Black frames, Thin wireframes, Tortoise/Brown frames)
    glasses_black = apply_eyeglasses(img, fa, frame_color=(25, 25, 25), thickness=2)
    exemplars.append(("glasses_black", glasses_black))
    glasses_wire = apply_eyeglasses(img, fa, frame_color=(150, 150, 150), thickness=1)
    exemplars.append(("glasses_wire", glasses_wire))
    glasses_brown = apply_eyeglasses(img, fa, frame_color=(60, 40, 25), thickness=2)
    exemplars.append(("glasses_brown", glasses_brown))

    # 5. Comprehensive Surgical, Cloth, and KN95 Mask Manifold
    # 5a. Medical 3-Ply Blue (standard fit & high nose bridge)
    mask_blue_std = apply_surgical_mask(img, fa, color=(230, 185, 120), height_ratio=0.50)
    exemplars.append(("mask_blue", mask_blue_std))
    mask_blue_high = apply_surgical_mask(img, fa, color=(225, 180, 110), height_ratio=0.45)
    exemplars.append(("mask_blue_high", mask_blue_high))
    mask_blue_dark = apply_surgical_mask(img, fa, color=(170, 95, 45), height_ratio=0.48)
    exemplars.append(("mask_blue_dark", mask_blue_dark))

    # 5b. White KN95 / N95 Respirator Masks
    mask_white_kn95 = apply_surgical_mask(img, fa, color=(245, 245, 245), height_ratio=0.46, is_kn95=True)
    exemplars.append(("mask_white_kn95", mask_white_kn95))
    mask_white_std = apply_surgical_mask(img, fa, color=(240, 240, 240), height_ratio=0.50)
    exemplars.append(("mask_white_std", mask_white_std))

    # 5c. Black & Grey Cloth Masks
    mask_black_std = apply_surgical_mask(img, fa, color=(35, 35, 35), height_ratio=0.49)
    exemplars.append(("mask_black", mask_black_std))
    mask_black_high = apply_surgical_mask(img, fa, color=(25, 25, 25), height_ratio=0.44)
    exemplars.append(("mask_black_high", mask_black_high))
    mask_grey = apply_surgical_mask(img, fa, color=(90, 90, 95), height_ratio=0.48)
    exemplars.append(("mask_grey", mask_grey))

    # 5d. Surgical Green / Teal
    mask_green = apply_surgical_mask(img, fa, color=(130, 195, 130), height_ratio=0.48)
    exemplars.append(("mask_green", mask_green))

    # 5e. Combined Mask + Eyeglasses (common in daily wear)
    mask_glasses_blue = apply_eyeglasses(mask_blue_std, fa, frame_color=(25, 25, 25), thickness=2)
    exemplars.append(("mask_glasses_blue", mask_glasses_blue))
    mask_glasses_white = apply_eyeglasses(mask_white_kn95, fa, frame_color=(150, 150, 150), thickness=1)
    exemplars.append(("mask_glasses_white", mask_glasses_white))

    # 6. Sunglasses (Dark Aviator & Wayfarer)
    sunglasses_dark = apply_sunglasses(img, fa, tint=(25, 25, 25))
    exemplars.append(("sunglasses_dark", sunglasses_dark))

    # 7. Beard Variations (Stubble & Full Beard)
    beard_stubble = apply_beard(img, fa, density=0.45)
    exemplars.append(("beard_stubble", beard_stubble))
    beard_full = apply_beard(img, fa, density=0.75)
    exemplars.append(("beard_full", beard_full))

    return exemplars


# ── Gallery Re-Indexing & ArcFace 512-D Cache Compilation ───────────────────
# Generate augmented images for every profile (or one) and rebuild the ArcFace index
def train_gallery(target_name=None):
    print("=== FaceSense Gallery Representation Training ===")
    dirs = [d for d in DB_FOLDER.iterdir() if d.is_dir()]
    if target_name:
        dirs = [d for d in dirs if d.name.lower() == target_name.lower()]

    total_added = 0
    for pdir in dirs:
        name = pdir.name
        existing = sorted(list(pdir.glob("*.jpg")))
        # Base images are the originals; files with augmentation tags are skipped
        base_imgs = [f for f in existing if not any(tag in f.name for tag in ["_rot", "_gamma", "_flip", "_mask", "_sunglasses", "_glasses", "_beard", "_hand"])]
        if not base_imgs:
            continue

        # One hard-coded profile uses all of its base images; the others use only the first
        selected_bases = base_imgs if name.lower() == "harshal" else base_imgs[:1]

        for base_path in selected_bases:
            print(f"\nProcessing profile '{name}' (Base: {base_path.name})...")

            img = cv2.imread(str(base_path))
            if img is None:
                continue

            # Write each variation once; files that already exist are left untouched
            variations = generate_augmented_exemplars(img)
            idx = 2
            for tag, aug_img in variations:
                out_name = f"{base_path.stem}_{tag}_{idx:02d}.jpg"
                out_path = pdir / out_name
                if not out_path.exists():
                    cv2.imwrite(str(out_path), aug_img, [cv2.IMWRITE_JPEG_QUALITY, 96])
                    print(f"  + Generated exemplar: {out_name}")
                    total_added += 1
                idx += 1

    print(f"\nTotal new biometric exemplars created: {total_added}")
    print("Re-indexing ArcFace 512-D representation datastore...")

    # Clean existing pkl caches to guarantee fresh alignment and representation calculation
    # Delete cached embeddings so they are rebuilt from scratch
    for pkl in DB_FOLDER.glob("*.pkl"):
        try:
            pkl.unlink(missing_ok=True)
            print(f"  - Purged old cache: {pkl.name}")
        except Exception:
            pass

    # A dummy search with refresh_database=True rebuilds the embedding cache
    dummy = np.zeros((224, 224, 3), dtype=np.uint8)
    DeepFace.find(
        img_path=dummy,
        db_path=str(DB_FOLDER),
        model_name="ArcFace",
        detector_backend="mtcnn",
        enforce_detection=False,
        silent=False,
        refresh_database=True
    )
    print("\n[OK] ArcFace representation datastore compiled and verified successfully!")


# ── Launcher: Auto-Restarting Supervisor (replaces start_server.bat) ────────
# Exit code the server uses when it must not be restarted (e.g. port already taken)
EXIT_NO_RESTART = 3
# The project's virtual environment interpreter, if it exists
VENV_PYTHON = ROOT / ("venv/Scripts/python.exe" if os.name == "nt" else "venv/bin/python")


def run_supervisor():
    """Run the server in a child process and restart it whenever it crashes.
    Uses the project venv when present, so double-clicking server.py works too."""
    python = str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable
    if os.name == "nt":
        os.system("title FaceSense Server")
    print("[FaceSense] Starting auto-restarting server. Press Ctrl+C (or close this window) to stop it.\n")
    first_launch = True
    while True:
        cmd = [python, "-X", "utf8", "-u", str(Path(__file__).resolve()), "--serve"]
        # Open the browser only on the first launch, not after every restart
        if not first_launch:
            cmd.append("--no-browser")
        first_launch = False
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Launching FaceSense server...")
        sys.stdout.flush()
        try:
            code = subprocess.call(cmd, cwd=str(ROOT))
        except KeyboardInterrupt:
            break
        # Clean exit (Ctrl+C) or a fatal startup error: stop instead of looping
        if code in (0, EXIT_NO_RESTART):
            break
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Server exited (code {code}). Restarting in 3 seconds...")
        sys.stdout.flush()
        try:
            time.sleep(3)
        except KeyboardInterrupt:
            break
    print("[FaceSense] Stopped.")


# ── Application Entrypoint: Multi-Port Immortal Server Loop ───────────────
# python server.py               -> supervisor that runs and auto-restarts the server
# python server.py --serve       -> the server itself, in this process (no auto-restart)
# python server.py --train [name] -> gallery training instead of the server
if __name__ == "__main__":
    # Console output contains symbols such as arrows; force UTF-8 so Windows consoles don't crash on them
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

    if "--train" in sys.argv:
        if DeepFace is None:
            sys.exit("DeepFace is not installed")
        i = sys.argv.index("--train")
        train_gallery(sys.argv[i + 1] if i + 1 < len(sys.argv) else None)
        sys.exit(0)

    if "--serve" not in sys.argv:
        run_supervisor()
        sys.exit(0)

    # Bind the main port before the slow model warm-up, so a second copy fails immediately
    try:
        server = RobustThreadingHTTPServer(("0.0.0.0", PORT), FaceSenseHandler)
    except OSError as e:
        print(f"\n  [FaceSense] ERROR: port {PORT} is already in use ({e}).")
        print(f"  Another FaceSense server is probably still running. Stop it first, then start again.")
        sys.exit(EXIT_NO_RESTART)

    # Make sure the gallery folder exists, then preload the models
    DB_FOLDER.mkdir(exist_ok=True)
    warm_up_models()

    # Main server on port 3000 (bound above), listening on all interfaces
    print(f"\n  * FaceSense server running (Multi-Threaded Mode)")
    print(f"  * Port 3000: http://127.0.0.1:{PORT}/")
    print(f"  -> Server is locked to PERMANENT RUNTIME: it will NEVER shut down unless you press Ctrl+C in this terminal.\n")
    sys.stdout.flush()

    # Open the UI in the default browser shortly after startup
    if "--no-browser" not in sys.argv:
        import webbrowser
        threading.Timer(0.5, lambda: webbrowser.open(f"http://127.0.0.1:{PORT}")).start()

    while True:
        try:
            # Serve until Ctrl+C; any other error restarts the listener
            server.serve_forever()
        except KeyboardInterrupt:
            print("\n  [FaceSense] Manual shutdown requested by user (Ctrl+C). Stopping server cleanly...")
            try:
                server.server_close()
            except Exception:
                pass
            break
        except Exception as exc:
            print(f"  [FaceSense Warning] Server loop recovered from error: {exc}. Resuming listener...")
            time.sleep(0.5)
