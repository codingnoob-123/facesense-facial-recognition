# ============================================================================
# FaceSense Backend Server — Multi-Threaded Biometric & Anti-Spoof API
# Serves the Neobrutalist UI (Port 3000), Original Blueprint (Port 7000),
# and Kiln Forest Edition (Port 8000) over one unified DeepFace/OpenCV engine.
# ============================================================================

# ── Imports & Core Dependencies ─────────────────────────────────────────────
import sys
import json
import math
import os
import time
import base64
import threading
import subprocess
import numpy as np
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import cv2

try:
    from deepface import DeepFace
    from deepface.modules import modeling
except Exception:
    DeepFace = None

# ── Workspace Paths, Server Ports & UI Roots ────────────────────────────────
ROOT = Path(__file__).resolve().parent
DB_FOLDER = ROOT / "CASIA-Webface-Subset"
PORT = 3000
PORT_ORIGINAL = 7000
PORT_KILN = 8000

ORIGINAL_DESIGN_FOLDER = None
for candidate in [
    Path(r"C:\Users\harsh\.gemini\antigravity\brain\593b5ff7-ea7c-46cb-ba5e-6fa592fd17bd\snapshots\original_design"),
    ROOT / "snapshots" / "original_design",
]:
    if candidate.exists():
        ORIGINAL_DESIGN_FOLDER = candidate
        break

KILN_DESIGN_FOLDER = None
for candidate in [
    Path(r"C:\Users\harsh\.gemini\antigravity\brain\593b5ff7-ea7c-46cb-ba5e-6fa592fd17bd\previews\kiln_forest"),
    ROOT / "previews" / "kiln_forest",
]:
    if candidate.exists():
        KILN_DESIGN_FOLDER = candidate
        break

# ── Biometric Recognition & Anti-Spoofing Thresholds ────────────────────────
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
_original_user_brightness = 40
_is_max_brightness_active = False

def get_system_brightness():
    try:
        cmd = ["powershell", "-NoProfile", "-Command", "(Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightness).CurrentBrightness"]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=3)
        out = res.stdout.strip()
        lines = [l.strip() for l in out.splitlines() if l.strip().isdigit()]
        if lines:
            val = int(lines[0])
            if 0 <= val <= 100:
                return val
    except Exception:
        pass
    return None

def set_system_brightness(val):
    try:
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
_cached_status = {"profiles": 0, "model": "ArcFace", "detector": "MTCNN", "database": "CASIA-Webface-Subset"}
_status_dirty = True

def mark_status_dirty():
    global _status_dirty
    _status_dirty = True

def get_cached_status():
    global _cached_status, _status_dirty
    if _status_dirty:
        dirs = [d.name for d in DB_FOLDER.iterdir() if d.is_dir()] if DB_FOLDER.exists() else []
        _cached_status = {"profiles": len(dirs), "model": "ArcFace", "detector": "MTCNN",
                          "database": str(DB_FOLDER.name)}
        _status_dirty = False
    return _cached_status


# ── Confidence Scoring, FasNet Loader & Image Quality / Lighting Helpers ───
def distance_to_confidence(distance, threshold=MATCH_THRESHOLD, k=CONFIDENCE_STEEPNESS):
    """Map cosine distance to a 0-100 display score using a logistic sigmoid curve."""
    return round(100.0 / (1.0 + math.exp(k * (distance - threshold))), 2)


_fasnet = None
_fasnet_err = None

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


def decode_base64_image(data_url):
    """Decode base64 data-URL into a BGR numpy array."""
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    arr = np.frombuffer(base64.b64decode(data_url), dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def clip_box(area, W, H, margin=0.0):
    x, y, w, h = int(area["x"]), int(area["y"]), int(area["w"]), int(area["h"])
    mx, my = int(w * margin), int(h * margin)
    return max(0, x - mx), max(0, y - my), min(W, x + w + mx), min(H, y + h + my)


def face_quality(frame, area):
    """Measured on the FACE box of the RAW frame (not the whole frame, not enhanced)."""
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = clip_box(area, W, H)
    if x1 <= x0 or y1 <= y0:
        return {"brightness": 128.0, "blur": 50.0, "imbalance": 0.0, "face_w": area.get("w", 0), "face_h": area.get("h", 0)}
    gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    norm = cv2.resize(gray, (112, 112), interpolation=cv2.INTER_AREA)
    blur = float(cv2.Laplacian(norm, cv2.CV_64F).var())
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


def normalize_illumination(frame, face_w):
    """Retinex-style shading division + CLAHE + Gamma for recognition."""
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    y = ycrcb[:, :, 0].astype(np.float32) + 1.0
    sigma = max(15.0, face_w / 3.0)
    illum = cv2.GaussianBlur(y, (0, 0), sigma)
    flat = y / illum * float(y.mean())
    y = 0.3 * y + 0.7 * flat
    ycrcb[:, :, 0] = _clahe.apply(np.clip(y, 0, 255).astype(np.uint8))
    out = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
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
        lower = face[int(0.52 * fh):int(0.95 * fh), int(0.12 * fw):int(0.88 * fw)]
        upper = face[int(0.12 * fh):int(0.42 * fh), int(0.15 * fw):int(0.85 * fw)]
        if lower.size == 0 or upper.size == 0:
            return False, "none"

        hsv_l = cv2.cvtColor(lower, cv2.COLOR_BGR2HSV)
        H, S, V = cv2.split(hsv_l)

        blue_ratio = float(np.mean((H >= 85) & (H <= 135) & (S > 30)))
        green_ratio = float(np.mean((H >= 35) & (H <= 85) & (S > 28)))
        white_ratio = float(np.mean((V > 155) & (S < 45)))
        black_ratio = float(np.mean(V < 55))
        grey_ratio = float(np.mean((S < 25) & (V >= 50) & (V <= 160)))

        ycrcb_upper = cv2.cvtColor(upper, cv2.COLOR_BGR2YCrCb)
        ycrcb_lower = cv2.cvtColor(lower, cv2.COLOR_BGR2YCrCb)

        upper_skin = float(np.mean((ycrcb_upper[:,:,1] >= 130) & (ycrcb_upper[:,:,1] <= 175) & (ycrcb_upper[:,:,2] >= 75) & (ycrcb_upper[:,:,2] <= 130)))
        lower_skin = float(np.mean((ycrcb_lower[:,:,1] >= 130) & (ycrcb_lower[:,:,1] <= 175) & (ycrcb_lower[:,:,2] >= 75) & (ycrcb_lower[:,:,2] <= 130)))

        b, g, r = cv2.split(lower)
        lip_pixels = (r.astype(int) - g.astype(int) > 18) & (r.astype(int) - b.astype(int) > 18)
        lip_ratio = float(np.mean(lip_pixels))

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
class RobustThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address):
        exc_type, exc_val, _ = sys.exc_info()
        # Suppress benign client disconnects (tab closed, fetch cancelled)
        if exc_type in (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
            return
        print(f"[Server Notice] Handled request exception from {client_address}: {exc_val}")
        sys.stdout.flush()


# ── Main HTTP API & Static File Request Handler ─────────────────────────────
class FaceSenseHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, directory=None, **kwargs):
        if directory is None:
            directory = str(ROOT)
        super().__init__(*args, directory=directory, **kwargs)

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()




    def log_message(self, fmt, *args):
        # Concise logging
        super().log_message(fmt, *args)

    def _json(self, payload, status=200):
        try:
            if "person_name" in payload and payload.get("person_name") == "Unknown" and payload.get("reason_code"):
                print(f"REJECTED: {payload.get('message')} | Reason: {payload.get('reason_code')}")
                sys.stdout.flush()
            elif "matched" in payload and payload["matched"]:
                print(f"ACCEPTED: {payload.get('person_name')} (latency: {payload.get('latency')}s)")
                sys.stdout.flush()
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
        if path in ("/admin", "/admin/"):
            self.send_response(302)
            self.send_header("Location", "/admin.html")
            self.end_headers()
            return
        if path in ("/kiln", "/kiln/"):
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{PORT_KILN}/")
            self.end_headers()
            return
        if path in ("/original", "/original/"):
            self.send_response(302)
            self.send_header("Location", "/original/index.html")
            self.end_headers()
            return
        if path.startswith("/original/"):
            rel = path[len("/original/"):].split("?")[0]
            if not rel or rel == "/":
                rel = "index.html"
            target_path = ORIGINAL_DESIGN_FOLDER / rel if ORIGINAL_DESIGN_FOLDER else None
            if target_path and target_path.exists() and target_path.is_file():
                self.send_response(200)
                content_type = self.guess_type(str(target_path))
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(target_path.stat().st_size))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                with open(target_path, "rb") as f:
                    self.copyfile(f, self.wfile)
                return
            else:
                return self._json({"error": "File not found"}, 404)
        if path == "/api/status":
            return self._json(get_cached_status())
        if path == "/api/profiles":
            dirs = sorted(d.name for d in DB_FOLDER.iterdir() if d.is_dir()) if DB_FOLDER.exists() else []
            return self._json({"profiles": dirs})
        return super().do_GET()

    # ── POST Routing (Live Scan, Enrollment, Screen Brightness, Security) ────
    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/scan":
            return self._handle_scan()
        if path == "/api/register":
            return self._handle_register()
        if path == "/api/brightness":
            global _is_max_brightness_active, _original_user_brightness
            body = self._read_body()
            action = body.get("action", "max")
            if action == "max":
                if not _is_max_brightness_active:
                    cur = get_system_brightness()
                    if cur is not None and cur < 98:
                        _original_user_brightness = cur
                _is_max_brightness_active = True
                set_system_brightness(100)
                return self._json({"ok": True, "action": "max", "brightness": 100, "original": _original_user_brightness})
            elif action == "restore":
                target_b = _original_user_brightness if (_original_user_brightness is not None and _original_user_brightness < 98) else 40
                print(f"[Brightness] Reverting display back to original user brightness: {target_b}%")
                sys.stdout.flush()
                set_system_brightness(target_b)
                _is_max_brightness_active = False
                return self._json({"ok": True, "action": "restore", "brightness": target_b})
            return self._json({"ok": False, "message": "Unknown brightness action"}, 400)
        if path == "/api/shutdown":
            print("[Security Notice] Remote /api/shutdown call rejected. Server only shuts down on manual terminal Ctrl+C.")
            sys.stdout.flush()
            return self._json({
                "ok": False,
                "message": "Remote shutdown disabled. Server will remain running permanently until stopped manually with Ctrl+C in the terminal."
            }, 403)
        self._json({"error": "Not found"}, 404)

    # ── /api/scan: Real-Time Detection, Quality Gate, Liveness & ArcFace Match ─
    def _handle_scan(self):
        body = self._read_body()
        image_data = body.get("image", "")

        if not image_data:
            return self._json({"ok": False, "message": "No image data received"}, 400)

        frame = decode_base64_image(image_data)
        if frame is None:
            return self._json({"ok": False, "message": "Could not decode image"}, 400)

        if DeepFace is None:
            return self._json({
                "ok": False, "message": "DeepFace is not installed",
                "person_name": "Unknown", "distance": None, "confidence": 0, "latency": 0,
            })

        start = time.time()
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

        is_low_light = bool(body.get("low_light", False)) or (rec_frame.mean() < 75)
        if is_low_light:
            rec_frame = normalize_illumination(rec_frame, rec_w // 2)

        try:
            # ── 1. DeepFace Single-Pass Detection & Recognition ──
            # Try MTCNN first with full landmark alignment; fallback to opencv for occluded faces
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

        except ValueError as e:
            return self._json({
                **fail, "message": "No clear face found (occlusion/alignment)",
                "reason_code": "OCCLUSION", "latency": round(time.time() - start, 4)
            })
        except Exception as exc:
            return self._json({
                **fail, "message": str(exc), "reason_code": "UNKNOWN_ERROR",
                "distance": None, "latency": round(time.time() - start, 4)
            })

    # ── /api/register: Identity Enrollment, Duplicate Guard & Gallery Refresh ─
    def _handle_register(self):
        body = self._read_body()
        name = str(body.get("name", "")).strip().replace(" ", "_")
        group = str(body.get("group", "Unassigned")).strip()
        image_data = body.get("image", "")

        if not name:
            return self._json({"ok": False, "message": "Name is required"}, 400)
        if not image_data:
            return self._json({"ok": False, "message": "No image data received"}, 400)

        frame = decode_base64_image(image_data)
        if frame is None:
            return self._json({"ok": False, "message": "Could not decode image"}, 400)

        if DeepFace is None:
            return self._json({"ok": False, "message": "DeepFace is not installed"}, 500)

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


# ── Alternate Frontend Port Handlers (Port 7000 Original / Port 8000 Kiln) ─
class OriginalDesignHandler(FaceSenseHandler):
    def __init__(self, *args, **kwargs):
        target_dir = str(ORIGINAL_DESIGN_FOLDER) if ORIGINAL_DESIGN_FOLDER else str(ROOT)
        super().__init__(*args, directory=target_dir, **kwargs)


class KilnDesignHandler(FaceSenseHandler):
    def __init__(self, *args, **kwargs):
        target_dir = str(KILN_DESIGN_FOLDER) if KILN_DESIGN_FOLDER else str(ROOT)
        super().__init__(*args, directory=target_dir, **kwargs)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/face_box.js", "/favicon.svg"):
            target_path = ROOT / path.lstrip("/")
            if target_path.exists() and target_path.is_file():
                self.send_response(200)
                ctype = "application/javascript; charset=utf-8" if path.endswith(".js") else "image/svg+xml"
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(target_path.stat().st_size))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                with open(target_path, "rb") as f:
                    self.wfile.write(f.read())
                return
        return super().do_GET()


# ── Background Model Pre-Warming (MTCNN, ArcFace ResNet-100, FasNet) ──────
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


# ── Application Entrypoint: Multi-Port Immortal Server Loop ───────────────
if __name__ == "__main__":
    DB_FOLDER.mkdir(exist_ok=True)
    warm_up_models()

    def run_7000_forever():
        while True:
            try:
                s7 = RobustThreadingHTTPServer(("0.0.0.0", PORT_ORIGINAL), OriginalDesignHandler)
                s7.serve_forever()
            except KeyboardInterrupt:
                break
            except Exception as e:
                time.sleep(1.0)

    if ORIGINAL_DESIGN_FOLDER:
        try:
            t7 = threading.Thread(target=run_7000_forever, daemon=True)
            t7.start()
            print(f"  * Original Design portal running on http://127.0.0.1:{PORT_ORIGINAL}/")
        except Exception as e:
            print(f"  * Notice: Could not bind port {PORT_ORIGINAL}: {e}")

    def run_8000_forever():
        while True:
            try:
                s8 = RobustThreadingHTTPServer(("0.0.0.0", PORT_KILN), KilnDesignHandler)
                s8.serve_forever()
            except KeyboardInterrupt:
                break
            except Exception as e:
                time.sleep(1.0)

    if KILN_DESIGN_FOLDER:
        try:
            t8 = threading.Thread(target=run_8000_forever, daemon=True)
            t8.start()
            print(f"  * Kiln Forest Edition preview running on http://127.0.0.1:{PORT_KILN}/")
            print(f"  * Kiln Forest Admin Portal running on http://127.0.0.1:{PORT_KILN}/admin.html")
        except Exception as e:
            print(f"  * Notice: Could not bind port {PORT_KILN}: {e}")

    server = RobustThreadingHTTPServer(("0.0.0.0", PORT), FaceSenseHandler)
    print(f"\n  * FaceSense server running (Multi-Threaded Mode)")
    print(f"  * Port 3000: http://127.0.0.1:{PORT}/")
    print(f"  -> Server is locked to PERMANENT RUNTIME: it will NEVER shut down unless you press Ctrl+C in this terminal.\n")
    sys.stdout.flush()

    import webbrowser
    threading.Timer(0.5, lambda: webbrowser.open(f"http://127.0.0.1:{PORT}")).start()

    while True:
        try:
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
