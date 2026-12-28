"""FaceSense Unified Test & Benchmark Suite
Consolidates latency benchmarking, liveness/anti-spoofing verification,
API round-trip checks, and continuous stress testing into a single script.

Usage:
    python test_suite.py --verify           # Test genuine identity verification via API
    python test_suite.py --spoof            # Test presentation attack spoof detection
    python test_suite.py --latency          # Benchmark internal model latencies (MTCNN, ArcFace)
    python test_suite.py --occlusion        # Benchmark occlusion (Glasses, Mask, Sunglasses, Beard)
    python test_suite.py --stress [minutes] # Run continuous stress testing (default: 5 min)
    python test_suite.py --all              # Run full suite
"""

import sys
import os
import time
import json
import base64
import urllib.request
from pathlib import Path
from datetime import datetime, timedelta

import cv2
import numpy as np

# ── Configuration & Target Endpoints ────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
DB_FOLDER = ROOT / "CASIA-Webface-Subset"
SERVER_URL = "http://127.0.0.1:3000/api/scan"


# ── Image Encoding & HTTP /api/scan Benchmark Helpers ───────────────────────
def encode_image(img_path):
    with open(img_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    ext = Path(img_path).suffix.lstrip(".").lower()
    if ext == "png":
        return f"data:image/png;base64,{b64}"
    return f"data:image/jpeg;base64,{b64}"


def post_scan(img_b64):
    payload = json.dumps({"image": img_b64}).encode("utf-8")
    req = urllib.request.Request(
        SERVER_URL, data=payload, headers={"Content-Type": "application/json"}
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        rtt = round(time.time() - t0, 4)
        return data, rtt
    except Exception as e:
        return {"error": str(e)}, round(time.time() - t0, 4)


# ── Benchmark 1: Genuine Enrolled Identity Verification ─────────────────────
def test_verify():
    print("\n--- 1. Genuine Identity Verification Benchmark ---")
    test_img = DB_FOLDER / "Harshal" / "Harshal_0001.jpg"
    if not test_img.exists():
        print(f"Test image not found at {test_img}")
        return False

    b64 = encode_image(test_img)
    data, rtt = post_scan(b64)

    print(f"  Target: {test_img.name}")
    print(f"  Network RTT: {rtt}s | Server Latency: {data.get('latency', 'N/A')}s")
    print(f"  Matched: {data.get('matched')} | Person: {data.get('person_name')}")
    print(f"  Confidence: {data.get('confidence')}% | Distance: {data.get('distance')}")

    liveness = data.get("liveness", {})
    print(f"  Liveness: is_real={liveness.get('is_real')} score={liveness.get('score')}")

    passed = data.get("matched") is True and data.get("person_name") == "Harshal"
    print(f"  >> Verification Test: {'PASSED' if passed else 'FAILED'}")
    return passed


# ── Benchmark 2: Presentation Attack / Replay Spoof Rejection ───────────────
def test_spoof():
    print("\n--- 2. Presentation Attack / Anti-Spoofing Benchmark ---")
    spoof_path = Path(r"C:\Users\harsh\.gemini\antigravity\brain\593b5ff7-ea7c-46cb-ba5e-6fa592fd17bd\.user_uploaded\media_1791307118553.png")
    if not spoof_path.exists():
        print(f"  Spoof attack test file not found at {spoof_path}")
        return False

    b64 = encode_image(spoof_path)
    data, rtt = post_scan(b64)

    print(f"  Target: Phone screen replay attack ({spoof_path.name})")
    print(f"  Network RTT: {rtt}s | Server Latency: {data.get('latency', 'N/A')}s")
    print(f"  Response: {data.get('message')}")
    print(f"  Reason Code: {data.get('reason_code')}")

    liveness = data.get("liveness", {})
    print(f"  Liveness: is_real={liveness.get('is_real')} score={liveness.get('score')}")

    blocked = data.get("reason_code") == "SPOOF_DETECTED" and liveness.get("is_real") is False
    print(f"  >> Spoof Attack Rejection: {'PASSED (Attack Blocked)' if blocked else 'FAILED'}")
    return blocked


# ── Benchmark 3: Internal Engine Latency Breakdown (MTCNN, ArcFace, FasNet) ─
def test_latency():
    print("\n--- 3. Core Engine Component Latency Benchmark ---")
    try:
        from deepface import DeepFace
        from deepface.modules import modeling
    except ImportError:
        print("  DeepFace not installed.")
        return

    test_img_path = DB_FOLDER / "Harshal" / "Harshal_0001.jpg"
    img = cv2.imread(str(test_img_path))
    if img is None:
        print("  Cannot load test image.")
        return

    # Measure MTCNN at 280px downscale
    h, w = img.shape[:2]
    scale = 280 / w
    downscaled = cv2.resize(img, (280, int(h * scale)))

    t0 = time.time()
    faces = DeepFace.extract_faces(downscaled, detector_backend="mtcnn", enforce_detection=False, anti_spoofing=False)
    t_mtcnn = time.time() - t0
    print(f"  [MTCNN Detector @ 280px]: {t_mtcnn:.4f}s")

    # Measure ArcFace matching
    t0 = time.time()
    res = DeepFace.find(img_path=downscaled, db_path=str(DB_FOLDER), model_name="ArcFace",
                        detector_backend="mtcnn", enforce_detection=False, silent=True, refresh_database=False)
    t_find = time.time() - t0
    print(f"  [ArcFace Database Search]: {t_find:.4f}s")

    # Measure FasNet
    fasnet = modeling.build_model("spoofing", "Fasnet")
    t0 = time.time()
    area = faces[0]["facial_area"]
    is_real, score = fasnet.analyze(downscaled, (area["x"], area["y"], area["w"], area["h"]))
    t_fas = time.time() - t0
    print(f"  [FasNet Liveness Model]:  {t_fas:.4f}s")
    print(f"  Total Pipeline Time:      {t_find + t_fas:.4f}s")


# ── Benchmark 4: Continuous Multi-Profile Load & Stress Test ────────────────
def run_stress(duration_minutes=5):
    print(f"\n--- 4. Continuous Verification Stress Test ({duration_minutes} minutes) ---")
    images = list(DB_FOLDER.glob("*/*.jpg"))
    if not images:
        print("  No database images found.")
        return

    end_time = datetime.now() + timedelta(minutes=duration_minutes)
    total_scans = 0
    total_latency = 0.0
    passed_scans = 0

    print(f"  Running continuous requests across {len(images)} enrolled profiles until {end_time.strftime('%H:%M:%S')}...")
    while datetime.now() < end_time:
        for p in images:
            b64 = encode_image(p)
            data, rtt = post_scan(b64)
            total_scans += 1
            lat = data.get("latency", rtt)
            total_latency += lat
            if data.get("matched"):
                passed_scans += 1

            if total_scans % 10 == 0:
                avg_lat = total_latency / total_scans
                acc = (passed_scans / total_scans) * 100
                print(f"    Scans: {total_scans:>4} | Avg Latency: {avg_lat:.3f}s | Success Rate: {acc:.1f}%")

    avg_lat = total_latency / max(1, total_scans)
    print(f"\n  Stress Test Summary:")
    print(f"    Total Scans:    {total_scans}")
    print(f"    Average Latency: {avg_lat:.4f}s")
    print(f"    Success Rate:    {(passed_scans / max(1, total_scans)) * 100:.2f}%")


# ── Benchmark 5: Occlusion & Appearance Robustness Suite ────────────────────
def test_occlusion():
    print("\n--- 5. Occlusion & Variation Benchmark (Glasses, Masks, Sunglasses, Beards) ---")
    h_dir = DB_FOLDER / "Harshal"
    
    # Helper to find any file matching pattern
    def find_file(pattern):
        matches = list(h_dir.glob(pattern))
        return matches[0] if matches else None

    test_cases = [
        ("Black Eyeglasses", find_file("*glasses_black*.jpg")),
        ("Wireframe Glasses", find_file("*glasses_wire*.jpg")),
        ("Surgical Mask", find_file("*mask_blue*.jpg")),
        ("Sunglasses", find_file("*sunglasses*.jpg")),
        ("Beard / Stubble", find_file("*beard*.jpg")),
    ]
    all_passed = True
    for label, path in test_cases:
        if path is None or not path.exists():
            print(f"  [{label}]: Test image matching not found in {h_dir}")
            all_passed = False
            continue
        img_b64 = encode_image(path)
        data, rtt = post_scan(img_b64)
        matched = data.get("matched", False)
        person = data.get("person_name")
        conf = data.get("confidence", 0)
        dist = data.get("distance")
        status = "PASSED" if (matched and person == "Harshal") else "FAILED"
        if status == "FAILED": all_passed = False
        print(f"  [{label:<18}] -> Matched: {matched!s:<5} | Person: {person} | Conf: {conf}% | Dist: {dist} | RTT: {rtt}s >> {status}")

    print(f"  >> Occlusion Verification Benchmark: {'PASSED' if all_passed else 'FAILED'}")
    return all_passed


# ── CLI Runner Entrypoint ───────────────────────────────────────────────────
if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or "--help" in args:
        print(__doc__)
        sys.exit(0)

    if "--verify" in args:
        test_verify()
    if "--spoof" in args:
        test_spoof()
    if "--latency" in args:
        test_latency()
    if "--occlusion" in args:
        test_occlusion()
    if "--stress" in args:
        mins = 5
        try:
            idx = args.index("--stress")
            if idx + 1 < len(args) and args[idx + 1].isdigit():
                mins = int(args[idx + 1])
        except Exception:
            pass
        run_stress(mins)
    if "--all" in args:
        test_verify()
        test_spoof()
        test_latency()
        test_occlusion()
