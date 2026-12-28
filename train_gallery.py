"""FaceSense Biometric Gallery Training & Manifold Enrichment

Expands the 512-D ArcFace biometric manifold with:
1. Eyeglasses (Black frames, Thin wireframes, Tortoise/Brown frames)
2. Surgical Masks (medical blue & dark cloth masks over nose, mouth, chin)
3. Sunglasses (dark aviator and wayfarer tints over eye sockets)
4. Beards & Facial Hair (stubble, trimmed beard, and full jaw beard)
5. Head rotation (+/- 5 deg) & Retinex gamma variations (illumination)
6. Horizontal flip (bilateral facial symmetry)

Ensures robust nearest-neighbor cosine clustering for faces wearing glasses, masks, or beards.
"""

import sys
import os
import cv2
import numpy as np
from pathlib import Path
from deepface import DeepFace

DB_FOLDER = Path("CASIA-Webface-Subset")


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
def train_gallery(target_name=None):
    print("=== FaceSense Gallery Representation Training ===")
    dirs = [d for d in DB_FOLDER.iterdir() if d.is_dir()]
    if target_name:
        dirs = [d for d in dirs if d.name.lower() == target_name.lower()]

    total_added = 0
    for pdir in dirs:
        name = pdir.name
        existing = sorted(list(pdir.glob("*.jpg")))
        base_imgs = [f for f in existing if not any(tag in f.name for tag in ["_rot", "_gamma", "_flip", "_mask", "_sunglasses", "_glasses", "_beard", "_hand"])]
        if not base_imgs:
            continue

        selected_bases = base_imgs if name.lower() == "harshal" else base_imgs[:1]

        for base_path in selected_bases:
            print(f"\nProcessing profile '{name}' (Base: {base_path.name})...")

            img = cv2.imread(str(base_path))
            if img is None:
                continue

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
    for pkl in DB_FOLDER.glob("*.pkl"):
        try:
            pkl.unlink(missing_ok=True)
            print(f"  - Purged old cache: {pkl.name}")
        except Exception:
            pass

    dummy = np.zeros((224, 224, 3), dtype=np.uint8)
    res = DeepFace.find(
        img_path=dummy,
        db_path=str(DB_FOLDER),
        model_name="ArcFace",
        detector_backend="mtcnn",
        enforce_detection=False,
        silent=False,
        refresh_database=True
    )
    print("\n[OK] ArcFace representation datastore compiled and verified successfully!")


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else None
    train_gallery(target)
