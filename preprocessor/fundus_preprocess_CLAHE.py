"""
Fundus preprocessing (CLAHE + large square crop, PNG):
- Trim black/white bars
- Detect fundus circle (HoughCircles; fallback to center+radius)
- Crop square around the circle (no aspect distortion)
- Apply CLAHE (Lab L-channel by default) to fix illumination inconsistency
- Output a larger square (default 1024x1024) so you can downscale in training
- Save as PNG (lossless)

Toggleable options:
- USE_LAB_CLAHE (recommended) or USE_GREEN_CLAHE
"""

import cv2
import numpy as np
from pathlib import Path

# --------------------
# Config
# --------------------
DEL_PADDING_RATIO   = 0.02     # for removing borders
CROP_PADDING_RATIO  = 0.02     # extra margin around circle before crop

THRESH_LOW          = 7        # border trimming thresholds (sum of pixel ints)
THRESH_HIGH         = 180

MIN_RADIUS_RATIO    = 0.33     # Hough radius bounds as fraction of min(h,w)
MAX_RADIUS_RATIO    = 0.60

# Output size (large so you can resize later during training)
OUTPUT_SIZE         = 256     # e.g., 1024; set None to keep native cropped size

# CLAHE parameters
USE_LAB_CLAHE       = True     # recommended for fundus
USE_GREEN_CLAHE     = False    # alternative: CLAHE on green channel
CLAHE_CLIP          = 2.0      # 2.0–3.0 common
CLAHE_TILE          = (8, 8)   # 8x8 or 16x16 for stronger local equalization

# I/O
INPUT_ROOT  = Path(r"Glaucoma-datasets/combined/original")
OUTPUT_ROOT = Path(r"Glaucoma-datasets/combined/preprocessed_CLAHE")

EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


# --------------------
# Core helpers
# --------------------
def del_black_or_white(img):
    """Remove black/white bars around fundus by scanning for meaningful content."""
    if img.ndim == 2:
        img = np.expand_dims(img, axis=-1)

    h, w = img.shape[:2]
    left, right, top, bottom = 0, w, h, 0
    pad = int(min(h, w) * DEL_PADDING_RATIO)

    # columns
    for i in range(w):
        col = img[:, i, :]
        s = np.sum(col)
        if THRESH_LOW * col.size < s < THRESH_HIGH * col.size:
            left = max(0, i - pad)
            break

    for i in range(w - 1, -1, -1):
        col = img[:, i, :]
        s = np.sum(col)
        if THRESH_LOW * col.size < s < THRESH_HIGH * col.size:
            right = min(w, i + pad)
            break

    # rows
    for i in range(h):
        row = img[i, :, :]
        s = np.sum(row)
        if THRESH_LOW * row.size < s < THRESH_HIGH * row.size:
            bottom = max(0, i - pad)
            break

    for i in range(h - 1, -1, -1):
        row = img[i, :, :]
        s = np.sum(row)
        if THRESH_LOW * row.size < s < THRESH_HIGH * row.size:
            top = min(h, i + pad)
            break

    return img[bottom:top, left:right, :]


def detect_xyr(img):
    """Detect fundus circle (x,y,r). Fallback to center+radius from midline intensity."""
    h, w = img.shape[:2]
    min_dim = min(h, w)
    min_r = round(min_dim * MIN_RADIUS_RATIO)
    max_r = round(min_dim * MAX_RADIUS_RATIO)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1, minDist=450,
        param1=120, param2=32,
        minRadius=min_r, maxRadius=max_r
    )

    if circles is not None and circles.shape[1] > 0:
        x, y, r = np.round(circles[0, 0]).astype(int)
        return True, x, y, r

    # Fallback: assume center, estimate radius from middle row brightness spread
    x, y = w // 2, h // 2
    row_sum = img[h // 2, :, :].sum(1)
    r = int((row_sum > row_sum.mean() / 12).sum() / 2)
    return False, x, y, r


def crop_square_around_circle(img, x, y, r, out_size=None):
    """Crop square around circle with small padding; optional resize to out_size x out_size."""
    h, w = img.shape[:2]
    pad = int(min(h, w) * CROP_PADDING_RATIO)

    left   = max(0, x - r - pad)
    right  = min(w, x + r + pad)
    bottom = max(0, y - r - pad)
    top    = min(h, y + r + pad)

    cropped = img[bottom:top, left:right]

    if out_size is not None:
        # Downscale → INTER_AREA; moderate upscale → INTER_CUBIC is nicer
        interp = cv2.INTER_AREA if (cropped.shape[0] >= out_size and cropped.shape[1] >= out_size) else cv2.INTER_CUBIC
        cropped = cv2.resize(cropped, (out_size, out_size), interpolation=interp)

    return cropped


# --------------------
# CLAHE variants
# --------------------
def clahe_lab(img_bgr, clip=CLAHE_CLIP, tile=CLAHE_TILE):
    """CLAHE on L channel in Lab color space (recommended for medical fundus)."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=tile)
    L_eq = clahe.apply(L)
    lab_eq = cv2.merge((L_eq, A, B))
    out = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)
    return out


def clahe_green(img_bgr, clip=CLAHE_CLIP, tile=CLAHE_TILE):
    """CLAHE on green channel (common in retina work); then recombine."""
    b, g, r = cv2.split(img_bgr)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=tile)
    g_eq = clahe.apply(g)
    return cv2.merge((b, g_eq, r))


# --------------------
# Pipeline
# --------------------
def preprocess_one(in_path: Path, out_path: Path, out_size=OUTPUT_SIZE) -> bool:
    """Run full preprocess for a single file; write PNG."""
    img = cv2.imread(str(in_path))
    if img is None:
        raise RuntimeError(f"Failed to read: {in_path}")

    # 1) trim black/white bars
    img = del_black_or_white(img)

    # skip tiny images
    if min(img.shape[:2]) < 100:
        return False

    # 2) limit size for Hough speed (optional)
    if out_size is not None:
        max_side_for_hough = max(2 * out_size, 1024)  # keep reasonable
    else:
        max_side_for_hough = 2048
    min_dim = min(img.shape[:2])
    if min_dim > max_side_for_hough:
        scale = max_side_for_hough / float(min_dim)
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    # 3) detect fundus circle
    _, x, y, r = detect_xyr(img)

    # 4) crop square around circle (no stretching) and resize to large OUTPUT_SIZE
    img = crop_square_around_circle(img, x, y, r, out_size=out_size)

    # 5) CLAHE
    if USE_LAB_CLAHE:
        img = clahe_lab(img)
    elif USE_GREEN_CLAHE:
        img = clahe_green(img)
    # else: keep as-is

    # 6) PNG save (lossless)
    out_path = out_path.with_suffix(".png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_path), img)  # PNG is lossless by default
    return bool(ok)


def process_tree(input_root: Path, output_root: Path, exts=EXTS, out_size=OUTPUT_SIZE):
    count_ok = count_skip = count_err = 0
    for in_fp in input_root.rglob("*"):
        if in_fp.is_dir() or in_fp.suffix.lower() not in exts:
            continue
        rel = in_fp.relative_to(input_root)
        out_fp = output_root / rel
        try:
            saved = preprocess_one(in_fp, out_fp, out_size=out_size)
            if saved:
                count_ok += 1
                print(f"✅ {rel}")
            else:
                count_skip += 1
                print(f"⚠️  Skipped (too small): {rel}")
        except Exception as e:
            count_err += 1
            print(f"❌ {rel} :: {e}")

    print(f"\nDone. Saved: {count_ok}, Skipped: {count_skip}, Errors: {count_err}")


if __name__ == "__main__":
    process_tree(INPUT_ROOT, OUTPUT_ROOT, out_size=OUTPUT_SIZE)
