"""
Fundus preprocessing (Ben Graham + large square crop, PNG):
- Trim black/white bars
- Detect fundus circle (HoughCircles; fallback to center+radius)
- Crop square around the circle (no aspect distortion)
- Apply Ben Graham preprocessing for illumination normalization
- Output a larger square (default 1024x1024) so you can downscale in training
- Save as PNG (lossless)

Tunable options:
- BG_SIGMA (Gaussian blur σ)
- BG_ALPHA (contrast factor)
- BG_RADIUS (circle mask radius fraction)
"""

import cv2
import numpy as np
from pathlib import Path

# --------------------
# Config
# --------------------
DEL_PADDING_RATIO   = 0.02
CROP_PADDING_RATIO  = 0.02

THRESH_LOW          = 7
THRESH_HIGH         = 180

MIN_RADIUS_RATIO    = 0.33
MAX_RADIUS_RATIO    = 0.60

OUTPUT_SIZE         = 256   # e.g., 1024

# Ben Graham params
BG_SIGMA            = 14     # blur radius
BG_ALPHA            = 4.5    # contrast gain (img*α - blur*α + 128)
BG_MASK_RADIUS_FRAC = 0.96   # mask fraction (0.9–0.97 typical)
BG_RADIUS           = 300    # for scale normalization (optional)

# I/O
INPUT_ROOT  = Path(r"Glaucoma-datasets\combined\original")
OUTPUT_ROOT = Path(r"Glaucoma-datasets\combined\HPO_bengraham")

EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


# --------------------
# Border trimming & circle detection
# --------------------
def del_black_or_white(img):
    if img.ndim == 2:
        img = np.expand_dims(img, axis=-1)
    h, w = img.shape[:2]
    left, right, top, bottom = 0, w, h, 0
    pad = int(min(h, w) * DEL_PADDING_RATIO)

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
    # fallback
    x, y = w // 2, h // 2
    row_sum = img[h // 2, :, :].sum(1)
    r = int((row_sum > row_sum.mean() / 12).sum() / 2)
    return False, x, y, r


def crop_square_around_circle(img, x, y, r, out_size=None):
    h, w = img.shape[:2]
    pad = int(min(h, w) * CROP_PADDING_RATIO)
    left   = max(0, x - r - pad)
    right  = min(w, x + r + pad)
    bottom = max(0, y - r - pad)
    top    = min(h, y + r + pad)
    cropped = img[bottom:top, left:right]
    if out_size is not None:
        interp = cv2.INTER_AREA if (cropped.shape[0] >= out_size and cropped.shape[1] >= out_size) else cv2.INTER_CUBIC
        cropped = cv2.resize(cropped, (out_size, out_size), interpolation=interp)
    return cropped


# --------------------
# Ben Graham preprocessing
# --------------------
def ben_graham(img_bgr, sigma=BG_SIGMA, alpha=BG_ALPHA,
               radius=BG_RADIUS, mask_frac=BG_MASK_RADIUS_FRAC):
    """Ben Graham illumination normalization (no size rescale)."""
    # --- REMOVE automatic scaling ---
    # h, w = img_bgr.shape[:2]
    # min_dim = min(h, w)
    # scale = radius / (min_dim / 2)
    # if abs(scale - 1.0) > 0.05:
    #     img_bgr = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    blur = cv2.GaussianBlur(img_bgr, (0, 0), sigmaX=sigma)
    norm = cv2.addWeighted(img_bgr, alpha, blur, -alpha, 128)
    mask = np.zeros_like(norm[:, :, 0])
    cv2.circle(mask, (norm.shape[1]//2, norm.shape[0]//2),
               int(min(norm.shape[:2]) * mask_frac / 2), 255, -1)
    norm[mask == 0] = 0
    norm = np.clip(norm, 0, 255).astype(np.uint8)
    return norm



# --------------------
# Pipeline
# --------------------
def preprocess_one(in_path: Path, out_path: Path, out_size=OUTPUT_SIZE) -> bool:
    img = cv2.imread(str(in_path))
    if img is None:
        raise RuntimeError(f"Failed to read: {in_path}")

    img = del_black_or_white(img)
    if min(img.shape[:2]) < 100:
        return False

    # Resize before Hough
    if out_size is not None:
        max_side_for_hough = max(2 * out_size, 1024)
    else:
        max_side_for_hough = 2048
    min_dim = min(img.shape[:2])
    if min_dim > max_side_for_hough:
        scale = max_side_for_hough / float(min_dim)
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    _, x, y, r = detect_xyr(img)
    img = crop_square_around_circle(img, x, y, r, out_size=out_size)

    # --- Ben Graham preprocessing here ---
    img = ben_graham(img)

    # Save PNG
    out_path = out_path.with_suffix(".png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_path), img)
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
