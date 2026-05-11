#!/usr/bin/env python
# coding: utf-8
"""
Full Hybrid Preprocessing: Ben Graham (no mask, border-trim) + CLAHE

Input : ../Glaucoma-datasets/combined/original
Output: ../Glaucoma-datasets/combined/hybrid_bengraham_clahe
Config: sigma=16, alpha=5, CLAHE clipLimit=2.0, tileGridSize=(8,8)
"""

import cv2, os
import numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# -----------------------------
# Configurations
# -----------------------------
INPUT_ROOT  = Path(r"E:\Project_RSBP\Glaucoma-datasets\combined\original")
BASE_OUTPUT = Path(r"E:\Project_RSBP\Glaucoma-datasets\combined\hybrid_bengraham_clahe")

OUTPUT_SIZE = 256           # resize target (match your training size)
SIGMA       = 16            # Gaussian blur radius (Ben Graham)
ALPHA       = 5.0           # contrast gain (Ben Graham)
THRESH      = 7             # black-border threshold
NUM_WORKERS = 8             # adjust to your CPU cores

# CLAHE parameters
CLIP_LIMIT  = 2.0
TILE_GRID   = (8, 8)

EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")

# -----------------------------
# Border Trimming
# -----------------------------
def trim_borders(img_bgr, thresh=THRESH):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img_bgr
    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    pad = int(0.02 * min(img_bgr.shape[:2]))
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(img_bgr.shape[1], x + w + pad)
    y2 = min(img_bgr.shape[0], y + h + pad)
    return img_bgr[y1:y2, x1:x2]

# -----------------------------
# Ben Graham (no mask)
# -----------------------------
def ben_graham_nomask(img_bgr, sigma=SIGMA, alpha=ALPHA):
    img_bgr = trim_borders(img_bgr)
    blur = cv2.GaussianBlur(img_bgr, (0, 0), sigmaX=sigma)
    norm = cv2.addWeighted(img_bgr, alpha, blur, -alpha, 128)
    norm = np.clip(norm, 0, 255).astype(np.uint8)
    return norm

# -----------------------------
# CLAHE (LAB mode)
# -----------------------------
def apply_clahe_lab(img_bgr):
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=CLIP_LIMIT, tileGridSize=TILE_GRID)
    l_eq = clahe.apply(l)
    merged = cv2.merge((l_eq, a, b))
    out_bgr = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    return out_bgr

# -----------------------------
# Combined Hybrid Preprocessing
# -----------------------------
def hybrid_bengraham_clahe(img_bgr):
    img_bgr = ben_graham_nomask(img_bgr)
    img_bgr = apply_clahe_lab(img_bgr)
    return img_bgr

# -----------------------------
# Single-file Processing
# -----------------------------
def process_one(in_fp: Path, out_fp: Path):
    try:
        img = cv2.imread(str(in_fp))
        if img is None:
            print(f"⚠️  Cannot read {in_fp}")
            return False
        img = hybrid_bengraham_clahe(img)
        if OUTPUT_SIZE:
            img = cv2.resize(img, (OUTPUT_SIZE, OUTPUT_SIZE), interpolation=cv2.INTER_AREA)
        out_fp.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_fp.with_suffix(".png")), img)
        return True
    except Exception as e:
        print(f"❌ {in_fp}: {e}")
        return False

# -----------------------------
# Directory Traversal
# -----------------------------
def process_tree(input_root: Path, output_root: Path):
    in_files = [p for p in input_root.rglob("*") if p.suffix.lower() in EXTS]
    print(f"Found {len(in_files)} fundus images in {input_root}")

    count_ok = count_err = 0
    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as ex:
        futs = {}
        for in_fp in in_files:
            rel = in_fp.relative_to(input_root)
            out_fp = output_root / rel
            futs[ex.submit(process_one, in_fp, out_fp)] = rel

        for fut in as_completed(futs):
            rel = futs[fut]
            ok = fut.result()
            if ok:
                count_ok += 1
                print(f"✅ {rel}")
            else:
                count_err += 1
                print(f"⚠️  Failed: {rel}")

    print(f"\nDone! Saved={count_ok}, Failed={count_err}, Output={output_root}")

# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    process_tree(INPUT_ROOT, BASE_OUTPUT)
