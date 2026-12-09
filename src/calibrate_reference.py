"""
calibrate_reference.py
======================
Reference-coin calibration for the Euro Coin Detection System.

Processes the 8 labeled single-coin images in `reference_set/`:
  1. Segments each coin using bilateral denoising, inverted adaptive Gaussian
     thresholding (robust to uneven paper illumination), morphological closing,
     and contour solidity filtering.
  2. Fits an ellipse (`cv2.fitEllipse`) to extract geometry (cx, cy, a, b, angle).
  3. Samples median CIELAB and HSV color descriptors inside two concentric zones:
       - Inner core  : r_norm < 0.55
       - Outer ring  : 0.60 <= r_norm <= 0.90
     Using the median suppresses metallic specular glare.
  4. Computes CIE76 Delta E between core and ring and saves all features to
     `config/reference_features.json`.

Usage:
  python -m src.calibrate_reference
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# Official physical coin specifications from the European Central Bank
COIN_SPECS = {
    "2euro":  {"denomination": 2.00, "diameter_mm": 25.75, "material": "bimetallic"},
    "1euro":  {"denomination": 1.00, "diameter_mm": 23.25, "material": "bimetallic"},
    "50cent": {"denomination": 0.50, "diameter_mm": 24.25, "material": "nordic_gold"},
    "20cent": {"denomination": 0.20, "diameter_mm": 22.25, "material": "nordic_gold"},
    "10cent": {"denomination": 0.10, "diameter_mm": 19.75, "material": "nordic_gold"},
    "5cent":  {"denomination": 0.05, "diameter_mm": 21.25, "material": "copper_steel"},
    "2cent":  {"denomination": 0.02, "diameter_mm": 18.75, "material": "copper_steel"},
    "1cent":  {"denomination": 0.01, "diameter_mm": 16.25, "material": "copper_steel"},
}

ANCHOR_DIAMETER_MM = COIN_SPECS["2euro"]["diameter_mm"]  # 25.75 mm


def segment_reference_coin(img_bgr: np.ndarray) -> Optional[dict]:
    """
    Isolate the single coin in a reference image and fit an ellipse.

    Adaptive Gaussian thresholding is used instead of a global Otsu threshold so
    soft illumination gradients across the white paper background do not split
    the image into dark/light halves.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    filtered = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)

    thresh = cv2.adaptiveThreshold(
        filtered,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,  # Coins are darker than the white table -> foreground = 255
        blockSize=51,           # Large odd window to span coin rim without picking up paper grain
        C=10,                   # Offset subtracted from local mean to ignore faint shadows
    )

    # Morphological closing fills internal engraving gaps and specular highlights
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    candidates = []
    for c in contours:
        area = cv2.contourArea(c)
        if 8_000 < area < 100_000:
            hull_area = cv2.contourArea(cv2.convexHull(c))
            # Solidity = area / convex_hull_area; rejects jagged or hollow non-coin blobs
            solidity = area / hull_area if hull_area > 0 else 0.0
            if solidity > 0.80:
                candidates.append((c, area))

    if not candidates:
        return None

    best = max(candidates, key=lambda x: x[1])[0]  # Pick the largest valid solid contour
    if len(best) < 5:  # cv2.fitEllipse requires at least 5 points mathematically
        return None

    (cx, cy), (ax1, ax2), angle = cv2.fitEllipse(best)
    
    # Reject elongated ellipses (shadows, paper edges, merged regions)
    ratio = min(ax1, ax2) / max(ax1, ax2)
    if ratio < 0.75:
        return None
    
    return {
        "cx": float(cx),
        "cy": float(cy),
        # fitEllipse returns full diameters (ax1, ax2); divide by 2 for semi-axes
        "a": float(max(ax1, ax2) / 2.0),
        "b": float(min(ax1, ax2) / 2.0),
        "angle": float(angle),
    }


def sample_concentric_zones(
    img_lab: np.ndarray,
    img_hsv: np.ndarray,
    cx: float,
    cy: float,
    a: float,
    b: float,
) -> dict:
    """
    Sample median CIELAB and HSV color descriptors in two concentric zones:
    inner core (r_norm < 0.55) and outer ring (0.60 <= r_norm <= 0.90).
    """
    h, w = img_lab.shape[:2]
    r0, c0 = int(max(0, cy - a)), int(max(0, cx - a))
    r1, c1 = int(min(h, cy + a)), int(min(w, cx + a))

    col_grid, row_grid = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1))
    # Normalized elliptical distance (0 = center, 1 = coin rim)
    r_norm = np.hypot((col_grid - cx) / a, (row_grid - cy) / b)

    lab_patch = img_lab[r0:r1, c0:c1]
    hsv_patch = img_hsv[r0:r1, c0:c1]

    def _stats(mask: np.ndarray) -> dict:
        lab_pix = lab_patch[mask]
        hsv_pix = hsv_patch[mask]
        if len(lab_pix) == 0:
            return {"L": 0.0, "a_star": 0.0, "b_star": 0.0, "H": 0.0, "S": 0.0}
        return {
            # Median ignores metallic specular highlights that would skew the mean
            "L": float(np.median(lab_pix[:, 0])),
            "a_star": float(np.median(lab_pix[:, 1])),
            "b_star": float(np.median(lab_pix[:, 2])),
            "H": float(np.median(hsv_pix[:, 0])),
            "S": float(np.median(hsv_pix[:, 1])),
        }

    # Leave a [0.55, 0.60] gap across the bimetallic seam and exclude >0.90 near the rim
    inner = _stats(r_norm < 0.55)
    outer = _stats((r_norm >= 0.60) & (r_norm <= 0.90))

    # CIE76 Delta E: Euclidean distance in Lab space between core and ring
    delta_e = math.sqrt(
        (inner["L"] - outer["L"]) ** 2
        + (inner["a_star"] - outer["a_star"]) ** 2
        + (inner["b_star"] - outer["b_star"]) ** 2
    )
    return {"inner_core": inner, "outer_ring": outer, "delta_e": round(delta_e, 4)}


def calibrate_all(ref_dir: str, output_path: str) -> dict:
    """Extract reference features for all 8 Euro denominations and save to JSON."""
    ref_path = Path(ref_dir)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    features = {}
    for coin_key, spec in COIN_SPECS.items():
        img_file = ref_path / f"{coin_key}.jpg"
        img_bgr = cv2.imread(str(img_file)) if img_file.exists() else None
        if img_bgr is None:
            print(f"[WARNING] Missing or unreadable {img_file} — skipping {coin_key}")
            continue

        seg = segment_reference_coin(img_bgr)
        if seg is None:
            print(f"[WARNING] Segmentation failed for {coin_key}")
            continue

        # OpenCV 8-bit Lab packs L* in [0,255] and shifts a*,b* by +128; rescale to standard Lab
        img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
        img_lab[:, :, 0] *= 100.0 / 255.0  # L*: [0, 255] -> [0, 100]
        img_lab[:, :, 1] -= 128.0          # a*: [0, 255] -> [-128, 127]
        img_lab[:, :, 2] -= 128.0          # b*: [0, 255] -> [-128, 127]
        img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

        zones = sample_concentric_zones(
            img_lab, img_hsv, seg["cx"], seg["cy"], seg["a"], seg["b"]
        )

        features[coin_key] = {
            "denomination": spec["denomination"],
            "diameter_mm": spec["diameter_mm"],
            "material": spec["material"],
            "diameter_ratio": round(spec["diameter_mm"] / ANCHOR_DIAMETER_MM, 6),
            "semi_major_px": round(seg["a"], 2),
            "inner_core": zones["inner_core"],
            "outer_ring": zones["outer_ring"],
            "delta_e": zones["delta_e"],
        }
        print(f"  [{coin_key:>7}]  a={seg['a']:.1f}px  delta_e={zones['delta_e']:.2f}")

    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(features, fh, indent=2)
    print(f"\nSaved reference features → {out_path}")
    return features


if __name__ == "__main__":
    import argparse

    project_root = Path(__file__).resolve().parent.parent
    os.chdir(project_root)

    parser = argparse.ArgumentParser(description="Euro Coin Reference Calibration")
    parser.add_argument("--ref_dir", default="coin_dataset/reference_set")
    parser.add_argument("--output", default="config/reference_features.json")
    args = parser.parse_args()

    print("=" * 60)
    print("Euro Coin Reference Calibration")
    print("=" * 60)
    calibrate_all(ref_dir=args.ref_dir, output_path=args.output)
