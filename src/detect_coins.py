"""
detect_coins.py
===============
Traditional Computer Vision module for locating Euro coins and fitting ellipses.

Pipeline:
  1. Preprocessing:
       - Median + bilateral filtering suppresses high-ISO sensor grain without
         blurring coin boundaries.
       - CLAHE recovers low-contrast coins on dark surfaces.
       - Dual-channel Sobel gradients combine enhanced luminance (`gray_eq`) and
         HSV Saturation (`sat_eq`) so pale coins on matching-brightness paper or
         coins in cast shadow still preserve crisp rim edges.
  2. Multi-pass Hough Circle Transform (`HOUGH_GRADIENT_ALT`):
       - Pass 1 (denoised gray) & Pass 2 (CLAHE gray): fronto-parallel & dark scenes.
       - Pass 3 (CLAHE HSV Saturation): recovers metallic coins whose luminance
         matches a neutral gray/beige table.
       - Pass 4 (vertically stretched CLAHE gray, 1.35x): restores circularity for
         obliquely tilted coins (~40 deg pitch -> b/a ≈ 0.74).
  3. Radial-Spoke Ellipse Fitting (`cv2.fitEllipse`):
       - Traces 48 radial spokes around each Hough proposal, locates the strongest
         gradient peak near the expected boundary, and fits an ellipse.
  4. Verification & Non-Maximum Suppression (NMS):
       - Checks radial gradient alignment (rejects cloth stripes and wood grain)
         and CIELAB foreground-vs-background contrast (`delta_e_bg`), allowing
         partially occluded or shadowed rims (`edge_frac >= 0.46`) when color
         contrast is clear (`delta_e_bg >= 10.0`).
       - Suppresses nested inner cores via Intersection-over-Smaller-Ellipse (IoS) NMS.

Usage:
  python -m src.detect_coins
  python -m src.detect_coins --image coin_dataset/target_set/image_85.jpg
  python -m src.detect_coins --input_dir coin_dataset/target_set --output_dir output
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

_PALETTE = [
    (0, 255, 0), (0, 165, 255), (255, 255, 0), (0, 255, 255),
    (255, 0, 255), (0, 128, 255), (255, 128, 0), (128, 255, 0),
]

# Perspective stretch factor compensating for oblique camera pitch (~40 deg)
_OBLIQUE_SCALE_Y = 1.35


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def preprocess_image(img_bgr: np.ndarray) -> dict:
    """
    Denoise, enhance luminance and saturation, and precompute multi-channel Sobel
    gradient and CIELAB fields.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) # Checks how much luminosity a pixel has
    sat = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)[:, :, 1] # Checks how much colorful a pixel is (better when the background is darker)

    # Light median (k=3) removes sensor speckle without erasing thin coin rims
    denoised = cv2.bilateralFilter(cv2.medianBlur(gray, 3), d=7, sigmaColor=45, sigmaSpace=45)
    gray_blur = cv2.GaussianBlur(denoised, (5, 5), 1.0)

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)) # Higher ClipLimit would amplify noise and and Lower would not highlight enough the coins. For the TileGridSize, the more blocks, the more local highlights (more noise aswell)
    gray_eq = cv2.GaussianBlur(clahe.apply(denoised), (5, 5), 1.0)

    # Smooth saturation strongly (k=5 + blur) before CLAHE so color speckle does not hide rims
    sat_smooth = cv2.GaussianBlur(
        cv2.bilateralFilter(cv2.medianBlur(sat, 5), d=7, sigmaColor=45, sigmaSpace=45),
        (5, 5),
        1.0,
    )
    sat_eq = cv2.GaussianBlur(clahe.apply(sat_smooth), (5, 5), 1.0)

    # Combine luminance and saturation Sobel gradients (strongest local cue wins)
    gx_g = cv2.Sobel(gray_eq, cv2.CV_32F, 1, 0, ksize=3) / 4.0 # The /4.0 is to normalize since the kernel Sobel 3x3 has a sum of positive wieghts of 4.
    gy_g = cv2.Sobel(gray_eq, cv2.CV_32F, 0, 1, ksize=3) / 4.0
    gm_g = np.hypot(gx_g, gy_g) # Magnitude of the gradient 

    gx_s = cv2.Sobel(sat_eq, cv2.CV_32F, 1, 0, ksize=3) / 4.0
    gy_s = cv2.Sobel(sat_eq, cv2.CV_32F, 0, 1, ksize=3) / 4.0
    gm_s = np.hypot(gx_s, gy_s)

    use_sat = gm_s > gm_g # The highest wins gray vs. sat)
    grad_x = np.where(use_sat, gx_s, gx_g)
    grad_y = np.where(use_sat, gy_s, gy_g)
    grad_mag = np.maximum(gm_g, gm_s)

    # Standard CIELAB: L* in [0, 100], a* and b* centered around 0
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
    lab[:, :, 0] *= 100.0 / 255.0     # L*: [0,255] -> [0,100]
    lab[:, :, 1] -= 128.0             # a*: [0,255] -> [-128,127]
    lab[:, :, 2] -= 128.0             # b*: [0,255] -> [-128,127]

    return {
        "gray_blur": gray_blur,
        "gray_eq": gray_eq,
        "sat_eq": sat_eq,
        "grad_x": grad_x,
        "grad_y": grad_y,
        "grad_mag": grad_mag,
        "lab": lab,
    }


# ---------------------------------------------------------------------------
# Multi-Pass Hough Candidate Detection
# ---------------------------------------------------------------------------

def _run_hough(
    gray: np.ndarray,
    min_r: int,
    max_r: int,
    param1: float = 180.0,
    param2: float = 0.73,
) -> list[tuple[float, float, float]]:
    """Run scale-invariant HOUGH_GRADIENT_ALT and return (cx, cy, r) tuples."""
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT_ALT,
        dp=1.5,                 # Accumulator resolution = image / 1.5 (faster, smoother)
        minDist=int(min_r * 1.4),  # Avoid duplicate centers closer than 1.4x min coin radius
        param1=param1,          # Upper Canny edge threshold
        param2=param2,          # Circularity threshold in [0, 1] for HOUGH_GRADIENT_ALT
        minRadius=min_r,
        maxRadius=max_r,
    )
    if circles is None:
        return []
    return [(float(c[0]), float(c[1]), float(c[2])) for c in circles[0]]


def find_circle_candidates(prep: dict, img_shape: tuple[int, ...]) -> list[tuple[float, float, float, float]]:
    """
    Generate ellipse-initialization candidates (cx, cy, rx, ry) across 4 passes:
      1. Denoised gray (avoids CLAHE background grain enhancement on pale scenes)
      2. CLAHE gray (recovers faint coins on dark surfaces)
      3. CLAHE HSV Saturation (recovers coins matching table brightness)
      4. Vertically stretched CLAHE gray (restores circularity for tilted coins)
    """
    h, w = img_shape[:2]
    # Scale radius bounds with image width so detection is resolution-independent
    min_r = max(24, int(w * 0.035))
    max_r = int(w * 0.21)

    candidates: list[tuple[float, float, float, float]] = []

    for cx, cy, r in _run_hough(prep["gray_blur"], min_r, max_r, param1=180.0, param2=0.68):
        candidates.append((cx, cy, r, r))
    for cx, cy, r in _run_hough(prep["gray_eq"], min_r, max_r, param1=180.0, param2=0.73):
        candidates.append((cx, cy, r, r))
    for cx, cy, r in _run_hough(prep["sat_eq"], min_r, max_r, param1=140.0, param2=0.68):
        candidates.append((cx, cy, r, r))

    stretched = cv2.resize( #used gray_eq since is the best candidate and only that because more will cause the risk of false positives
        prep["gray_eq"],
        (w, int(h * _OBLIQUE_SCALE_Y)),
        interpolation=cv2.INTER_LINEAR,
    )
    for cx, cy, r in _run_hough(stretched, min_r, max_r, param1=180.0, param2=0.73):
        # Un-stretch vertical center & radius back to original image coordinates (rx=r, ry=r/1.35)
        candidates.append((cx, cy / _OBLIQUE_SCALE_Y, r, r / _OBLIQUE_SCALE_Y))

    return candidates


# ---------------------------------------------------------------------------
# Radial-Spoke Ellipse Fitting & Two-Cue Verification
# ---------------------------------------------------------------------------

_SPOKE_ANGLES = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
_RADIAL_STEPS = np.linspace(0.90, 1.10, 11)


def fit_and_verify_ellipse(
    prep: dict,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
) -> Optional[dict]:
    """
    Fit an ellipse via radial gradient peaks and verify rim alignment + Lab contrast.
    """
    grad_x = prep["grad_x"]
    grad_y = prep["grad_y"]
    grad_mag = prep["grad_mag"]
    lab = prep["lab"]
    h, w = grad_mag.shape

    # Locate the strongest Sobel gradient peak along each of 48 radial spokes
    pts = []
    for theta in _SPOKE_ANGLES:
        xs = np.clip(np.round(cx + _RADIAL_STEPS * rx * np.cos(theta)).astype(int), 0, w - 1) # 11 xs
        ys = np.clip(np.round(cy + _RADIAL_STEPS * ry * np.sin(theta)).astype(int), 0, h - 1) # 11 ys
        best = int(np.argmax(grad_mag[ys, xs]))                                               # 11 gradients, the maximum is the best
        pts.append([xs[best], ys[best]])                                                      # get the best coordinates of the angle

    try:
        (ecx, ecy), (ax1, ax2), angle = cv2.fitEllipse(np.array(pts, dtype=np.float32))
    except cv2.error:
        return None

    # cv2.fitEllipse returns full diameters (ax1, ax2); divide by 2 for semi-axes
    a = float(max(ax1, ax2) / 2.0)
    b = float(min(ax1, ax2) / 2.0)
    r_ref = max(rx, ry)
    # Reject tiny noise, extreme foreshortening (b/a < 0.45), or >22% radius drift from Hough
    if a < 25.0 or (b / a) < 0.45 or abs(a - r_ref) / r_ref > 0.22:
        return None

    # Cue 1: Radial gradient alignment along the fitted ellipse perimeter
    rad = np.deg2rad(angle)
    ct, st = np.cos(rad), np.sin(rad)
    # Parametric ellipse points rotated by `angle` into image coordinates
    ux = (ax1 / 2.0) * np.cos(_SPOKE_ANGLES)
    uy = (ax2 / 2.0) * np.sin(_SPOKE_ANGLES)
    px = np.clip(np.round(ecx + ux * ct - uy * st).astype(int), 0, w - 1) # rotate in x
    py = np.clip(np.round(ecy + ux * st + uy * ct).astype(int), 0, h - 1) # rotate in y

    # |cos(theta)| between Sobel gradient and radial vector: 1.0 = true rim, 0.0 = parallel stripe
    vx, vy = px - ecx, py - ecy
    v_norm = np.hypot(vx, vy)
    cos_align = np.abs(grad_x[py, px] * vx + grad_y[py, px] * vy) / (grad_mag[py, px] * v_norm + 1e-6)
    edge_frac = float(np.mean((grad_mag[py, px] >= 8.5) & (cos_align >= 0.55)))

    # Cue 2: Foreground-vs-background CIELAB contrast (rejects flat texture circles)
    r0, r1 = max(0, int(ecy - 1.4 * a)), min(h, int(ecy + 1.4 * a))
    c0, c1 = max(0, int(ecx - 1.4 * a)), min(w, int(ecx + 1.4 * a))
    cg, rg = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1))
    dx, dy = cg - ecx, rg - ecy
    # Normalized elliptical radius in local ellipse frame (1.0 = fitted rim)
    r_norm = np.hypot((dx * ct + dy * st) / (ax1 / 2.0), (-dx * st + dy * ct) / (ax2 / 2.0))

    # Leave a buffer around r_norm=1.0 so rim/shadow edges don't contaminate either median
    in_pix = lab[r0:r1, c0:c1][r_norm < 0.90]
    bg_pix = lab[r0:r1, c0:c1][(r_norm >= 1.12) & (r_norm <= 1.38)]
    if len(in_pix) < 10 or len(bg_pix) < 10:
        return None

    delta_e_bg = float(np.linalg.norm(np.median(in_pix, axis=0) - np.median(bg_pix, axis=0)))
    # Partially occluded or shadowed coins have fewer clear boundary edges (~46%+),
    # which we accept whenever foreground-vs-background color contrast is strong.
    if not ((edge_frac >= 0.62 and delta_e_bg >= 4.0) or (edge_frac >= 0.46 and delta_e_bg >= 10.0)):
        return None

    return {
        "cx": float(ecx),
        "cy": float(ecy),
        "a": a,
        "b": b,
        "angle": float(angle),
        "edge_frac": edge_frac,
    }


# ---------------------------------------------------------------------------
# Non-Maximum Suppression
# ---------------------------------------------------------------------------

def non_maximum_suppression(ellipses: list[dict], ios_thresh: float = 0.38) -> list[dict]:
    """
    Remove overlapping detections via Intersection-over-Smaller-Ellipse (IoS).

    High-confidence detections (edge_frac >= 0.80) take priority and are ordered
    by semi-major axis `a` descending so crisp outer coin rims cleanly suppress
    nested bimetallic inner cores and loose background/shadow ellipses.
    """
    if not ellipses:
        return []

    # Priority: crisp rims (edge_frac >= 0.80) first, then largest semi-major axis `a`
    ranked = sorted(
        ellipses,
        key=lambda e: (e["edge_frac"] >= 0.80, e["a"]),
        reverse=True,
    )
    kept: list[dict] = []

    for cand in ranked:
        cx, cy, a, b = cand["cx"], cand["cy"], cand["a"], cand["b"]
        suppress = False
        for k in kept:
            kx, ky, ka, kb = k["cx"], k["cy"], k["a"], k["b"]
            # Bounding-box overlap width (ix) and height (iy)
            ix = max(0.0, min(cx + a, kx + ka) - max(cx - a, kx - ka))
            iy = max(0.0, min(cy + b, ky + kb) - max(cy - b, ky - kb))
            # Bounding-box area of each ellipse is (2a)*(2b) = 4*a*b
            min_area = min(4.0 * a * b, 4.0 * ka * kb)
            # IoS = 1.0 when one ellipse is fully inside another (suppresses inner cores)
            ios = (ix * iy) / min_area if min_area > 0.0 else 0.0
            if ios > ios_thresh:
                suppress = True
                break
        if not suppress:
            kept.append(cand)

    return kept


# ---------------------------------------------------------------------------
# Main Detection Entry Point
# ---------------------------------------------------------------------------

def detect_coins(img_bgr: np.ndarray) -> tuple[dict, list[dict]]:
    """
    Detect all coins in `img_bgr` and fit verified ellipses.

    Returns `(prep, ellipses)` where each ellipse dict has `cx`, `cy`, `a`, `b`, `angle`.
    """
    prep = preprocess_image(img_bgr)
    candidates = find_circle_candidates(prep, img_bgr.shape)

    verified: list[dict] = []
    for cx, cy, rx, ry in candidates:
        ellipse = fit_and_verify_ellipse(prep, cx, cy, rx, ry)
        if ellipse is not None:
            verified.append(ellipse)

    # Euro diameters only span 16.25 mm to 25.75 mm (1.59x); filter gross scale outliers
    if len(verified) >= 2:
        median_a = float(np.median([e["a"] for e in verified]))
        verified = [e for e in verified if 0.50 * median_a <= e["a"] <= 1.75 * median_a]

    return prep, non_maximum_suppression(verified, ios_thresh=0.38)


# ---------------------------------------------------------------------------
# Visualization & CLI
# ---------------------------------------------------------------------------

def visualize_detections(
    img_bgr: np.ndarray,
    ellipses: list[dict],
    save_path: Optional[str] = None,
) -> np.ndarray:
    """Draw fitted ellipses and index labels onto a copy of `img_bgr`."""
    out = img_bgr.copy()
    for idx, e in enumerate(ellipses):
        color = _PALETTE[idx % len(_PALETTE)]
        center = (int(round(e["cx"])), int(round(e["cy"])))
        # OpenCV fitEllipse angle aligns height (2a) with rotated y, so axes=(b, a)
        axes = (int(round(e["b"])), int(round(e["a"])))
        cv2.ellipse(out, center, axes, int(round(e["angle"])), 0, 360, color, 3, cv2.LINE_AA)
        cv2.circle(out, center, 4, color, -1, cv2.LINE_AA)

        label = f"#{idx + 1} a={e['a']:.0f}px"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        lx = max(5, center[0] - tw // 2)
        ly = max(th + 5, center[1] - int(e["b"]) - 8)
        cv2.rectangle(out, (lx - 3, ly - th - 3), (lx + tw + 3, ly + 3), (0, 0, 0), -1)
        cv2.putText(out, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(save_path, out)
    return out


if __name__ == "__main__":
    import argparse
    import re

    project_root = Path(__file__).resolve().parent.parent
    os.chdir(project_root)

    parser = argparse.ArgumentParser(description="Euro Coin Detection & Ellipse Fitting")
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument("--input_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="output")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.image:
        images = [Path(args.image)]
    elif args.input_dir:
        raw = list(Path(args.input_dir).glob("*.jpg")) + list(Path(args.input_dir).glob("*.png"))
        images = sorted(
            raw,
            key=lambda p: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.stem)],
        )
    else:
        images = [Path("coin_dataset/target_set") / f"image_{i}.jpg" for i in (1, 27, 55, 85, 120)]

    total = 0
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[ERROR] Cannot read {img_path}")
            continue
        _, detected = detect_coins(img)
        total += len(detected)
        visualize_detections(img, detected, save_path=str(out_dir / f"detect_{img_path.name}"))
        print(f"{img_path.name}: {len(detected)} coin(s)")

    print(f"\nTotal coins detected: {total}")
