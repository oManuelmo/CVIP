"""
classify_coins.py
=================
Traditional CV Euro coin classifier driven by `config/reference_features.json`.

Pipeline:
  1. Automatic Channel-Order Correction:
       `target_set/` JPEGs store Red and Blue channels swapped on disk. Since Euro
       coins are copper, gold, or silver (never saturated cyan/blue), checking inner
       and outer coin zones for cyan/blue saturation lets us restore true BGR.
  2. Concentric Color Sampling:
       Samples rotated inner core (r_norm < 0.55) and outer ring (0.60 <= r_norm <= 0.90)
       using CIELAB and HSV medians to suppress metallic specular highlights.
  3. Material Classification:
       - Bimetallic (2.00 €, 1.00 €): Strong core-vs-ring chroma contrast (2D Delta E_ab
         or strong |Delta b*| along the yellow-blue axis, ignoring shading Delta L*).
         Inner b* > outer b* separates 2€ (gold core) from 1€ (silver core).
       - Nordic Gold vs Copper-Steel: Uses the calibrated CIELAB (b* - a*) midpoint from
         `reference_features.json` (copper has higher red a* relative to yellow b*).
         When a bimetallic coin is present, its neutral silver zone anchors the image's
         red-green color cast (a* shift) via simple gray-world white balancing.
  4. Scale-Invariant & Perspective-Aware Size Matching:
       - Uses bimetallic coins as known physical scale anchors (25.75 mm / 23.25 mm).
       - Fits linear px/mm(y) when 2+ anchors span vertical perspective height (>= 80 px).
       - Falls back to global scale error minimization across calibrated diameters
         (multi-coin) or calibrated reference pixel sizes (single-coin).

Usage:
  python -m src.classify_coins --image coin_dataset/target_set/image_85.jpg --config config/reference_features.json
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Reference Feature Loading
# ---------------------------------------------------------------------------

def load_reference_features(json_path: str) -> dict:
    """Load calibrated coin descriptors from `config/reference_features.json`."""
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"Reference features not found: {json_path}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# Color Normalization & Concentric Zone Sampling
# ---------------------------------------------------------------------------

def _bgr_to_lab_hsv(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert BGR uint8 image to normalized float32 CIELAB and uint8 HSV."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
    lab[:, :, 0] *= 100.0 / 255.0
    lab[:, :, 1] -= 128.0
    lab[:, :, 2] -= 128.0
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    return lab, hsv


def sample_zones(
    img_bgr: np.ndarray,
    cx: float,
    cy: float,
    a: float,
    b: float,
    angle: float = 0.0,
    _lab: Optional[np.ndarray] = None,
    _hsv: Optional[np.ndarray] = None,
) -> dict:
    """
    Sample median CIELAB and HSV color features in the coin's rotated inner core
    (r_norm < 0.55) and outer ring (0.60 <= r_norm <= 0.90).
    """
    if _lab is None or _hsv is None:
        _lab, _hsv = _bgr_to_lab_hsv(img_bgr)

    h, w = _lab.shape[:2]
    margin = int(a * 1.1)
    r0, r1 = max(0, int(cy - margin)), min(h, int(cy + margin))
    c0, c1 = max(0, int(cx - margin)), min(w, int(cx + margin))

    cg, rg = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1))
    dx, dy = cg - cx, rg - cy

    # Rotate coordinates to align with the ellipse axes before normalizing
    rad = np.deg2rad(angle)
    ct, st = np.cos(rad), np.sin(rad)
    dx_rot = dx * ct + dy * st
    dy_rot = -dx * st + dy * ct
    r_norm = np.hypot(dx_rot / max(b, 1.0), dy_rot / max(a, 1.0))

    lab_patch = _lab[r0:r1, c0:c1]
    hsv_patch = _hsv[r0:r1, c0:c1]

    def _med(mask: np.ndarray) -> dict:
        lp = lab_patch[mask]
        hp = hsv_patch[mask]
        if len(lp) == 0:
            return {"L": 50.0, "a": 0.0, "b": 0.0, "H": 0.0, "S": 0.0}
        return {
            "L": float(np.median(lp[:, 0])),
            "a": float(np.median(lp[:, 1])),
            "b": float(np.median(lp[:, 2])),
            "H": float(np.median(hp[:, 0])),
            "S": float(np.median(hp[:, 1])),
        }

    inner = _med(r_norm < 0.55)
    outer = _med((r_norm >= 0.60) & (r_norm <= 0.90))

    # 2D chroma difference ignores L* so directional shading does not look bimetallic
    delta_a = inner["a"] - outer["a"]
    delta_b = inner["b"] - outer["b"]
    delta_e_ab = float(np.hypot(delta_a, delta_b))

    return {
        **{f"inner_{k}": v for k, v in inner.items()},
        **{f"outer_{k}": v for k, v in outer.items()},
        "delta_a": float(delta_a),
        "delta_b": float(delta_b),
        "delta_e_ab": delta_e_ab,
    }


def ensure_true_bgr(img_bgr: np.ndarray, ellipses: list[dict]) -> np.ndarray:
    """
    Automatically detect and correct R<->B channel-swapped target images.
    """
    if not ellipses:
        return img_bgr

    def _cyan_blue_energy(im: np.ndarray) -> float:
        lab, hsv = _bgr_to_lab_hsv(im)
        energy = 0.0
        for e in ellipses:
            z = sample_zones(
                im, e["cx"], e["cy"], e["a"], e["b"], e.get("angle", 0.0), _lab=lab, _hsv=hsv
            )
            for prefix in ("inner", "outer"):
                if 75.0 <= z[f"{prefix}_H"] <= 130.0 and z[f"{prefix}_S"] >= 55.0:
                    energy += z[f"{prefix}_S"]
        return energy

    swapped = img_bgr[:, :, ::-1]
    if _cyan_blue_energy(img_bgr) > _cyan_blue_energy(swapped) + 10.0:
        return swapped
    return img_bgr


# ---------------------------------------------------------------------------
# Material & Denomination Classification
# ---------------------------------------------------------------------------

def is_bimetallic(zones: dict) -> bool:
    """Return True if core vs ring shows gold-vs-silver chroma contrast."""
    abs_db = abs(zones["delta_b"])
    abs_da = abs(zones["delta_a"])
    return zones["delta_e_ab"] >= 8.0 or (abs_db >= 5.5 and abs_db > 1.5 * abs_da)


def identify_bimetallic(zones: dict) -> float:
    """Distinguish 2€ (gold core: inner_b* > outer_b*) from 1€ (silver core)."""
    return 2.00 if zones["inner_b"] > zones["outer_b"] else 1.00


def _calibrated_gold_copper_threshold(ref_features: dict) -> float:
    """
    Compute the (b* - a*) midpoint separating Nordic Gold from Copper-Steel using
    `reference_features.json` (adding a small margin above warm copper tones).
    """
    gold_vals = [
        v["outer_ring"]["b_star"] - v["outer_ring"]["a_star"]
        for v in ref_features.values()
        if v["material"] == "nordic_gold"
    ]
    cop_vals = [
        v["outer_ring"]["b_star"] - v["outer_ring"]["a_star"]
        for v in ref_features.values()
        if v["material"] == "copper_steel"
    ]
    if gold_vals and cop_vals:
        return float(0.5 * (np.mean(gold_vals) + np.mean(cop_vals)) + 2.5)
    return 4.0


def classify_monometallic_material(
    zones: dict,
    ref_features: dict,
    a_shift: float = 0.0,
) -> str:
    """Separate uniform metals into 'nordic_gold' (yellow) vs 'copper_steel' (redder)."""
    threshold = _calibrated_gold_copper_threshold(ref_features)
    a_corr = zones["outer_a"] - a_shift
    yellowness_over_red = zones["outer_b"] - a_corr
    return "nordic_gold" if yellowness_over_red >= threshold else "copper_steel"


def _match_diameter(
    px_radius: float,
    px_per_mm: float,
    material: str,
    ref_features: dict,
) -> float:
    """Match a coin's pixel radius to the closest calibrated diameter in its group."""
    diam_mm = (px_radius / px_per_mm) * 2.0
    group = {k: v for k, v in ref_features.items() if v["material"] == material}
    if not group:
        group = ref_features
    best_key = min(group, key=lambda k: abs(diam_mm - group[k]["diameter_mm"]) / group[k]["diameter_mm"])
    return float(group[best_key]["denomination"])


# ---------------------------------------------------------------------------
# Full Image Classification
# ---------------------------------------------------------------------------

def classify_image_coins(
    img_bgr: np.ndarray,
    ellipses: list[dict],
    ref_features: dict,
) -> list[float]:
    """
    Classify all detected coins in an image using `ref_features`.
    """
    if not ellipses:
        return []

    norm_img = ensure_true_bgr(img_bgr, ellipses)
    lab, hsv = _bgr_to_lab_hsv(norm_img)

    zones_list = [
        sample_zones(
            norm_img, e["cx"], e["cy"], e["a"], e["b"], e.get("angle", 0.0), _lab=lab, _hsv=hsv
        )
        for e in ellipses
    ]

    results: list[Optional[float]] = [None] * len(ellipses)
    anchors: list[tuple[float, float]] = []  # (cy_px, px_per_mm)
    silver_a_samples: list[float] = []

    # Step 1: Identify bimetallic coins first; they provide exact scale & white-balance anchors
    for idx, (e, z) in enumerate(zip(ellipses, zones_list)):
        if is_bimetallic(z):
            val = identify_bimetallic(z)
            results[idx] = val
            ref_key = "2euro" if val == 2.00 else "1euro"
            diam_mm = ref_features[ref_key]["diameter_mm"]
            anchors.append((e["cy"], (2.0 * e["a"]) / diam_mm))
            # Neutral silver zone (outer ring for 2€, inner core for 1€)
            silver_a_samples.append(z["outer_a"] if val == 2.00 else z["inner_a"])

    # Simple gray-world illuminant shift from silver zones vs reference_features neutral a*
    a_shift = 0.0
    if silver_a_samples:
        ref_silver_a = float(
            0.5 * (ref_features["2euro"]["outer_ring"]["a_star"] + ref_features["1euro"]["inner_core"]["a_star"])
        )
        a_shift = float(np.median(silver_a_samples) - ref_silver_a)

    # Step 2: Assign material group to remaining coins
    materials = [
        "bimetallic" if results[i] is not None else classify_monometallic_material(z, ref_features, a_shift)
        for i, z in enumerate(zones_list)
    ]

    if all(r is not None for r in results):
        return [float(r) for r in results]

    # Step 3a: Single monometallic coin -> compare directly against calibrated pixel radii
    if len(ellipses) == 1 and not anchors:
        mat = materials[0]
        group = {k: v for k, v in ref_features.items() if v["material"] == mat} or ref_features
        best_key = min(group, key=lambda k: abs(ellipses[0]["a"] - group[k]["semi_major_px"]))
        return [float(group[best_key]["denomination"])]

    # Step 3b: Determine local px/mm scale (perspective-linear if >=2 vertically spaced anchors)
    slope, intercept = 0.0, 0.0
    if anchors:
        ys = np.array([a[0] for a in anchors], dtype=np.float32)
        scales = np.array([a[1] for a in anchors], dtype=np.float32)
        if len(anchors) >= 2 and (ys.max() - ys.min()) >= 80.0:
            slope, intercept = np.polyfit(ys, scales, 1)
            if slope < 0.0:  # Oblique projection only enlarges coins lower in the frame
                slope, intercept = 0.0, float(np.mean(scales))
        else:
            intercept = float(np.mean(scales))
    else:
        # Monometallic-only image: pick global px/mm minimizing total diameter mismatch
        best_err, best_scale = float("inf"), 6.0
        for scale in np.arange(2.5, 11.0, 0.1):
            err = 0.0
            for e, mat in zip(ellipses, materials):
                diam_mm = (2.0 * e["a"]) / scale
                diams = [v["diameter_mm"] for v in ref_features.values() if v["material"] == mat]
                if diams:
                    err += min(abs(diam_mm - d) / d for d in diams)
            if err < best_err:
                best_err, best_scale = err, float(scale)
        intercept = best_scale

    # Step 4: Match remaining coins by calibrated diameter
    for idx, (e, mat) in enumerate(zip(ellipses, materials)):
        if results[idx] is not None:
            continue
        local_scale = max(float(slope * e["cy"] + intercept), 1.5)
        results[idx] = _match_diameter(e["a"], local_scale, mat, ref_features)

    return [float(r or 0.0) for r in results]


def classify_coin(
    img_bgr: np.ndarray,
    ellipse: dict,
    all_ellipses: list[dict],
    ref_features: dict,
) -> float:
    """Classify a single coin within `all_ellipses`."""
    denoms = classify_image_coins(img_bgr, all_ellipses, ref_features)
    for e, val in zip(all_ellipses, denoms):
        if abs(e["cx"] - ellipse["cx"]) < 1.0 and abs(e["cy"] - ellipse["cy"]) < 1.0:
            return val
    return 0.0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    project_root = Path(__file__).resolve().parent.parent
    os.chdir(project_root)

    parser = argparse.ArgumentParser(description="Euro Coin Classifier")
    parser.add_argument("--image", required=True)
    parser.add_argument("--config", default="config/reference_features.json")
    args = parser.parse_args()

    from src.detect_coins import detect_coins  # noqa: E402

    img = cv2.imread(args.image)
    if img is None:
        raise FileNotFoundError(f"Cannot read: {args.image}")

    _, ellipses = detect_coins(img)
    ref = load_reference_features(args.config)
    denoms = classify_image_coins(img, ellipses, ref)

    img_name = Path(args.image).name
    print(f"\n{img_name} - {len(ellipses)} coin(s) found:")
    for i, d in enumerate(denoms):
        print(f"  Coin {i + 1} {{value: {d:.3f}}}")
    print(f"Partial Amount {{value: {sum(denoms):.3f}}}")
