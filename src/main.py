"""
main.py
=======
Unified end-to-end Euro coin detection, classification, and counting pipeline.

Orchestrates the classical computer vision pipeline:
  1. Loads calibrated coin descriptors generated from `reference_set/`
     (`config/reference_features.json`).
  2. Locates coins and fits perspective-invariant ellipses (`detect_coins.py`).
  3. Identifies coin denominations via hierarchical colour and relative-scale
     matching (`classify_coins.py`).
  4. Prints per-image coin counts, individual coin values, partial subtotals, and
     the overall grand total, while saving annotated visual outputs (`Tot : X.XX €`).

Usage:
  python -m src.main --input coin_dataset/target_set --config config/reference_features.json --output output/
  python -m src.main --image coin_dataset/target_set/image_85.jpg --config config/reference_features.json
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.classify_coins import classify_image_coins, load_reference_features
from src.detect_coins import detect_coins

# High-contrast BGR colours keyed by Euro denomination for consistent visual output
_DENOM_COLORS_BGR: dict[float, tuple[int, int, int]] = {
    2.00: (0, 165, 255),   # Orange
    1.00: (0, 215, 0),     # Green
    0.50: (0, 235, 235),   # Yellow
    0.20: (255, 190, 0),   # Cyan-Blue
    0.10: (220, 60, 220),  # Magenta
    0.05: (255, 110, 40),  # Blue
    0.02: (60, 80, 240),   # Red-Orange
    0.01: (180, 130, 255), # Pink-Violet
    0.00: (160, 160, 160), # Grey (unclassified)
}

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
)


def _natural_sort_key(path: Path) -> list[int | str]:
    """Sort filenames numerically (image_2 before image_10) rather than ASCII order."""
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", path.name)]


def _draw_top_left_total(img_bgr: np.ndarray, total_amount: float) -> np.ndarray:
    """
    Render a crisp `Tot : X.XX €` banner in the top-left corner of the image.

    Uses Pillow + TrueType font when available because OpenCV's Hershey fonts
    only cover ASCII and cannot render the `€` glyph cleanly.
    """
    banner_text = f"Tot : {total_amount:.2f} €"

    font_path = next((p for p in _FONT_CANDIDATES if os.path.exists(p)), None)
    if font_path is not None:
        try:
            from PIL import Image, ImageDraw, ImageFont

            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            draw = ImageDraw.Draw(pil_img)
            font = ImageFont.truetype(font_path, size=24)

            bbox = draw.textbbox((0, 0), banner_text, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            pad_x, pad_y = 12, 8
            margin = 10

            draw.rectangle(
                [margin, margin, margin + tw + 2 * pad_x, margin + th + 2 * pad_y],
                fill=(15, 15, 15),
            )
            draw.text(
                (margin + pad_x - bbox[0], margin + pad_y - bbox[1]),
                banner_text,
                font=font,
                fill=(255, 255, 255),
            )
            return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception:
            pass

    # Fallback if Pillow or TrueType fonts are unavailable
    fallback_text = f"Tot : {total_amount:.2f} EUR"
    cv2.rectangle(img_bgr, (10, 10), (225, 46), (15, 15, 15), -1)
    cv2.putText(
        img_bgr,
        fallback_text,
        (18, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return img_bgr


def annotate_coin_results(
    img_bgr: np.ndarray,
    ellipses: list[dict],
    denominations: list[float],
    total_amount: float,
    save_path: Optional[Path] = None,
) -> np.ndarray:
    """
    Draw denomination-colour-coded ellipses, compact value tags, and the
    top-left `Tot : X.XX €` overlay onto a copy of `img_bgr`.
    """
    annotated = img_bgr.copy()
    h_img, w_img = annotated.shape[:2]

    for e, denom in zip(ellipses, denominations):
        key = round(float(denom), 2)
        color = _DENOM_COLORS_BGR.get(key, _DENOM_COLORS_BGR[0.00])
        center = (int(round(e["cx"])), int(round(e["cy"])))
        # OpenCV fitEllipse reports angle relative to height (major axis a), so
        # cv2.ellipse axes must be (b, a) to match width=2b and height=2a.
        axes = (int(round(e["b"])), int(round(e["a"])))
        angle = int(round(e["angle"]))

        cv2.ellipse(annotated, center, axes, angle, 0, 360, color, 4, cv2.LINE_AA)

        tag = f"{denom:.2f}" if denom > 0 else "?"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.60
        thickness = 2
        (tw, th), _ = cv2.getTextSize(tag, font, font_scale, thickness)

        lx = max(6, min(w_img - tw - 6, center[0] - tw // 2))
        ly = max(th + 8, center[1] - int(e["b"]) - 8)
        cv2.rectangle(annotated, (lx - 4, ly - th - 4), (lx + tw + 4, ly + 4), (0, 0, 0), -1)
        cv2.putText(annotated, tag, (lx, ly), font, font_scale, color, thickness, cv2.LINE_AA)

    annotated = _draw_top_left_total(annotated, total_amount)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_path), annotated)

    return annotated


def format_image_report(image_name: str, denominations: list[float], partial_amount: float) -> str:
    """
    Format per-image detection and valuation log matching the project specification:
      <image_name> - <N> coin(s) found:
        Coin 1 {value: X.XXX}
        ...
        Partial Amount {value: X.XXX}
    """
    lines = [f"{image_name} - {len(denominations)} coin(s) found:"]
    for idx, denom in enumerate(denominations, start=1):
        lines.append(f"  Coin {idx} {{value: {denom:.3f}}}")
    lines.append(f"  Partial Amount {{value: {partial_amount:.3f}}}")
    return "\n".join(lines)


def process_image(
    img_path: Path,
    ref_features: dict,
    output_dir: Optional[Path] = None,
) -> tuple[list[dict], list[float], float]:
    """
    Run coin detection, classification, and optional visual annotation on one image.
    """
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        raise ValueError(f"Could not read image: {img_path}")

    _, ellipses = detect_coins(img_bgr)
    denominations = classify_image_coins(img_bgr, ellipses, ref_features)
    partial_amount = float(sum(denominations))

    if output_dir is not None:
        annotate_coin_results(
            img_bgr,
            ellipses,
            denominations,
            partial_amount,
            save_path=output_dir / img_path.name,
        )

    return ellipses, denominations, partial_amount


def run_pipeline(
    images: list[Path],
    config_path: Path,
    output_dir: Optional[Path] = None,
) -> float:
    """
    Execute the full coin counting pipeline across `images`, printing formatted
    logs and returning the grand monetary total in euros.
    """
    if not config_path.exists():
        raise FileNotFoundError(
            f"Reference features not found at '{config_path}'. "
            "Run calibration first: python -m src.calibrate_reference"
        )

    ref_features = load_reference_features(str(config_path))
    grand_total = 0.0

    for img_path in images:
        if not img_path.exists():
            print(f"[WARNING] Skipping missing file: {img_path}")
            continue

        _, denominations, partial_amount = process_image(
            img_path, ref_features, output_dir=output_dir
        )
        grand_total += partial_amount
        print(format_image_report(img_path.name, denominations, partial_amount))
        print()

    print(f"Total Amount: {grand_total:.2f} €")
    return grand_total


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    os.chdir(project_root)

    parser = argparse.ArgumentParser(
        description="End-to-End Euro Coin Detection, Classification, and Counting Pipeline"
    )
    parser.add_argument(
        "--input",
        type=str,
        default="coin_dataset/target_set",
        help="Input directory of target images (default: coin_dataset/target_set)",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Optional path to a single image (overrides --input directory scan)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/reference_features.json",
        help="Path to calibrated reference features JSON",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output",
        help="Directory to write annotated visual outputs (default: output)",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Run inference and console logging without writing output images",
    )
    args = parser.parse_args()

    if args.image:
        image_list = [Path(args.image)]
    else:
        in_dir = Path(args.input)
        image_list = sorted(
            list(in_dir.glob("*.jpg")) + list(in_dir.glob("*.png")),
            key=_natural_sort_key,
        )

    out_dir = None if args.no_save else Path(args.output)
    run_pipeline(image_list, Path(args.config), output_dir=out_dir)
