"""
make_error_figure.py
====================
Combine four annotated error images into a single 4-panel figure for
Section 6.5 (Qualitative Error Analysis).

Panels:
  (a) White-balance shift         → image_88.jpg
  (b) Channel-swap ambiguity      → image_55.jpg
  (c) Overlapping coins           → image_86.jpg
  (d) Boundary-radius sensitivity → image_92.jpg
"""

import cv2
import numpy as np
from pathlib import Path


def load_and_resize(path, target_h=450):
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    h, w = img.shape[:2]
    scale = target_h / h
    return cv2.resize(img, (int(w * scale), target_h), interpolation=cv2.INTER_AREA)


def add_label(img, text):
    out = img.copy()
    bar_h = 36
    cv2.rectangle(out, (0, 0), (out.shape[1], bar_h), (0, 0, 0), -1)
    cv2.putText(out, text, (8, 26), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main():
    out_dir = Path("figs/results")
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = [
        ("output/image_88.jpg", "(a) White-balance shift"),
        ("output/image_55.jpg", "(b) Channel-swap ambiguity"),
        ("output/image_86.jpg", "(c) Overlapping coins"),
        ("output/image_92.jpg", "(d) Scale ambiguity"),
    ]

    panels = []
    for path, label in paths:
        img = load_and_resize(path, target_h=400)
        panels.append(add_label(img, label))

    # Horizontal strip with padding
    pad = np.full((panels[0].shape[0], 10, 3), 255, dtype=np.uint8)
    combined = np.hstack([
        panels[0], pad,
        panels[1], pad,
        panels[2], pad,
        panels[3],
    ])

    out_path = out_dir / "qualitative_errors.jpg"
    cv2.imwrite(str(out_path), combined)
    print(f"Saved: {out_path} ({combined.shape[1]}x{combined.shape[0]})")


if __name__ == "__main__":
    main()