# Euro Coin Detection, Classification, and Counting Pipeline

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green.svg)](https://opencv.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-orange.svg)](https://numpy.org/)
[![Methodology](https://img.shields.io/badge/Methodology-Traditional%20CV%20Only-red.svg)]()

An end-to-end **traditional computer vision pipeline** designed to detect, classify, and count Euro coins from unconstrained photographs. The system handles perspective distortion, varying camera heights, metallic specular reflections, textured backgrounds, and touching coins without relying on any deep learning models.

Developed as part of the Computer Vision curriculum (MEIC Bologna).

---

## Project Overview & Objectives

The pipeline processes photographic images containing one or more Euro coins, identifies every coin's location and denomination, and computes both per-image subtotals and the grand total value across the dataset.

### Core Constraints
* **Traditional Computer Vision Only:** Built strictly using classical image processing techniques (OpenCV, NumPy, SciPy, scikit-image). **No deep learning models or pre-trained neural networks.**
* **Calibration-Driven Architecture:** Classifiers and decision boundaries are parameterized and calibrated using the 8 labeled single-coin images in `reference_set/` before running inference on `target_set/`.

---

## Dataset Specifications

The dataset is partitioned into two directories under `coin_dataset/`:

1. **`reference_set/` (Calibration Data):**
   * 8 labeled single-coin images representing all Euro denominations (`2.00 €`, `1.00 €`, `0.50 €`, `0.20 €`, `0.10 €`, `0.05 €`, `0.02 €`, `0.01 €`).
   * Used to extract reference color profiles, concentric ring signatures, and ground-truth diameter ratios.

2. **`target_set/` (Evaluation Data):**
   * 142 evaluation photographs (`image_1.jpg` to `image_142.jpg`) with multiple coins placed on varied backgrounds (wood, cloth, etc.).
   * **Key Challenges:**
     * **Perspective Foreshortening:** Oblique camera angles project circular coins as ellipses.
     * **Scale Variance:** Different camera-to-surface distances change pixel dimensions across images.
     * **Specularities & Texture:** Metallic glare and fabric textures disrupt naive thresholding.
     * **Coin Clutter:** Touching or overlapping boundaries.

---

## Technical Strategy & Mathematical Principles

The architecture is organized into four sequential stages:

```
[ Input Image ]
       │
       ▼
┌────────────────────────────────────────┐
│ Stage 1: Preprocessing & Denoising     │
│  - Median + Bilateral filtering        │
│  - CLAHE luminance equalization        │
│  - CIELAB / HSV & Sobel gradients      │
└────────────────────────────────────────┘
       │
       ▼
┌────────────────────────────────────────┐
│ Stage 2: Localization & Geometry       │
│  - Multi-pass HOUGH_GRADIENT_ALT       │
│    (denoised, CLAHE, oblique y-stretch)│
│  - Radial gradient-peak cv2.fitEllipse │
│  - Edge coherence & Lab contrast gate  │
│  - Quality-tiered ellipse IoS NMS      │
└────────────────────────────────────────┘
       │
       ▼
┌────────────────────────────────────────┐
│ Stage 3: Multi-Cue Feature Extraction  │
│  - Auto R<->B channel normalization    │
│  - Oriented concentric zones           │
│  - Median CIELAB (a*, b*) & HSV (H, S) │
│  - 2D chroma ΔE_ab & |Δb*| contrast    │
│  - Perspective-aware scale ratio (ρ)   │
└────────────────────────────────────────┘
       │
       ▼
┌────────────────────────────────────────┐
│ Stage 4: Hierarchical Classification   │
│  - Material Group Decision Gate        │
│    (Bimetallic / Nordic Gold / Copper) │
│  - Size ratio matching vs calibration  │
│  - Value aggregation & Visual overlays │
└────────────────────────────────────────┘
       │
       ▼
[ Output: Console Logs + Annotated Images ]
```

### 1. Invariance of the Semi-Major Axis
When a circular coin of true radius $R$ is viewed at an oblique angle $\theta$, its projection forms an ellipse with semi-major axis $a$ and semi-minor axis $b = a \cos\theta$. Under weak perspective, the **semi-major axis $a$ remains invariant** to camera tilt and directly reflects the true apparent diameter of the coin.

### 2. Concentric Ring Sampling
For each fitted ellipse, pixels are sampled in normalized radial zones:
* **Inner Core Zone:** $r < 0.55 a$
* **Outer Ring Zone:** $0.60 a \le r \le 0.90 a$

Using the **median** color in CIELAB ($a^*, b^*$) and HSV ($H, S$) suppresses specular reflections. The color distance $\Delta E = \| \mathbf{c}_{\text{ring}} - \mathbf{c}_{\text{core}} \|_2$ uniquely separates bimetallic coins (`1.00 €`, `2.00 €`) from monometallic coins.

### 3. Euro Denomination Reference Data

| Material Group | Denomination | Physical Diameter ($\text{mm}$) | Visual & Ring Signature |
| :--- | :---: | :---: | :--- |
| **Bimetallic** | `2.00 €` | 25.75 | Silver outer ring, gold inner core (largest coin) |
| **Bimetallic** | `1.00 €` | 23.25 | Gold outer ring, silver inner core |
| **Nordic Gold** | `0.50 €` | 24.25 | Uniform golden-yellow hue; size ratio matching |
| **Nordic Gold** | `0.20 €` | 22.25 | Uniform golden-yellow hue; size ratio matching |
| **Nordic Gold** | `0.10 €` | 19.75 | Uniform golden-yellow hue; size ratio matching |
| **Copper-Covered Steel** | `0.05 €` | 21.25 | Uniform reddish-copper hue; size ratio matching |
| **Copper-Covered Steel** | `0.02 €` | 18.75 | Uniform reddish-copper hue; size ratio matching |
| **Copper-Covered Steel** | `0.01 €` | 16.25 | Uniform reddish-copper hue; size ratio matching |

---

## Repository Structure

```
CompVision/
├── coin_dataset/
│   ├── reference_set/               # 8 labeled calibration images (1cent to 2euro)
│   └── target_set/                  # 142 evaluation images (image_1.jpg ... image_142.jpg)
├── src/
│   ├── __init__.py
│   ├── calibrate_reference.py       # Track B: Feature extraction & calibration on reference_set
│   ├── detect_coins.py              # Track A: Multi-pass Hough, radial ellipse fit & IoS NMS
│   ├── classify_coins.py            # Track B: Hierarchical classifier & perspective ratio matcher
│   └── main.py                      # Unified end-to-end pipeline & visual/console reporting
├── config/
│   └── reference_features.json      # Calibrated feature signatures from reference_set
├── output/                          # Generated annotated images and evaluation results (git-ignored)
├── report/                          # Technical report files and LaTeX source
├── coin_detection_project_guideline.md # Project guidelines and evaluation rubric
├── requirements.txt                 # Project dependencies
├── .gitignore
└── README.md
```

---

## Setup & Installation

### 1. Prerequisites
* Python 3.10+ (tested on Python 3.12 / 3.14)
* Standard C build tools (for OpenCV dependencies, if compiling)

### 2. Virtual Environment Setup
```bash
# Create a virtual environment
python3 -m venv .venv

# Activate the virtual environment
source .venv/bin/activate       # On Linux/macOS
# .venv\Scripts\activate        # On Windows

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

---

## How to Run

Make sure the virtual environment is active first:
```bash
source .venv/bin/activate
```

### Step 1: Run Calibration (Week 1)
Extract color signatures and diameter ratios from `reference_set/` and save them to `config/reference_features.json`:
```bash
python -m src.calibrate_reference --ref_dir coin_dataset/reference_set --output config/reference_features.json
```

### Step 2: Run Coin Detection & Ellipse Fitting (Week 2)
Run detection on the 5 default benchmark images (writes `output/detect_<name>.jpg`), a single image, or an entire directory:
```bash
python -m src.detect_coins
python -m src.detect_coins --image coin_dataset/target_set/image_85.jpg
python -m src.detect_coins --input_dir coin_dataset/target_set --output_dir output
```

### Step 3: Run Detection + Classification on a Single Image (Week 2)
Detect coins in an image and print per-coin denominations and subtotal using `config/reference_features.json`:
```bash
python -m src.classify_coins --image coin_dataset/target_set/image_85.jpg --config config/reference_features.json
```

### Step 4: Run Unified End-to-End Pipeline (`src/main.py`)
Run detection, classification, console logging (`Total Amount: X.XX €`), and `Tot : X.XX €` visual annotations across `target_set/` or a single image:
```bash
python -m src.main --input coin_dataset/target_set --config config/reference_features.json --output output/
python -m src.main --image coin_dataset/target_set/image_85.jpg --config config/reference_features.json --output output/
```

---

## Expected System Output

### 1. Console Output Format
The pipeline outputs the count, individual coin denominations (formatted to 3 decimal places), the image partial subtotal, and the global total across all images:

```text
image_85.jpg 5 coin(s) found:
Coin 1 {value: 1.000}
Coin 2 {value: 0.200}
Coin 3 {value: 0.100}
Coin 4 {value: 2.000}
Coin 5 {value: 0.050}
Partial Amount {value: 3.350}

image_86.jpg 3 coin(s) found:
Coin 1 {value: 0.500}
Coin 2 {value: 0.020}
Coin 3 {value: 0.100}
Partial Amount {value: 0.620}

...

Total Amount: 142.850 €
```

### 2. Visual Output
For each image, an annotated copy is written to `output/` featuring:
* Fitted colored ellipses/circles outlining every coin contour.
* Denomination text tags near each detected coin center.
* An overlay badge in the top-left corner displaying the computed subtotal (e.g. `Tot : 3.35 €`).

---

## Team Workstreams & Responsibilities

| Workstream | Owner | Core Responsibilities |
| :--- | :---: | :--- |
| **Track A: Detection & Geometry** | **Partner A** | Image preprocessing, multi-channel edge/mask extraction, morphological filtering, touching coin separation (distance transform + watershed), ellipse fitting, and major-axis estimation. |
| **Track B: Classification & Reporting** | **Partner B** | Calibration script (`reference_set`), inner/outer concentric ring color extraction, bimetallic contrast verification, scale-normalized classifier, denomination summation, and visual overlay generation. |
| **Joint Work** | **Both** | Pipeline integration, edge-case threshold tuning across all 142 target images, error analysis, and technical report writing. |

---

## 4-Week Development Roadmap

* **Week 1: Baseline Segmentation & Calibration**
  * Dataset exploration across lighting/background conditions.
  * Partner A: Prototype `detect_coins.py` (Hough localization & ellipse fitting on sample target images).
  * Partner B: Build `calibrate_reference.py` (adaptive Gaussian segmentation, concentric zone CIELAB/HSV medians, and ratios saved to `config/reference_features.json`).
* **Week 2: Robust Detection & Scale-Invariant Classification**
  * Partner A: Harden `detect_coins.py` across `target_set/` (median+bilateral denoising, CLAHE, multi-pass `HOUGH_GRADIENT_ALT` with oblique y-stretch, radial coherence & Lab contrast gates, and ellipse IoS NMS).
  * Partner B: Build `classify_coins.py` (auto R↔B channel normalization, 2D chroma bimetallic test, scene white-point offset, and perspective-aware / joint scale ratio matching).
* **Week 3: Integration, Validation & Polish**
  * Unify modules into `main.py` with exact console (`Total Amount`) and visual (`Tot : X.XX €`) output specifications.
  * Systematic error analysis on `target_set`; tune color/scale thresholds for remaining edge cases.
  * Finalize docstrings and explanatory comments across all modules.
* **Week 4: Technical Report & Final Package** *(Upcoming)*
  * Compute quantitative metrics: detection precision/recall, classification accuracy, mean monetary error.
  * Compile the Technical Project Report (PDF) covering methodology, design decisions, results, and failure modes.

---

## Academic Integrity & License
This project is developed for academic evaluation. All computer vision algorithms are implemented using classical computer vision principles without pre-trained deep learning networks.
