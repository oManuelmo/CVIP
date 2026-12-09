"""
analyze_results.py
==================
Read the manually-annotated results CSV and generate plots for the
Results / Error Analysis chapter.

Usage:
  python -m src.printers.analyze_results --csv results.csv --out figs/results
"""

import argparse
import csv
import sys
from pathlib import Path
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt


project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------

def load_rows(csv_path):
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            # Clean and convert
            r = {
                "image": row["image_name"].strip(),
                "real_coins": int(row["real_coins"]),
                "real_value": float(row["real_value"]),
                "pred_coins": int(row["predicted_coins"]),
                "pred_value": float(row["predicted_value"]),
                "correct_coins": int(row["correct_coins"]),
                "correct_value": float(row["correct_value"]),
                "error_type": row["error_type"].strip(),
                "wrong_bim": int(row["wrong_bimetallic"]),
                "wrong_gold": int(row["wrong_nordic_gold"]),
                "wrong_cop": int(row["wrong_copper_steel"]),
                "bad_ellipses": int(row["bad_ellipses"]),
            }
            rows.append(r)
    return rows


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(rows):
    m = {}
    m["n_images"] = len(rows)
    m["real_coins"] = sum(r["real_coins"] for r in rows)
    m["pred_coins"] = sum(r["pred_coins"] for r in rows)
    m["correct_coins"] = sum(r["correct_coins"] for r in rows)
    m["real_value"] = sum(r["real_value"] for r in rows)
    m["pred_value"] = sum(r["pred_value"] for r in rows)
    m["correct_value"] = sum(r["correct_value"] for r in rows)
    m["bad_ellipses"] = sum(r["bad_ellipses"] for r in rows)
    m["wrong_bim"] = sum(r["wrong_bim"] for r in rows)
    m["wrong_gold"] = sum(r["wrong_gold"] for r in rows)
    m["wrong_cop"] = sum(r["wrong_cop"] for r in rows)

    # Detection completeness
    m["images_all_detected"] = sum(1 for r in rows if r["pred_coins"] == r["real_coins"])
    m["images_missed"] = sum(1 for r in rows if r["pred_coins"] < r["real_coins"])
    m["images_extra"] = sum(1 for r in rows if r["pred_coins"] > r["real_coins"])

    # Classification success
    m["images_all_correct"] = sum(
        1 for r in rows
        if r["correct_coins"] == r["real_coins"] and r["pred_coins"] == r["real_coins"]
    )
    m["images_partial"] = sum(
        1 for r in rows
        if 0 < r["correct_coins"] < r["real_coins"]
    )
    m["images_total_wrong"] = sum(1 for r in rows if r["correct_coins"] == 0)

    # Errors WITHOUT bad ellipses (pure classification errors)
    m["errors_pure_classification"] = sum(
        1 for r in rows
        if r["error_type"] and r["bad_ellipses"] == 0 and r["correct_coins"] < r["real_coins"]
    )
    # Errors WITH bad ellipses (detection-induced)
    m["errors_with_bad_ellipse"] = sum(
        1 for r in rows
        if r["error_type"] and r["bad_ellipses"] > 0 and r["correct_coins"] < r["real_coins"]
    )

    m["recall"] = m["correct_coins"] / m["real_coins"] if m["real_coins"] else 0
    m["precision"] = m["correct_coins"] / m["pred_coins"] if m["pred_coins"] else 0
    m["accuracy"] = m["correct_coins"] / m["pred_coins"] if m["pred_coins"] else 0
    m["value_error"] = abs(m["pred_value"] - m["real_value"]) / m["real_value"] if m["real_value"] else 0
    m["value_accuracy"] = m["correct_value"] / m["real_value"] if m["real_value"] else 0
    return m


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_1_detection_completeness(rows, m, out):
    """Bar: how many images had all coins detected, missed, or extra."""
    labels = ["All coins\ndetected", "Missed\ncoins", "Extra\nfalse detections"]
    values = [m["images_all_detected"], m["images_missed"], m["images_extra"]]
    colors = ["#2ecc71", "#e74c3c", "#f39c12"]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, values, color=colors, edgecolor="black")
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width()/2, v + 0.5, str(v), ha="center", fontsize=12)
    ax.set_ylabel("Number of images")
    ax.set_title("Detection completeness per image")
    ax.set_ylim(0, max(values) * 1.2 + 1)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "01_detection_completeness.png", dpi=150)
    plt.close(fig)


def plot_2_classification_success(rows, m, out):
    """Bar: images fully correct, partially correct, totally wrong."""
    labels = ["All coins\ncorrect", "Partially\ncorrect", "All coins\nwrong"]
    values = [m["images_all_correct"], m["images_partial"], m["images_total_wrong"]]
    colors = ["#2ecc71", "#f39c12", "#e74c3c"]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, values, color=colors, edgecolor="black")
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width()/2, v + 0.5, str(v), ha="center", fontsize=12)
    ax.set_ylabel("Number of images")
    ax.set_title("Classification success per image")
    ax.set_ylim(0, max(values) * 1.2 + 1)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "02_classification_success.png", dpi=150)
    plt.close(fig)


def plot_3_error_attribution(rows, m, out):
    """Bar: errors with vs without bad ellipses."""
    labels = ["Pure classification\nerror (good ellipse)", "Error with\nbad ellipse"]
    values = [m["errors_pure_classification"], m["errors_with_bad_ellipse"]]
    colors = ["#3498db", "#e74c3c"]

    fig, ax = plt.subplots(figsize=(6, 5))
    bars = ax.bar(labels, values, color=colors, edgecolor="black")
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width()/2, v + 0.3, str(v), ha="center", fontsize=12)
    ax.set_ylabel("Number of images")
    ax.set_title("Error attribution: classification vs detection")
    ax.set_ylim(0, max(values) * 1.3 + 1)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "03_error_attribution.png", dpi=150)
    plt.close(fig)


def plot_4_bad_ellipses_histogram(rows, out):
    """Histogram of bad_ellipses per image."""
    counts = [r["bad_ellipses"] for r in rows]
    max_b = max(counts) if counts else 0
    bins = np.arange(0, max_b + 2) - 0.5

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(counts, bins=bins, color="#9b59b6", edgecolor="black")
    ax.set_xlabel("Number of bad ellipses in image")
    ax.set_ylabel("Number of images")
    ax.set_title("Distribution of bad ellipses per image")
    ax.set_xticks(range(0, max_b + 1))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "04_bad_ellipses_histogram.png", dpi=150)
    plt.close(fig)


def plot_5_wrong_by_material(rows, m, out):
    """Bar: wrong coins by material group."""
    labels = ["Bimetallic\n(1€, 2€)", "Nordic gold\n(10c, 20c, 50c)", "Copper-steel\n(1c, 2c, 5c)"]
    values = [m["wrong_bim"], m["wrong_gold"], m["wrong_cop"]]
    colors = ["#f39c12", "#f1c40f", "#e67e22"]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, values, color=colors, edgecolor="black")
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width()/2, v + 0.3, str(v), ha="center", fontsize=12)
    ax.set_ylabel("Number of wrong coins")
    ax.set_title("Wrong classifications by material group")
    ax.set_ylim(0, max(values) * 1.2 + 1)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "05_wrong_by_material.png", dpi=150)
    plt.close(fig)


def plot_6_error_type_frequency(rows, out):
    """Bar: frequency of each error_type label."""
    counter = Counter()
    for r in rows:
        raw = r["error_type"]
        if not raw:
            continue
        for tag in raw.split(","):
            tag = tag.strip()
            if tag:
                counter[tag] += 1

    if not counter:
        return
    labels, values = zip(*counter.most_common())
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(labels, values, color="#1abc9c", edgecolor="black")
    for b, v in zip(bars, values):
        ax.text(v + 0.2, b.get_y() + b.get_height()/2, str(v), va="center", fontsize=11)
    ax.set_xlabel("Number of images")
    ax.set_title("Frequency of each error type")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "06_error_type_frequency.png", dpi=150)
    plt.close(fig)


def plot_7_value_accuracy(rows, m, out):
    """Bar: real vs predicted vs correctly-classified value."""
    labels = ["Real value", "Predicted value", "Correctly\nclassified value"]
    values = [m["real_value"], m["pred_value"], m["correct_value"]]
    colors = ["#34495e", "#e74c3c", "#2ecc71"]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, values, color=colors, edgecolor="black")
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width()/2, v + 1, f"{v:.2f}€", ha="center", fontsize=11)
    ax.set_ylabel("Total value (€)")
    ax.set_title("Monetary value: real vs predicted vs correct")
    ax.set_ylim(0, max(values) * 1.15)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "07_value_accuracy.png", dpi=150)
    plt.close(fig)


def plot_8_detection_vs_classification(rows, out):
    """Scatter: real_coins vs correct_coins, colour by bad_ellipses."""
    import numpy as np

    fig, ax = plt.subplots(figsize=(8, 6))

    # Jitter to separate overlapping points
    jitter = 0.15
    xs = np.array([r["real_coins"] for r in rows], dtype=float)
    ys = np.array([r["correct_coins"] for r in rows], dtype=float)
    xs_j = xs + np.random.uniform(-jitter, jitter, len(xs))
    ys_j = ys + np.random.uniform(-jitter, jitter, len(ys))

    colors = ["#e74c3c" if r["bad_ellipses"] > 0 else "#2ecc71" for r in rows]

    # Plot the points
    ax.scatter(xs_j, ys_j, c=colors, alpha=0.6, edgecolor="black", s=60)

    # Diagonal (perfect classification)
    max_n = max(max(xs), max(ys)) + 1
    ax.plot([0, max_n], [0, max_n], "k--", alpha=0.5, label="Perfect (y = x)")

    # Dummy points for the legend
    ax.scatter([], [], c="#2ecc71", label="No bad ellipse", alpha=0.6, edgecolor="black", s=60)
    ax.scatter([], [], c="#e74c3c", label="With bad ellipse", alpha=0.6, edgecolor="black", s=60)

    # Single legend call, with explicit handles
    ax.legend(loc="upper left")
    ax.set_xlabel("Real number of coins")
    ax.set_ylabel("Correctly classified coins")
    ax.set_title("Detection vs classification per image")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "08_detection_vs_classification.png", dpi=150)
    plt.close(fig)


def plot_9_error_by_image(rows, out):
    """Stacked bar: per-image breakdown of correct vs wrong vs missed."""
    names = [r["image"] for r in rows]
    correct = [r["correct_coins"] for r in rows]
    wrong = [max(0, r["pred_coins"] - r["correct_coins"]) for r in rows]
    missed = [max(0, r["real_coins"] - r["pred_coins"]) for r in rows]

    fig, ax = plt.subplots(figsize=(18, 5))
    x = np.arange(len(names))
    ax.bar(x, correct, color="#2ecc71", label="Correct")
    ax.bar(x, wrong, bottom=correct, color="#e74c3c", label="Wrong")
    ax.bar(x, missed, bottom=np.array(correct) + np.array(wrong),
           color="#f39c12", label="Missed")
    ax.set_xticks(x[::10])
    ax.set_xticklabels([names[i] for i in range(0, len(names), 10)], rotation=90, fontsize=7)
    ax.set_ylabel("Number of coins")
    ax.set_title("Per-image breakdown: correct vs wrong vs missed")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "09_error_by_image.png", dpi=150)
    plt.close(fig)
    
def plot_10_value_error_distribution(rows, out):
    """Histogram of per-image absolute value error."""
    errors = [abs(r["pred_value"] - r["real_value"]) for r in rows]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(errors, bins=20, color="#3498db", edgecolor="black")
    ax.set_xlabel("Absolute value error (€)")
    ax.set_ylabel("Number of images")
    ax.set_title("Distribution of per-image value error")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "10_value_error_distribution.png", dpi=150)
    plt.close(fig)

def plot_11_single_vs_multi(rows, out):
    """Bar: accuracy for images with 1 coin vs images with 2+ coins."""
    single = [r for r in rows if r["real_coins"] == 1]
    multi = [r for r in rows if r["real_coins"] > 1]

    def acc(rs):
        real = sum(r["real_coins"] for r in rs)
        correct = sum(r["correct_coins"] for r in rs)
        return correct / real if real else 0

    labels = [f"1 coin\n(n={len(single)} imgs)", f"2+ coins\n(n={len(multi)} imgs)"]
    values = [acc(single), acc(multi)]
    colors = ["#e67e22", "#3498db"]

    fig, ax = plt.subplots(figsize=(6, 5))
    bars = ax.bar(labels, values, color=colors, edgecolor="black")
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width()/2, v + 0.01, f"{v:.1%}", ha="center", fontsize=12)
    ax.set_ylabel("Classification accuracy")
    ax.set_title("Accuracy: single-coin vs multi-coin images")
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "11_single_vs_multi.png", dpi=150)
    plt.close(fig)

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="results.csv")
    parser.add_argument("--out", default="figs/results")
    args = parser.parse_args()

    csv_path = project_root / args.csv
    out = project_root / args.out
    out.mkdir(parents=True, exist_ok=True)

    rows = load_rows(csv_path)
    m = compute_metrics(rows)

    # Print summary
    print("=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"Images: {m['n_images']}")
    print(f"Real coins: {m['real_coins']}   Predicted: {m['pred_coins']}   Correct: {m['correct_coins']}")
    print(f"Detection recall: {m['recall']:.2%}")
    print(f"Detection precision: {m['precision']:.2%}")
    print(f"Classification accuracy: {m['accuracy']:.2%}")
    print(f"Real value: {m['real_value']:.2f}€")
    print(f"Predicted value: {m['pred_value']:.2f}€")
    print(f"Value accuracy: {m['value_accuracy']:.2%}")
    print(f"Value error: {m['value_error']:.2%}")
    print()
    print(f"Images with all coins detected: {m['images_all_detected']}")
    print(f"Images with missed coins: {m['images_missed']}")
    print(f"Images with extra detections: {m['images_extra']}")
    print(f"Images fully correct: {m['images_all_correct']}")
    print(f"Images partially correct: {m['images_partial']}")
    print(f"Images fully wrong: {m['images_total_wrong']}")
    print(f"Pure classification errors (no bad ellipses): {m['errors_pure_classification']}")
    print(f"Errors with bad ellipses: {m['errors_with_bad_ellipse']}")
    print(f"Total bad ellipses: {m['bad_ellipses']}")
    print(f"Wrong bimetallic: {m['wrong_bim']}")
    print(f"Wrong nordic gold: {m['wrong_gold']}")
    print(f"Wrong copper-steel: {m['wrong_cop']}")
    print()
    print("Generating plots...")

    plot_1_detection_completeness(rows, m, out)
    plot_2_classification_success(rows, m, out)
    plot_3_error_attribution(rows, m, out)
    plot_4_bad_ellipses_histogram(rows, out)
    plot_5_wrong_by_material(rows, m, out)
    plot_6_error_type_frequency(rows, out)
    plot_7_value_accuracy(rows, m, out)
    plot_8_detection_vs_classification(rows, out)
    plot_9_error_by_image(rows, out)
    plot_10_value_error_distribution(rows, out)
    plot_11_single_vs_multi(rows, out)

    print(f"Done. Plots saved to {out}/")


if __name__ == "__main__":
    main()