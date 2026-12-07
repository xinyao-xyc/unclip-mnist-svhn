"""Step 5(c): summarize the already-completed embedding ablations.

The uploaded project already contains main/allpos/dim8/dim256 ablation metrics
and style probes. This script uses those saved results (no retraining) to create
a compact table and a style-probe heatmap.

Run from project root:
  python scripts/09_step5c_ablation_summary.py
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as C


def read_csv(path: Path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def main():
    summary_path = C.RESULTS_DIR / "embedding_summary.csv"
    probes_path = C.RESULTS_DIR / "embedding_style_probes.csv"
    if not summary_path.exists() or not probes_path.exists():
        raise FileNotFoundError("Missing embedding_summary.csv or embedding_style_probes.csv. "
                                "These should be included in the project bundle.")

    summary = read_csv(summary_path)
    probes = read_csv(probes_path)
    required_tags = {"main", "allpos", "dim8", "dim256"}
    found_tags = {r["tag"] for r in summary}
    if not required_tags.issubset(found_tags):
        raise ValueError(f"Expected ablation tags {sorted(required_tags)}, found {sorted(found_tags)}")

    style_r2 = defaultdict(dict)
    for r in probes:
        style_r2[(r["tag"], r["domain"])][r["stat"]] = float(r["test_r2"])

    rows = []
    for r in summary:
        tag = r["tag"]
        mnist_vals = list(style_r2[(tag, "mnist")].values())
        svhn_vals = list(style_r2[(tag, "svhn")].values())
        rows.append({
            "tag": tag,
            "embedding_dim": int(r["dim"]),
            "positive_definition": r["positives"],
            "MNIST_digit_probe_accuracy": float(r["digit_probe_mnist"]),
            "SVHN_digit_probe_accuracy": float(r["digit_probe_svhn"]),
            "MNIST_to_SVHN_precision_at_10": float(r["p@10_mnist->svhn"]),
            "SVHN_to_MNIST_precision_at_10": float(r["p@10_svhn->mnist"]),
            "mean_MNIST_style_probe_test_R2": float(np.mean(mnist_vals)),
            "mean_SVHN_style_probe_test_R2": float(np.mean(svhn_vals)),
        })
    out_csv = C.RESULTS_DIR / "step5c_embedding_ablation_summary.csv"
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    order = ["mnist:ink", "mnist:slant", "mnist:width", "svhn:brightness", "svhn:contrast",
             "svhn:mean_R", "svhn:mean_G", "svhn:mean_B"]
    tags = ["main", "allpos", "dim8", "dim256"]
    matrix = np.zeros((len(tags), len(order)), dtype=float)
    for i, tag in enumerate(tags):
        for j, col in enumerate(order):
            domain, stat = col.split(":", 1)
            matrix[i, j] = style_r2[(tag, domain)][stat]

    fig, ax = plt.subplots(figsize=(12, 4.2))
    im = ax.imshow(matrix, aspect="auto", cmap="coolwarm", vmin=min(-0.05, matrix.min()),
                   vmax=max(0.60, matrix.max()))
    ax.set_yticks(range(len(tags)), tags)
    ax.set_xticks(range(len(order)), order, rotation=35, ha="right")
    ax.set_title("Step 5(c): Style information in frozen embeddings (test R²)")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="Test R²")
    fig.tight_layout()
    out_fig = C.FIG_DIR / "step5c_embedding_style_probe_heatmap.png"
    fig.savefig(out_fig, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("Saved:", out_csv)
    print("Saved:", out_fig)
    print("\nSummary:")
    for row in rows:
        print(row)
    print("\nThese are existing embedding-ablation results; no embedding retraining was performed.")


if __name__ == "__main__":
    main()
