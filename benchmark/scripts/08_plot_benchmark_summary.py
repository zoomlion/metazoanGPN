"""Single combined benchmark figure (2x3 panels) exported as PDF + PNG.

Panels:
  (a) ROC, held-out CNE elements
  (b) ROC, all CNE
  (c) precision-recall, all CNE
  (d) constraint-score distributions (ours, all CNE)
  (e) our LLR vs official GPN-Star V100 LLR, all CNE
  (f) B1 self-consistency (native vs shuffled loss, masked recovery)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BENCH = Path(__file__).resolve().parents[1]
CLADE = os.environ.get("GPN_CLADE", "Gnathostomata")
RAW = BENCH / "data/raw/songlab"
INTERIM = BENCH / "data/interim" / CLADE / "variants_in_cne"
SCORES = BENCH / "results" / CLADE / "scores"
METRICS = BENCH / "results" / CLADE / "metrics"
FIG = BENCH / "results" / CLADE / "figures"

PREDICTORS = [
    ("ours", "ours 25M CNE", -1.0, "#d62728"),
    ("official_v100", "official V100 200M", -1.0, "#1f77b4"),
    ("phyloP100", "phyloP100", 1.0, "#2ca02c"),
    ("phastCons100", "phastCons100", 1.0, "#ff7f0e"),
]


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    cumulative = np.concatenate([[0], np.cumsum(counts)])[:-1]
    ranks = (cumulative + (counts + 1) / 2.0)[inverse]
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    n_pos = int(y.sum())
    return float(precision[y == 1].mean()) if n_pos else float("nan")


def roc_points(y: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    return (
        np.concatenate([[0.0], fp / (len(y) - y.sum())]),
        np.concatenate([[0.0], tp / y.sum()]),
    )


def pr_points(y: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    recall = tp / y.sum()
    return np.concatenate([[0.0], recall]), np.concatenate([[1.0], precision])


def load_gnomad() -> pd.DataFrame:
    frame = pd.read_parquet(INTERIM / "gnomad_balanced.parquet").reset_index(drop=True)
    frame["ours"] = pd.read_parquet(SCORES / "gnomad_balanced__ours.parquet")["score"].to_numpy()
    repo = RAW / "gnomad_balanced"
    for column, filename in (
        ("official_v100", "GPN-Star-V100.parquet"),
        ("phyloP100", "PhyloP-V100.parquet"),
        ("phastCons100", "PhastCons-V100.parquet"),
    ):
        frame[column] = pd.read_parquet(repo / "predictions" / filename)["score"].to_numpy()[
            frame.row_id.to_numpy()
        ]
    return frame


def panel_roc(ax, frame: pd.DataFrame, title: str) -> None:
    y = frame.y.to_numpy()
    for column, label, sign, color in PREDICTORS:
        scores = sign * frame[column].to_numpy(float)
        fpr, tpr = roc_points(y, scores)
        ax.plot(fpr, tpr, color=color, lw=1.8, label=f"{label}  AUC={auroc(y, scores):.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8, framealpha=1.0)
    ax.grid(alpha=0.3)


def panel_pr(ax, frame: pd.DataFrame, title: str) -> None:
    y = frame.y.to_numpy()
    for column, label, sign, color in PREDICTORS:
        scores = sign * frame[column].to_numpy(float)
        recall, precision = pr_points(y, scores)
        ax.plot(recall, precision, color=color, lw=1.8, label=f"{label}  AP={average_precision(y, scores):.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="lower left", fontsize=8, framealpha=1.0)
    ax.grid(alpha=0.3)


def panel_scores(ax, frame: pd.DataFrame, title: str) -> None:
    y = frame.y.to_numpy()
    scores = -frame.ours.to_numpy(float)
    bins = np.linspace(np.percentile(scores, 0.5), np.percentile(scores, 99.5), 40)
    ax.hist(scores[y == 1], bins=bins, density=True, alpha=0.6, color="#d62728", label="rare / constrained (y=1)")
    ax.hist(scores[y == 0], bins=bins, density=True, alpha=0.5, color="#7f7f7f", label="common (y=0)")
    ax.set_xlabel("constraint score (-LLR)")
    ax.set_ylabel("density")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8, framealpha=1.0)
    ax.grid(alpha=0.3)


def panel_scatter(ax, frame: pd.DataFrame) -> None:
    subset = frame if frame is not None else None
    spearman = json.loads((METRICS / "compare_official.json").read_text())["gnomad_balanced"]["all_cne"]["spearman"]
    ax.scatter(frame.official_v100, frame.ours, s=4, alpha=0.2, color="#4c72b0", edgecolors="none")
    ax.set_xlabel("official GPN-Star V100 LLR")
    ax.set_ylabel("ours LLR")
    ax.set_title(f"agreement with official (all CNE)\nSpearman = {spearman}")
    ax.grid(alpha=0.3)


def panel_b1(ax) -> None:
    losses = pd.read_csv(METRICS / "b1_window_losses.csv")
    report = json.loads((METRICS / "b1_sanity.json").read_text())
    bins = np.linspace(0, max(losses.shuffled_loss.max(), 3), 45)
    ax.hist(losses.native_loss, bins=bins, alpha=0.7, color="#2ca02c", label="native alignment")
    ax.hist(losses.shuffled_loss, bins=bins, alpha=0.6, color="#d62728", label="per-species shuffled")
    ax.set_xlabel("masked-LM loss (held-out windows)")
    ax.set_ylabel("windows")
    ax.set_title(f"B1 self-consistency — AUROC {report['native_vs_shuffled_auroc']:.3f}")
    ax.legend(loc="upper right", fontsize=8, framealpha=1.0)
    ax.grid(alpha=0.3)
    ax.text(
        0.97,
        0.42,
        f"single-base recovery\n{report['masked_recovery_accuracy']:.3f}  (random 0.25)",
        transform=ax.transAxes,
        fontsize=8.5,
        ha="right",
        va="center",
        bbox={"facecolor": "white", "alpha": 1.0, "edgecolor": "grey"},
    )


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    frame = load_gnomad()
    held_out = frame[frame.split == "validation"]

    fig = plt.figure(figsize=(18, 12))
    grid = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.26)

    panel_roc(fig.add_subplot(grid[0, 0]), held_out, "gnomAD rare vs common — held-out (n=662)")
    panel_roc(fig.add_subplot(grid[0, 1]), frame, "gnomAD rare vs common — all CNE (n=14,083)")
    panel_pr(fig.add_subplot(grid[0, 2]), frame, "Precision-recall — all CNE")
    panel_scores(fig.add_subplot(grid[1, 0]), frame, "our constraint scores — all CNE")
    panel_scatter(fig.add_subplot(grid[1, 1]), frame)
    panel_b1(fig.add_subplot(grid[1, 2]))

    fig.suptitle(f"GPN-Star 25M {CLADE}-CNE — benchmark summary", fontsize=15)
    fig.savefig(FIG / "benchmark_summary.pdf", bbox_inches="tight")
    fig.savefig(FIG / "benchmark_summary.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / "benchmark_summary.pdf", "and", FIG / "benchmark_summary.png")


if __name__ == "__main__":
    main()
