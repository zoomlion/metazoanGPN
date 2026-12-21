"""Nature-style nucleotide-dependency figure with aligned motif annotations.

Loads an existing dependency map (and optional fast map) and redraws it with
the GPN-Star / Nature colour scheme (blue-white-red), a motif track that shares
the target axis, and clean axes.

Example:
    PYTHONPATH=src:repo/src python scripts/plot_cne_dependency.py \
      --slow benchmark/results/tfbs/cne_dependency/dependency.npy \
      --fast benchmark/results/tfbs/cne_dependency/dependency_fast.npy \
      --meta benchmark/results/tfbs/cne_dependency/meta.json \
      --out-dir benchmark/results/tfbs/cne_dependency
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

MOTIF_COLORS = ["#4C72B0", "#C44E52", "#55A868", "#8172B2", "#CCB974", "#64B5CD"]


def style_axis(ax: plt.Axes) -> None:
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(labelsize=7, width=0.6, length=3)
    ax.set_facecolor("white")


def draw_track(track_ax: plt.Axes, hits: list[dict], length: int) -> None:
    track_ax.set_xlim(-0.5, length - 0.5)
    track_ax.set_ylim(0, 1)
    track_ax.set_yticks([])
    track_ax.set_ylabel("motifs", fontsize=8)
    for index, hit in enumerate(hits):
        color = MOTIF_COLORS[index % len(MOTIF_COLORS)]
        start, stop = hit["start"], hit["stop"]
        track_ax.add_patch(Rectangle((start - 0.5, 0.12), stop - start, 0.76, color=color, alpha=0.9))
        track_ax.text((start + stop) / 2, 0.5, hit["name"], ha="center", va="center",
                      fontsize=7, color="white", rotation=90)
    for spine in ("top", "right", "left", "bottom"):
        track_ax.spines[spine].set_visible(False)


def draw_map(ax: plt.Axes, dependency: np.ndarray, hits: list[dict], vmax: float, title: str) -> plt.Axes:
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("white")
    im = ax.imshow(dependency, cmap=cmap, vmin=0, vmax=vmax, aspect="auto",
                   interpolation="nearest", origin="upper")
    ax.set_xlim(-0.5, dependency.shape[1] - 0.5)
    ax.set_ylim(dependency.shape[0] - 0.5, -0.5)
    ax.set_xlabel("target position", fontsize=8)
    ax.set_ylabel("query position", fontsize=8)
    ax.set_title(title, fontsize=8, pad=4)
    style_axis(ax)
    for index, hit in enumerate(hits):
        color = MOTIF_COLORS[index % len(MOTIF_COLORS)]
        start, stop = hit["start"], hit["stop"]
        ax.add_patch(Rectangle((start - 0.5, start - 0.5), stop - start, stop - start,
                               fill=False, edgecolor=color, linewidth=1.1))
    return im


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slow", type=Path, required=True)
    parser.add_argument("--fast", type=Path, default=None)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--percentile", type=float, default=99.0)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    slow = np.load(args.slow)
    meta = json.loads(args.meta.read_text())
    hits = meta.get("hits", [])
    length = slow.shape[0]
    vmax = float(np.nanpercentile(slow, args.percentile))
    fast = np.load(args.fast) if args.fast and args.fast.is_file() else None

    # single-map figure
    fig, (track_ax, ax) = plt.subplots(
        2, 1, figsize=(6.4, 6.8), gridspec_kw={"height_ratios": [0.8, 8]}, sharex=True
    )
    draw_track(track_ax, hits, length)
    im = draw_map(ax, slow, hits, vmax,
                  f"{meta.get('chrom')}:{meta.get('start')}-{meta.get('end')}  "
                  f"query={meta.get('query_species')}")
    fig.colorbar(im, ax=ax, label="max |log-odds|", fraction=0.035, pad=0.02)
    fig.tight_layout()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_dir / "cne_dependency_map_nature.png", dpi=300)
    plt.close(fig)

    # comparison figure
    if fast is not None:
        mask = np.isfinite(slow) & np.isfinite(fast) & ~np.eye(length, dtype=bool)
        x, y = slow[mask], fast[mask]
        pearson = float(np.corrcoef(x, y)[0, 1])
        from pandas import Series
        spearman = float(Series(x).rank().corr(Series(y).rank()))

        fig, axes = plt.subplots(
            2, 2, figsize=(9.0, 7.2),
            gridspec_kw={"height_ratios": [0.8, 8], "width_ratios": [1, 1]},
        )
        draw_track(axes[0, 0], hits, length)
        draw_track(axes[0, 1], hits, length)
        im0 = draw_map(axes[1, 0], slow, hits, vmax, "slow: per-target mask")
        im1 = draw_map(axes[1, 1], fast, hits, vmax, "fast: one forward / substitution")
        fig.colorbar(im1, ax=axes[1, 1], label="max |log-odds|", fraction=0.035, pad=0.02)
        fig.tight_layout()
        fig.savefig(args.out_dir / "fast_vs_slow_nature.png", dpi=300)
        plt.close(fig)

        # scatter
        fig, ax = plt.subplots(figsize=(4.2, 4.0))
        ax.scatter(x[::50], y[::50], s=3, alpha=0.25, color="#4C72B0", linewidths=0)
        ax.set_xlabel("slow dependency", fontsize=8)
        ax.set_ylabel("fast dependency", fontsize=8)
        ax.set_title(f"Pearson={pearson:.2f}, Spearman={spearman:.2f}", fontsize=8)
        style_axis(ax)
        fig.tight_layout()
        fig.savefig(args.out_dir / "fast_vs_slow_scatter_nature.png", dpi=300)
        plt.close(fig)

    print(f"wrote figures under {args.out_dir}")


if __name__ == "__main__":
    main()
