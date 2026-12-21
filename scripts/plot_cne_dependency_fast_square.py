"""Square, Nature-style fast nucleotide-dependency map with aligned motifs."""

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--percentile", type=float, default=99.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    dependency = np.load(args.fast)
    meta = json.loads(args.meta.read_text())
    hits = meta.get("hits", [])
    length = dependency.shape[0]
    vmax = float(np.nanpercentile(dependency, args.percentile))

    fig, (track_ax, ax) = plt.subplots(
        2, 1, figsize=(6.8, 7.8), gridspec_kw={"height_ratios": [0.7, 8]}, sharex=True
    )
    track_ax.set_xlim(-0.5, length - 0.5)
    track_ax.set_ylim(0, 1)
    track_ax.set_yticks([])
    track_ax.set_ylabel("motifs", fontsize=8)
    for index, hit in enumerate(hits):
        color = MOTIF_COLORS[index % len(MOTIF_COLORS)]
        start, stop = hit["start"], hit["stop"]
        track_ax.add_patch(Rectangle((start - 0.5, 0.1), stop - start, 0.8, color=color, alpha=0.9))
        track_ax.text((start + stop) / 2, 0.5, hit["name"], ha="center", va="center",
                      fontsize=7, color="white", rotation=90)
    for spine in ("top", "right", "left", "bottom"):
        track_ax.spines[spine].set_visible(False)

    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("white")
    im = ax.imshow(
        dependency, cmap=cmap, vmin=0, vmax=vmax,
        aspect="equal", origin="upper", interpolation="nearest",
    )
    ax.set_xlim(-0.5, length - 0.5)
    ax.set_ylim(length - 0.5, -0.5)
    ax.set_xlabel("target position", fontsize=8)
    ax.set_ylabel("query position", fontsize=8)
    ax.set_title(
        f"{meta.get('chrom')}:{meta.get('start')}-{meta.get('end')}  "
        f"query={meta.get('query_species')}", fontsize=8, pad=4,
    )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(labelsize=7, width=0.6, length=3)
    for index, hit in enumerate(hits):
        color = MOTIF_COLORS[index % len(MOTIF_COLORS)]
        start, stop = hit["start"], hit["stop"]
        ax.add_patch(Rectangle((start - 0.5, start - 0.5), stop - start, stop - start,
                               fill=False, edgecolor=color, linewidth=1.1))
    fig.colorbar(im, ax=ax, label="max |log-odds|", fraction=0.035, pad=0.02)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300)
    plt.close(fig)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
