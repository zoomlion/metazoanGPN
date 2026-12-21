"""Plot the real-instance TFBS perturbation results (flank readout)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GROUP_COLORS = {
    "animal": "#d62728",
    "plant": "#2ca02c",
    "shared": "#1f77b4",
    "negative": "#7f7f7f",
}


def load(root: Path) -> pd.DataFrame:
    paths = sorted(root.glob("**/tfbs_perturbation.parquet"))
    if not paths:
        raise SystemExit(f"no tfbs_perturbation.parquet under {root}")
    return pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)


def barplot(frame: pd.DataFrame, out: Path) -> None:
    summary = (
        frame.groupby(["name", "group"], as_index=False)
        .agg(mean=("delta_flank", "mean"), sd=("delta_flank", "std"), n=("delta_flank", "size"))
        .sort_values("mean")
    )
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    colors = [GROUP_COLORS.get(g, "grey") for g in summary["group"]]
    ax.barh(summary["name"], summary["mean"], xerr=summary["sd"], color=colors, alpha=0.85)
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("flank readout: mean Delta")
    ax.set_title("real motif vs column-shuffled PWM (flank readout)")
    handles = [plt.Line2D([0], [0], color=c, lw=6) for c in GROUP_COLORS.values()]
    ax.legend(handles, GROUP_COLORS.keys(), title="group", loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def scatter(frame: pd.DataFrame, out: Path) -> None:
    summary = (
        frame.groupby(["name", "group"], as_index=False)
        .agg(flank=("delta_flank", "mean"), motif=("delta_motif", "mean"))
    )
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    for _, row in summary.iterrows():
        ax.scatter(row["flank"], row["motif"], color=GROUP_COLORS.get(row["group"], "grey"), s=50)
        ax.annotate(row["name"], (row["flank"], row["motif"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    lim = max(abs(summary[["flank", "motif"]].to_numpy()).max() * 1.2, 0.5)
    ax.plot([-lim, lim], [-lim, lim], color="black", linewidth=0.8, linestyle="--")
    ax.axhline(0, color="grey", linewidth=0.5)
    ax.axvline(0, color="grey", linewidth=0.5)
    ax.set_xlabel("flank readout Delta")
    ax.set_ylabel("motif readout Delta")
    ax.set_title("flank vs motif readout")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def heatmap(frame: pd.DataFrame, out: Path) -> None:
    pivot = frame.pivot_table(index="name", columns="block", values="delta_flank", aggfunc="mean")
    order = frame.groupby("name")["delta_flank"].mean().sort_values().index
    pivot = pivot.loc[order]
    fig, ax = plt.subplots(figsize=(10, 5.0))
    vmax = max(abs(np.nanmax(pivot.to_numpy())), abs(np.nanmin(pivot.to_numpy())), 0.5)
    im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=8)
    ax.set_xlabel("CNE block")
    ax.set_title("flank readout Delta (real - column-shuffled PWM)")
    fig.colorbar(im, ax=ax, label="Delta")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def boxplot(frame: pd.DataFrame, out: Path) -> None:
    groups = ["animal", "plant", "shared", "negative"]
    data = [frame[frame.group == g]["delta_flank"].values for g in groups]
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    bp = ax.boxplot([d for d in data if len(d)], patch_artist=True, showfliers=False)
    labels = [g for g, d in zip(groups, data) if len(d)]
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=20)
    for patch, group in zip(bp["boxes"], labels):
        patch.set_facecolor(GROUP_COLORS[group])
        patch.set_alpha(0.75)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_ylabel("flank readout Delta")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    frame = load(args.root)
    barplot(frame, args.root / "pert_flank_barplot.png")
    scatter(frame, args.root / "pert_flank_vs_motif.png")
    heatmap(frame, args.root / "pert_flank_heatmap.png")
    boxplot(frame, args.root / "pert_flank_boxplot.png")
    print(f"wrote figures under {args.root}")


if __name__ == "__main__":
    main()
