"""Plot PWM-based TFBS benchmark results (center and per-position)."""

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
    paths = sorted(root.glob("**/tfbs_pwm.parquet"))
    if not paths:
        raise SystemExit(f"no tfbs_pwm.parquet under {root}")
    return pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)


def boxplot(frame: pd.DataFrame, out: Path) -> None:
    modes = [m for m in ["center", "per_position"] if m in set(frame["mode"])]
    fig, axes = plt.subplots(1, len(modes), figsize=(5 * len(modes), 4.4), sharey=True)
    if len(modes) == 1:
        axes = [axes]
    groups = ["animal", "plant", "shared", "negative"]
    for ax, mode in zip(axes, modes):
        data = [frame[(frame["mode"] == mode) & (frame.group == g)]["delta"].values for g in groups]
        bp = ax.boxplot(data, patch_artist=True, showfliers=False)
        ax.set_xticks(range(1, len(groups) + 1))
        ax.set_xticklabels(groups, rotation=20)
        for patch, group in zip(bp["boxes"], groups):
            patch.set_facecolor(GROUP_COLORS[group])
            patch.set_alpha(0.7)
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_title(mode)
        ax.set_ylabel("Delta (instance - shuffled)")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def barplot(frame: pd.DataFrame, out: Path) -> None:
    modes = [m for m in ["center", "per_position"] if m in set(frame["mode"])]
    fig, axes = plt.subplots(1, len(modes), figsize=(7 * len(modes), 7.0), sharex=False)
    if len(modes) == 1:
        axes = [axes]
    for ax, mode in zip(axes, modes):
        sub = frame[frame["mode"] == mode]
        summary = (
            sub.groupby(["matrix_id", "name", "group"], as_index=False)["delta"]
            .agg(["mean", "std", "count"])
            .reset_index()
            .sort_values("mean")
        )
        colors = [GROUP_COLORS.get(g, "grey") for g in summary["group"]]
        ax.barh(summary["name"], summary["mean"], xerr=summary["std"], color=colors, alpha=0.8)
        ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_title(mode)
        ax.set_xlabel("mean Delta")
        ax.tick_params(axis="y", labelsize=7)
    handles = [plt.Line2D([0], [0], color=c, lw=6) for c in GROUP_COLORS.values()]
    axes[-1].legend(handles, GROUP_COLORS.keys(), title="group", loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def scatter(frame: pd.DataFrame, out: Path) -> None:
    if not {"center", "per_position"}.issubset(set(frame["mode"])):
        return
    pivot = frame.groupby(["name", "group", "mode"])["delta"].mean().unstack("mode")
    pivot = pivot.dropna(subset=["center", "per_position"])
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    for (name, group), row in pivot.iterrows():
        ax.scatter(row["center"], row["per_position"], color=GROUP_COLORS.get(group, "grey"), s=40)
        ax.annotate(name, (row["center"], row["per_position"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    lim = max(abs(pivot[["center", "per_position"]].to_numpy()).max() * 1.15, 0.5)
    ax.plot([-lim, lim], [-lim, lim], color="black", linewidth=0.8, linestyle="--")
    ax.axhline(0, color="grey", linewidth=0.5)
    ax.axvline(0, color="grey", linewidth=0.5)
    ax.set_xlabel("center mask Delta")
    ax.set_ylabel("per-position mask Delta")
    ax.set_title("Mask-mode consistency")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def heatmap(frame: pd.DataFrame, out: Path) -> None:
    sub = frame[frame["mode"] == "per_position"]
    if sub.empty:
        return
    pivot = sub.pivot_table(index="name", columns="block", values="delta", aggfunc="mean")
    order = sub.groupby("name")["delta"].mean().sort_values().index
    pivot = pivot.loc[order]
    fig, ax = plt.subplots(figsize=(11, 6.0))
    im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=7)
    ax.set_xlabel("MSA block")
    ax.set_title("per-position Delta (instance - shuffled)")
    fig.colorbar(im, ax=ax, label="Delta")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def zscore_plot(frame: pd.DataFrame, out: Path) -> None:
    summary = (
        frame.groupby(["mode", "matrix_id", "name", "group"], as_index=False)["delta"]
        .mean()
        .rename(columns={"delta": "mean_delta"})
    )
    null = frame[frame.family == "random"].groupby("mode")["delta"].agg(["mean", "std"])
    summary["z_score"] = [
        (row.mean_delta - null.loc[row.mode, "mean"]) / null.loc[row.mode, "std"]
        if row.mode in null.index and null.loc[row.mode, "std"] > 0
        else np.nan
        for row in summary.itertuples()
    ]
    modes = [m for m in ["center", "per_position"] if m in set(summary["mode"])]
    fig, axes = plt.subplots(1, len(modes), figsize=(6.5 * len(modes), 6.0), sharex=True)
    if len(modes) == 1:
        axes = [axes]
    for ax, mode in zip(axes, modes):
        data = summary[summary["mode"] == mode].sort_values("z_score")
        colors = [GROUP_COLORS.get(g, "grey") for g in data["group"]]
        ax.barh(data["name"], data["z_score"], color=colors, alpha=0.8)
        ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_title(f"{mode}: z-score vs random PWM null")
        ax.set_xlabel("z-score")
        ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    frame = load(args.root)
    boxplot(frame, args.root / "pwm_boxplot_by_group.png")
    barplot(frame, args.root / "pwm_barplot_by_motif.png")
    scatter(frame, args.root / "pwm_mask_mode_consistency.png")
    heatmap(frame, args.root / "pwm_heatmap_per_position.png")
    zscore_plot(frame, args.root / "pwm_zscore_by_motif.png")
    print(f"wrote figures under {args.root}")


if __name__ == "__main__":
    main()
