"""Three-panel comparison of nucleotide dependency maps and lag profiles."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PANELS = [
    ("cne_model_exon_win", "CNE-only model\nsame exon window"),
    ("exon_model_exon_win", "Exon-only model\nsame exon window"),
    ("mix_model_exon_win", "Mix 50/50 model\nsame exon window"),
]


def lag_profile(dep: np.ndarray, max_lag: int = 20) -> dict[int, float]:
    length = dep.shape[0]
    out = {}
    for lag in range(1, min(max_lag, length - 1) + 1):
        vals = np.array([dep[i, i + lag] for i in range(length - lag)])
        vals = vals[np.isfinite(vals)]
        out[lag] = float(vals.mean()) if len(vals) else np.nan
    return out


def ratio(profile: dict[int, float]) -> float:
    mult = [profile[k] for k in (3, 6, 9, 12) if k in profile]
    neigh = [profile[k] for k in (4, 5, 7, 8, 10, 11, 13) if k in profile]
    return float(np.mean(mult) / np.mean(neigh))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    deps = {key: np.load(args.maps / f"{key}.npy") for key, _ in PANELS}
    vmax = float(np.nanpercentile(np.concatenate([d[np.isfinite(d)] for d in deps.values()]), 99))

    fig, axes = plt.subplots(
        2, 3, figsize=(7.4, 5.6), gridspec_kw={"height_ratios": [1.0, 0.42], "hspace": 0.38}
    )
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("white")

    for column, (key, title) in enumerate(PANELS):
        dep = deps[key]
        ax = axes[0, column]
        im = ax.imshow(dep, cmap=cmap, vmin=0, vmax=vmax, origin="upper", interpolation="nearest")
        ax.set_title(title, fontsize=8, pad=3)
        ax.set_xlabel("target position", fontsize=6)
        if column == 0:
            ax.set_ylabel("query position", fontsize=6)
        ax.tick_params(labelsize=6, width=0.5, length=2)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

        profile = lag_profile(dep)
        ax2 = axes[1, column]
        lags = np.arange(1, 21)
        values = [profile[k] for k in lags]
        colours = ["#C44E52" if lag % 3 == 0 else "#9A9A9A" for lag in lags]
        ax2.bar(lags, values, color=colours, width=0.75)
        ax2.set_xlim(0.4, 20.6)
        ax2.set_xticks([1, 3, 6, 9, 12, 15, 18])
        ax2.set_xlabel("lag (bp)", fontsize=6)
        if column == 0:
            ax2.set_ylabel("mean |log-odds|", fontsize=6)
        ax2.tick_params(labelsize=6, width=0.5, length=2)
        ax2.text(
            0.97, 0.92, f"periodicity {ratio(profile):.2f}", transform=ax2.transAxes,
            ha="right", va="top", fontsize=6.5,
        )
        for spine in ("top", "right"):
            ax2.spines[spine].set_visible(False)

    cbar = fig.colorbar(im, ax=axes[0, :], fraction=0.02, pad=0.015)
    cbar.set_label("max |log-odds|", fontsize=7)
    cbar.ax.tick_params(labelsize=6, width=0.5, length=2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300, bbox_inches="tight")
    print(f"wrote {args.out}  vmax={vmax:.3f}")
    for key, _ in PANELS:
        print(f"  {key}: periodicity {ratio(lag_profile(deps[key])):.3f}")


if __name__ == "__main__":
    main()
