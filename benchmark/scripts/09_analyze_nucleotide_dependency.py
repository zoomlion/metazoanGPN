"""Local nucleotide-dependency (Jacobian) maps for the CNE GPN-Star model.

Follows the archived official analysis (nuc_dep.py): substitute the human target
sequence with each of A/C/G/T at every position of a window (source MSA fixed)
and record the change in log-probabilities at every position. The 4D categorical
Jacobian is aggregated (infinity norm over the 16 substitution pairs, zero
diagonal, symmetrized) into a 2D L x L nucleotide-dependency matrix.

Window length is configurable: the default uses the full span of each held-out
CNE element (note: the model was trained on 128 bp windows, so longer windows
are an extrapolation).

Outputs: results/<clade>/nuc_dep/<chrom>_<start>_<end>.parquet and a single
results/<clade>/figures/nuc_dep_local.pdf/png with heatmaps and conservation tracks.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

BENCH = Path(__file__).resolve().parents[1]
ROOT = BENCH.parent
sys.path.insert(0, str(ROOT / "scripts"))
from common import N_SPECIES  # noqa: E402
from paths import data_root, output_root  # noqa: E402
from gpn.data import Tokenizer  # noqa: E402
from gpn.star.data import GenomeMSA  # noqa: E402
from gpn.star.model import GPNStarForMaskedLM  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_LOCI = 3
SEED = 0
CLADE = os.environ.get("GPN_CLADE", "Gnathostomata")
MAX_WINDOW = 1536
NUC = list("ACGT")

TOKENIZER = Tokenizer()
NUC_IDS = [TOKENIZER.vocab.index(base) for base in NUC]


def f(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Log-softmax over A/C/G/T at every position for the human target."""

    batch = x.shape[0]
    input_ids = x[:, :, :1]
    target = torch.zeros((batch, 1), dtype=torch.long, device=x.device)
    logits = model(input_ids=input_ids, source_ids=x, target_species=target).logits[:, :, 0, :]
    logits = logits[..., NUC_IDS]
    return F.log_softmax(logits, dim=-1)


def categorical_jacobian(model: torch.nn.Module, msa: torch.Tensor) -> np.ndarray:
    length, _ = msa.shape
    all_tokens = torch.tensor(NUC_IDS, device=DEVICE)
    with torch.no_grad():
        base = msa.unsqueeze(0)
        reference = f(model, base)[0]
        jacobian = torch.zeros((length, 4, length, 4), dtype=torch.float32)
        tiled = base.repeat(4, 1, 1)
        for position in range(length):
            substituted = tiled.clone()
            substituted[:, position, 0] = all_tokens
            jacobian[position] = (f(model, substituted) - reference).cpu()
    return jacobian.numpy()


def nucleotide_dependencies(jacobian: np.ndarray) -> np.ndarray:
    length = jacobian.shape[0]
    pairs = jacobian.transpose(0, 2, 1, 3).reshape(length, length, -1)
    contact = np.linalg.norm(pairs, ord=np.inf, axis=2)
    np.fill_diagonal(contact, 0.0)
    return (contact + contact.T) / 2


def conservation_track(msa: np.ndarray) -> np.ndarray:
    reference = msa[:, 0]
    values = []
    for position in range(msa.shape[0]):
        column = msa[position]
        valid = column[column > 0]
        values.append(float((valid == reference[position]).sum()) / max(len(valid), 1))
    return np.array(values)


def resolve_window(row: pd.Series, window: str) -> tuple[int, int]:
    """Return (window_start, window_length) for one element."""

    element_start, element_end = int(row.start), int(row.end)
    span = element_end - element_start
    if window == "element":
        if span > MAX_WINDOW:
            center = (element_start + element_end) // 2
            return center - MAX_WINDOW // 2, MAX_WINDOW
        return element_start, span
    length = min(int(window), span)
    start = element_start + (span - length) // 2
    return start, length


def select_loci(intervals: pd.DataFrame) -> pd.DataFrame:
    eligible = intervals[(intervals.split == "validation") & (intervals.end - intervals.start >= 128)].copy()
    eligible["span"] = eligible.end - eligible.start
    eligible = eligible.sort_values("span").reset_index(drop=True)
    picked = []
    used_chroms: set[str] = set()
    for quantile in (0.25, 0.5, 0.75):
        target = int(quantile * (len(eligible) - 1))
        for shift in range(len(eligible)):
            index = min(max(target + shift - shift // 2, 0), len(eligible) - 1)
            row = eligible.iloc[index]
            if row.chrom not in used_chroms:
                picked.append(row)
                used_chroms.add(row.chrom)
                break
    return pd.DataFrame(picked)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--window",
        default="element",
        help="'element' (full element span) or an integer window length in bp",
    )
    args = parser.parse_args()

    torch.manual_seed(SEED)
    model = GPNStarForMaskedLM.from_pretrained(
        str(output_root() / f"gpn-star-25m-{CLADE}")
    ).to(DEVICE).eval()
    msa_reader = GenomeMSA(
        str(data_root() / "prepared-msa" / CLADE / f"{N_SPECIES}/all.zarr"),
        n_species=N_SPECIES,
    )

    intervals = pd.read_parquet(BENCH / "data/interim" / CLADE / "cne_intervals.parquet")
    loci = select_loci(intervals)

    out_dir = BENCH / "results" / CLADE / "nuc_dep"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = BENCH / "results" / CLADE / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for _, row in loci.iterrows():
        start, length = resolve_window(row, args.window)
        end = start + length
        msa = msa_reader.get_msa(str(row.chrom), start, end, tokenize=True)
        msa_t = torch.as_tensor(msa.astype(np.int64), device=DEVICE)
        jacobian = categorical_jacobian(model, msa_t)
        contact = nucleotide_dependencies(jacobian)
        coordinates = np.arange(start, end)
        frame = pd.DataFrame(contact, index=coordinates, columns=coordinates)
        frame.to_parquet(out_dir / f"{row.chrom}_{start}_{end}.parquet")
        results.append(
            {
                "chrom": str(row.chrom),
                "start": start,
                "end": end,
                "length": int(length),
                "contact": contact,
                "conservation": conservation_track(msa),
                "element_span": int(row.end - row.start),
                "max_dependency": float(contact.max()),
            }
        )
        print(f"{row.chrom}:{start}-{end} (L={length}) max dependency {contact.max():.4f}")

    (out_dir / "loci.json").write_text(
        json.dumps(
            [
                {key: value for key, value in entry.items() if key not in ("contact", "conservation")}
                for entry in results
            ],
            indent=2,
        )
        + "\n"
    )

    fig = plt.figure(figsize=(21, 8.5))
    grid = fig.add_gridspec(2, len(results), height_ratios=[4, 1], hspace=0.12, wspace=0.34)
    for column, entry in enumerate(results):
        heat_ax = fig.add_subplot(grid[0, column])
        track_ax = fig.add_subplot(grid[1, column], sharex=heat_ax)
        contact = entry["contact"]
        length = entry["length"]
        vmax = float(np.percentile(contact, 99.5))
        image = heat_ax.imshow(
            contact,
            origin="lower",
            aspect="equal",
            cmap="magma",
            norm=matplotlib.colors.PowerNorm(gamma=0.5, vmin=0.0, vmax=vmax),
            interpolation="nearest",
        )
        heat_ax.set_title(
            f"{entry['chrom']}:{entry['start']:,}-{entry['end']:,}  (L={length})", fontsize=13
        )
        heat_ax.set_ylabel("genomic position", fontsize=11)
        ticks = np.linspace(0, length - 1, 5).astype(int)
        labels = [f"{entry['start'] + tick:,}" for tick in ticks]
        heat_ax.set_yticks(ticks)
        heat_ax.set_yticklabels(labels, fontsize=9)
        heat_ax.tick_params(labelbottom=False)
        colorbar = plt.colorbar(image, ax=heat_ax, fraction=0.046, pad=0.02)
        colorbar.ax.tick_params(labelsize=9)

        track_ax.fill_between(np.arange(length), entry["conservation"], color="#4c72b0", alpha=0.9)
        track_ax.set_ylim(0, 1.05)
        track_ax.set_ylabel("conservation", fontsize=10)
        track_ax.set_yticks([0, 1])
        track_ax.set_xticks(ticks)
        track_ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
        track_ax.tick_params(labelsize=9)

    fig.suptitle(
        f"GPN-Star 25M {CLADE} CNE — local nucleotide dependency (Jacobian), window = full element span\n"
        "color: per-locus PowerNorm (γ=0.5), vmax = 99.5th percentile; white diagonal = zeroed self-effect; "
        "windows >128 bp are outside the training length",
        fontsize=15,
    )
    fig.savefig(fig_dir / "nuc_dep_local.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "nuc_dep_local.png", dpi=400, bbox_inches="tight")
    plt.close(fig)
    print("wrote", fig_dir / "nuc_dep_local.pdf", "and", fig_dir / "nuc_dep_local.png")


if __name__ == "__main__":
    main()
