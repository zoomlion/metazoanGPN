"""B1 self-consistency sanity checks (no external labels).

1. native vs per-species shuffled windows: masked-LM loss should be much lower on
   the native alignment (AUROC ~ 1 if the model learned genuine CNE structure);
2. single-position masked recovery of the human base (top-1 over A/C/G/T);
3. Spearman correlation between per-position predictability and MSA column
   conservation at the masked positions.

All checks use held-out (validation) CNE elements only. Raw per-window and
per-position records are written to results/<clade>/metrics for plotting.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

BENCH = Path(__file__).resolve().parents[1]
ROOT = BENCH.parent
sys.path.insert(0, str(ROOT / "scripts"))
from common import N_SPECIES  # noqa: E402
from paths import data_root, output_root  # noqa: E402
from gpn.star.data import GenomeMSA  # noqa: E402
from gpn.star.model import GPNStarForMaskedLM  # noqa: E402

MASK_ID = 5
NUC_START, NUC_END = 1, 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WINDOW = 128
N_WINDOWS = 400
POSITIONS_PER_WINDOW = 5
BATCH = 16
SEED = 0
CLADE = os.environ.get("GPN_CLADE", "Gnathostomata")


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    cumulative = np.concatenate([[0], np.cumsum(counts)])[:-1]
    ranks = (cumulative + (counts + 1) / 2.0)[inverse]
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def masked_window_losses(model: torch.nn.Module, source: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-window mean CE on masked positions of the human target; human source masked too."""

    labels = source[:, :, 0][mask]
    source_masked = source.clone()
    source_masked[:, :, 0] = torch.where(
        mask, torch.full_like(source[:, :, 0], MASK_ID), source[:, :, 0]
    )
    input_ids = source_masked[:, :, 0:1]
    target = torch.zeros((source.shape[0], 1), dtype=torch.long, device=source.device)
    with torch.no_grad():
        logits = model(input_ids=input_ids, source_ids=source_masked, target_species=target).logits
    ce = F.cross_entropy(logits[:, :, 0, :][mask], labels, reduction="none")
    window_index = torch.nonzero(mask, as_tuple=False)[:, 0]
    totals = torch.zeros(source.shape[0], device=source.device)
    counts = torch.zeros_like(totals)
    totals.index_add_(0, window_index, ce)
    counts.index_add_(0, window_index, torch.ones_like(ce))
    return totals / counts.clamp(min=1)


def main() -> None:
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = GPNStarForMaskedLM.from_pretrained(
        str(output_root() / f"gpn-star-25m-{CLADE}")
    ).to(DEVICE).eval()
    msa = GenomeMSA(
        str(data_root() / "prepared-msa" / CLADE / f"{N_SPECIES}/all.zarr"),
        n_species=N_SPECIES,
    )

    intervals = pd.read_parquet(BENCH / "data/interim" / CLADE / "cne_intervals.parquet")
    val = intervals[intervals.split == "validation"]
    val = val[val.end - val.start >= WINDOW].sample(min(len(val), N_WINDOWS), random_state=SEED)
    windows = []
    for _, row in val.iterrows():
        start = int(row.start) + rng.integers(0, int(row.end - row.start - WINDOW + 1))
        windows.append((str(row.chrom), start, int(row.end - row.start)))

    native_losses: list[float] = []
    shuffled_losses: list[float] = []
    recovery_records: list[dict] = []

    for offset in range(0, len(windows), BATCH):
        chunk = windows[offset : offset + BATCH]
        source = np.stack(
            [msa.get_msa(chrom, start, start + WINDOW, tokenize=True) for chrom, start, _ in chunk]
        )
        source_t = torch.as_tensor(source, dtype=torch.long, device=DEVICE)
        batch, length, _ = source_t.shape
        mask = torch.rand(batch, length, device=DEVICE) < 0.15
        empty = mask.sum(dim=1) == 0
        mask[empty, 0] = True

        native_losses.extend(masked_window_losses(model, source_t, mask).cpu().tolist())

        permutation = torch.argsort(
            torch.rand(batch, source_t.shape[2], length, device=DEVICE), dim=2
        )
        shuffled = torch.gather(source_t.transpose(1, 2), 2, permutation).transpose(1, 2)
        shuffled_losses.extend(masked_window_losses(model, shuffled, mask).cpu().tolist())

        positions = torch.randint(0, length, (batch, POSITIONS_PER_WINDOW), device=DEVICE)
        input_ids = source_t[:, :, 0:1].clone()
        source_masked = source_t.clone()
        for i in range(batch):
            for j in range(POSITIONS_PER_WINDOW):
                p = int(positions[i, j])
                input_ids[i, p, 0] = MASK_ID
                source_masked[i, p, 0] = MASK_ID
        target = torch.zeros((batch, 1), dtype=torch.long, device=DEVICE)
        with torch.no_grad():
            logits = model(input_ids=input_ids, source_ids=source_masked, target_species=target).logits
        for i in range(batch):
            for j in range(POSITIONS_PER_WINDOW):
                p = int(positions[i, j])
                true_token = int(source_t[i, p, 0])
                prediction = NUC_START + int(torch.argmax(logits[i, p, 0, NUC_START:NUC_END]))
                probs = torch.softmax(logits[i, p, 0, NUC_START:NUC_END], dim=-1)
                column = source_t[i, p]
                valid = column[column > 0]
                recovery_records.append(
                    {
                        "chrom": chunk[i][0],
                        "start": chunk[i][1],
                        "pos": p,
                        "true_token": true_token,
                        "prediction": prediction,
                        "correct": int(prediction == true_token),
                        "log_prob_true": float(torch.log(probs[true_token - NUC_START] + 1e-12)),
                        "conservation": float((valid == true_token).sum()) / max(len(valid), 1),
                    }
                )

    native = np.array(native_losses)
    shuffled = np.array(shuffled_losses)
    labels = np.concatenate([np.ones(len(native)), np.zeros(len(shuffled))])
    scores = np.concatenate([-native, -shuffled])
    recovery = pd.DataFrame(recovery_records)
    report = {
        "windows": len(windows),
        "native_loss_mean": float(native.mean()),
        "shuffled_loss_mean": float(shuffled.mean()),
        "native_vs_shuffled_auroc": round(auroc(labels, scores), 4),
        "masked_recovery_accuracy": round(float(recovery.correct.mean()), 4),
        "masked_recovery_n": int(len(recovery)),
        "masked_recovery_random_baseline": 0.25,
        "conservation_vs_predictability_spearman": round(
            spearman(recovery.conservation.to_numpy(), recovery.log_prob_true.to_numpy()), 4
        ),
    }

    metrics = BENCH / "results" / CLADE / "metrics"
    metrics.mkdir(parents=True, exist_ok=True)
    (metrics / "b1_sanity.json").write_text(json.dumps(report, indent=2) + "\n")
    pd.DataFrame({"native_loss": native, "shuffled_loss": shuffled}).to_csv(
        metrics / "b1_window_losses.csv", index=False
    )
    recovery.to_csv(metrics / "b1_recovery.csv", index=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
