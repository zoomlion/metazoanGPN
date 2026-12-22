"""Multi-panel datasets for clade-mixed Axial training.

A panel is one prepared clade library: a CNE window store, an optional exon
window store (dual-stream), a phylogenetic distance matrix, and optional
ID-free ``species_stats.npy``.  In homogeneous-panel microbatch training,
each microbatch is drawn from a single panel so ``pairwise``, ``fps_table``,
and ``species_stats`` stay GPU-resident and ``torch.compile`` sees a single
static shape ``(B, L, max_species)`` across all panels.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

GAP = 0


@dataclass(frozen=True)
class Panel:
    name: str
    store: Path
    phylo: Path
    exon_store: Path | None = None
    species_stats: Path | None = None
    weight: float = 1.0


def _resolve(path: str | Path, root: Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else root / path


def compute_panel_probs(
    lengths: list[int] | np.ndarray,
    alpha: float = 0.7,
    weights: list[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Smooth power-law panel sampling probabilities ``p_i ∝ w_i * N_i^alpha``."""
    lens = np.maximum(np.asarray(lengths, dtype=np.float64), 1.0)
    mass = np.power(lens, float(alpha))
    if weights is not None:
        w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
        mass = mass * w
    total = mass.sum()
    if total <= 0:
        return np.full(len(lens), 1.0 / max(1, len(lens)), dtype=np.float64)
    return mass / total


def load_panel_manifest(path: Path, root: Path) -> dict[str, Any]:
    import yaml

    data = yaml.safe_load(Path(path).read_text())

    def _parse(entry: dict[str, Any]) -> Panel:
        phylo = _resolve(entry["phylo"], root)
        exon_raw = entry.get("exon_store")
        stats_raw = entry.get("species_stats")
        if stats_raw is not None:
            st_path: Path | None = _resolve(stats_raw, root)
        else:
            auto_st = phylo / "species_stats.npy"
            st_path = auto_st if auto_st.is_file() else None
        return Panel(
            name=entry["name"],
            store=_resolve(entry["store"], root),
            phylo=phylo,
            exon_store=_resolve(exon_raw, root) if exon_raw else None,
            species_stats=st_path,
            weight=float(entry.get("weight", 1.0)),
        )

    panels = [_parse(e) for e in data.get("train", [])]
    holdout = [_parse(e) for e in data.get("holdout", [])]
    return {"train": panels, "holdout": holdout, "dist_scale": data.get("dist_scale")}


class PanelDataset(Dataset):
    """One panel split, returned as ``uint8`` ``(L, N)`` tokens (no D copy)."""

    def __init__(self, panel: Panel, split: str = "train") -> None:
        self.panel = panel
        self.tokens = np.load(str(panel.store / f"{split}.npy"), mmap_mode="r")
        self.pairwise = np.load(panel.phylo / "pairwise.npy").astype("float32")
        self.split = split
        self.n_species = self.tokens.shape[2]
        self.length = self.tokens.shape[1]
        if self.pairwise.shape != (self.n_species, self.n_species):
            raise ValueError(
                f"{panel.name}: pairwise {self.pairwise.shape} != N {self.n_species}"
            )

    def __len__(self) -> int:
        return self.tokens.shape[0]

    def __getitem__(self, index: int) -> dict[str, Any]:
        # Keep uint8 through DataLoader IPC / /dev/shm; cast .long() on GPU.
        tokens = np.array(self.tokens[index], dtype=np.uint8, copy=True)
        present = (tokens != GAP).any(axis=0)
        return {
            "tokens": torch.from_numpy(tokens),
            "present": torch.from_numpy(present),
            "panel_id": self.panel.name,
        }
