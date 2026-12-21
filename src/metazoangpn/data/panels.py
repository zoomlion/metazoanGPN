"""Multi-panel datasets for clade-mixed Axial training.

A panel is one prepared clade library: a memmap window store, a species order
and a pairwise phylogenetic distance matrix.  Panels are never concatenated
along the species axis; each sample keeps its own N and D.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

GAP = 0


@dataclass(frozen=True)
class Panel:
    name: str
    store: Path
    phylo: Path
    weight: float = 1.0


def _resolve(path: str | Path, root: Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else root / path


def load_panel_manifest(path: Path, root: Path) -> dict[str, Any]:
    import yaml

    data = yaml.safe_load(Path(path).read_text())
    panels = []
    for entry in data.get("train", []):
        panels.append(
            Panel(
                name=entry["name"],
                store=_resolve(entry["store"], root),
                phylo=_resolve(entry["phylo"], root),
                weight=float(entry.get("weight", 1.0)),
            )
        )
    holdout = []
    for entry in data.get("holdout", []):
        holdout.append(
            Panel(
                name=entry["name"],
                store=_resolve(entry["store"], root),
                phylo=_resolve(entry["phylo"], root),
            )
        )
    return {"train": panels, "holdout": holdout, "dist_scale": data.get("dist_scale")}


class PanelDataset(Dataset):
    """One panel split, returned as (L, N) tokens plus its own D."""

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
        tokens = np.asarray(self.tokens[index]).astype(np.int64)
        present = (tokens != GAP).any(axis=0)
        return {
            "tokens": torch.from_numpy(tokens),
            "present": torch.from_numpy(present),
            "dist": torch.from_numpy(self.pairwise),
            "panel_id": self.panel.name,
        }


class MultiPanelDataset(Dataset):
    def __init__(self, panels: list[Panel], split: str = "train") -> None:
        self.datasets = [PanelDataset(panel, split) for panel in panels]
        self.lengths = [len(dataset) for dataset in self.datasets]
        self.offsets = np.cumsum([0] + self.lengths)
        self.panels = panels

    def __len__(self) -> int:
        return int(self.offsets[-1])

    def __getitem__(self, index: int) -> dict[str, Any]:
        panel_index = int(np.searchsorted(self.offsets, index, side="right") - 1)
        local = index - int(self.offsets[panel_index])
        sample = self.datasets[panel_index][local]
        sample["panel_index"] = panel_index
        return sample

    @property
    def max_n(self) -> int:
        return max(dataset.n_species for dataset in self.datasets)


def collate_panels(batch: list[dict[str, Any]]) -> dict[str, Any]:
    batch_size = len(batch)
    length = batch[0]["tokens"].shape[0]
    n_max = max(item["tokens"].shape[1] for item in batch)
    tokens = np.full((batch_size, length, n_max), GAP, dtype=np.int64)
    present = np.zeros((batch_size, n_max), dtype=bool)
    dist = np.zeros((batch_size, n_max, n_max), dtype=np.float32)
    panel_ids: list[str] = []
    for row, item in enumerate(batch):
        n = item["tokens"].shape[1]
        tokens[row, :, :n] = item["tokens"].numpy()
        present[row, :n] = item["present"].numpy()
        dist[row, :n, :n] = item["dist"].numpy()
        panel_ids.append(item["panel_id"])
    return {
        "tokens": torch.from_numpy(tokens),
        "present": torch.from_numpy(present),
        "dist": torch.from_numpy(dist),
        "panel_ids": panel_ids,
    }


def make_panel_sampler(
    dataset: MultiPanelDataset,
    num_samples: int,
    seed: int = 0,
) -> WeightedRandomSampler:
    """Sample panel p with mass ∝ sqrt(n_p), capped at a maximum share."""

    lengths = np.array(dataset.lengths, dtype=float)
    mass = np.sqrt(lengths)
    mass = mass / mass.sum()
    cap = 0.30
    if mass.max() > cap:
        # move excess mass to the smaller panels, keep order
        excess = mass.max() - cap
        mass[mass == mass.max()] = cap
        others = mass < cap
        mass[others] += excess * mass[others] / mass[others].sum()
    per_sample = np.concatenate(
        [np.full(int(length), weight / max(length, 1)) for length, weight in zip(lengths, mass)]
    )
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(
        torch.as_tensor(per_sample, dtype=torch.double),
        num_samples=num_samples,
        replacement=True,
        generator=generator,
    )
