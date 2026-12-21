"""Per-clade specification for the reference-free alignment pipeline.

The CNE alignments under ``data_root/raw/<clade>/`` are element-wise FASTAs
(``###``-delimited).  Every block carries an ungapped ``ref`` skeleton row that
defines the alignment frame (scaffold id + coordinates); that row is *not*
training data and is pruned from the stored species matrix.

A ``CladeSpec`` records the real species (anchor first), which species anchors
column 0, and the phylo/tree settings.  It is produced by
``scripts/detect_spec.py`` and can be edited by hand.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from metazoangpn.config.paths import PROJECT_ROOT

SPECS_DIR = PROJECT_ROOT / "configs" / "specs"

REF_LABEL = "ref"


@dataclass
class CladeSpec:
    """Species layout and phylo settings for one clade."""

    name: str
    species: list[str]
    anchor: str
    layout: str = "alignment"  # alignment | packed | genome
    pseudo_chrom_len: int = 1 << 20
    clade_thres: float = 0.2
    tree_source: str = "timetree"  # timetree | treefile | fixed
    rate: float = 0.002  # substitutions/site/Myr for TimeTree distances
    timestamp: str = ""
    stats: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.species:
            raise ValueError("CladeSpec.species is empty")
        if self.anchor not in self.species:
            raise ValueError(f"anchor {self.anchor!r} is not in species")
        # anchor must be column 0
        self.species = [self.anchor] + [
            species for species in self.species if species != self.anchor
        ]

    @property
    def n_species(self) -> int:
        return len(self.species)

    def index(self) -> dict[str, int]:
        return {species: position for position, species in enumerate(self.species)}

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: Path | str | None = None) -> Path:
        target = Path(path) if path else spec_path(self.name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | str) -> "CladeSpec":
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**values)


def spec_path(clade: str) -> Path:
    return SPECS_DIR / f"{clade}.json"


def resolve_spec(clade: str, path: Path | str | None = None) -> CladeSpec:
    """Load a spec by explicit path or by clade name, with a clear error."""

    candidate = Path(path) if path else spec_path(clade)
    if not candidate.is_file():
        raise FileNotFoundError(
            f"No CladeSpec for {clade!r}: expected {candidate}. "
            f"Run `python scripts/detect_spec.py {clade}` first."
        )
    spec = CladeSpec.load(candidate)
    if clade and spec.name != clade:
        raise ValueError(f"{candidate} describes clade {spec.name!r}, not {clade!r}")
    return spec


def chrom_name(accession: str) -> str:
    """Sanitise a scaffold/accession id into a zarr array name."""

    cleaned = "".join(char if (char.isalnum() or char in "_-") else "_" for char in accession)
    return f"ref_{cleaned}"
