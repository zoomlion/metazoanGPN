"""Shared constants and helpers for the Gnathostomata CNE -> GPN-Star data build."""

from __future__ import annotations

import bisect
import zipfile
from collections.abc import Iterator
from typing import NamedTuple

import numpy as np

REFERENCE = "Homo_sapiens"
OUTGROUP = "Echinometra_lucunter"

# Reference species first, remaining species sorted; must stay in sync with phylo assets.
SPECIES = [
    REFERENCE,
    "Amblyraja_radiata",
    "Bombina_bombina",
    "Callorhinchus_milii",
    "Carcharodon_carcharias",
    "Chiloscyllium_plagiosum",
    "Danio_rerio",
    "Dromiciops_gliroides",
    "Gallus_gallus",
    "Gracilinanus_agilis",
    "Hypanus_sabinus",
    "Latimeria_chalumnae",
    "Leucoraja_erinacea",
    "Mobula_birostris",
    "Mus_musculus",
    "Polypterus_senegalus",
    "Pristis_pectinata",
    "Rhincodon_typus",
    "Scyliorhinus_canicula",
    "Xenopus_tropicalis",
]
N_SPECIES = len(SPECIES)
SPECIES_INDEX = {species: index for index, species in enumerate(SPECIES)}

CHROMS = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY"]
ACC_TO_CHROM = {
    f"NC_{number:06d}": (
        f"chr{number}" if number <= 22 else ("chrX" if number == 23 else "chrY")
    )
    for number in range(1, 25)
}
# GRCh38 primary assembly lengths (0-based half-open array lengths).
CHROM_SIZES = {
    "chr1": 248956422,
    "chr2": 242193529,
    "chr3": 198295559,
    "chr4": 190214555,
    "chr5": 181538259,
    "chr6": 170805979,
    "chr7": 159345973,
    "chr8": 145138636,
    "chr9": 138394717,
    "chr10": 133797422,
    "chr11": 135086622,
    "chr12": 133275309,
    "chr13": 114364328,
    "chr14": 107043718,
    "chr15": 101991189,
    "chr16": 90338345,
    "chr17": 83257441,
    "chr18": 80373285,
    "chr19": 58617616,
    "chr20": 64444167,
    "chr21": 46709983,
    "chr22": 50818468,
    "chrX": 156040895,
    "chrY": 57227415,
}

COMPLEMENT_TABLE = bytes.maketrans(b"ACGTNacgtn", b"TGCANtgcan")
_ACGT = np.array([b"A", b"C", b"G", b"T"], dtype="S1")


def parse_header(header: str) -> tuple[str, str, str, int, int]:
    """Parse ``Species.Accession<strand>:start-end`` into its five fields."""

    species, rest = header.split(".", 1)
    accession, coords = rest.rsplit(":", 1)
    strand = accession[-1]
    accession = accession[:-1]
    start_text, end_text = coords.split("-")
    return species, accession, strand, int(start_text), int(end_text)


def chrom_from_accession(accession: str) -> str | None:
    """Map an NC_ accession such as ``NC_000001.11`` to ``chr1``."""

    base = accession.split(".")[0]
    return ACC_TO_CHROM.get(base)


def iter_blocks(zip_path: str) -> Iterator[list[tuple[str, str]]]:
    """Yield one ``(header, sequence)`` list per ``###``-delimited element."""

    with zipfile.ZipFile(zip_path) as archive:
        name = archive.namelist()[0]
        with archive.open(name) as handle:
            rows: list[list[str]] = []
            current: list[str] | None = None
            for raw in handle:
                line = raw.decode().rstrip("\n")
                if line.startswith("###"):
                    if rows:
                        yield [(row[0], row[1]) for row in rows]
                    rows = []
                    current = None
                    continue
                if not line:
                    continue
                if line[0] == ">":
                    current = [line[1:].strip(), ""]
                    rows.append(current)
                elif current is not None:
                    current[1] += line
            if rows:
                yield [(row[0], row[1]) for row in rows]


def reference_frame_nucleotides(
    seq: str, cols: np.ndarray, reference_strand: str
) -> np.ndarray:
    """Return characters at ``cols`` in the reference plus-strand frame.

    The source alignments write every species row in one common (alignment)
    orientation with homologous columns, so the reference row's strand decides
    the transform for the whole block: for a minus-strand reference, ``cols`` is
    already reversed and every species' characters are complemented; otherwise
    characters are used as written. Non-ACGT symbols are stored as ``-``.
    """

    chars = np.frombuffer(seq.encode("ascii"), dtype="S1")[cols]
    if reference_strand == "-":
        chars = np.frombuffer(chars.tobytes().translate(COMPLEMENT_TABLE), dtype="S1")
    upper = np.char.upper(chars)
    upper[~np.isin(upper, _ACGT)] = b"-"
    return upper


class Element(NamedTuple):
    """One usable CNE element mapped onto reference plus-strand coordinates."""

    chrom: str
    start0: int
    span: int
    cols: np.ndarray  # alignment column index for each reference position (ascending)
    strand: str  # reference (human) strand in the source alignment
    human_seq: str
    parsed: list[tuple[str, str, str, int, int, str]]


def iter_usable_elements(zip_path: str, limit: int | None = None) -> Iterator[Element]:
    """Yield usable elements under the GPN-Star conversion contract.

    Skips placeholder ``ref`` rows, elements without a human row, elements with
    duplicate species rows, unplaced scaffolds, and elements overlapping regions
    already written to the store (first occurrence wins).
    """

    stats: dict[str, object] = {
        "elements_total": 0,
        "elements_written": 0,
        "skipped_ref_only": 0,
        "skipped_no_human": 0,
        "skipped_duplicate_species": 0,
        "skipped_unknown_chrom": 0,
        "skipped_empty": 0,
        "skipped_overlap": 0,
        "bases_written": 0,
        "unknown_species": set(),
    }
    written: dict[str, list[tuple[int, int]]] = {}
    per_chrom: dict[str, int] = {}

    for rows in iter_blocks(zip_path):
        if limit is not None and stats["elements_total"] >= limit:  # type: ignore[operator]
            break
        stats["elements_total"] += 1  # type: ignore[operator]

        parsed: list[tuple[str, str, str, int, int, str]] = []
        seen: dict[str, int] = {}
        for header, seq in rows:
            species = header.split(".", 1)[0]
            if species == "ref":
                continue
            if species not in SPECIES_INDEX:
                stats["unknown_species"].add(species)  # type: ignore[union-attr]
                continue
            seen[species] = seen.get(species, 0) + 1
            parsed.append((*parse_header(header), seq))

        if not parsed:
            stats["skipped_ref_only"] += 1  # type: ignore[operator]
            continue
        if any(count > 1 for count in seen.values()):
            stats["skipped_duplicate_species"] += 1  # type: ignore[operator]
            continue
        if REFERENCE not in seen:
            stats["skipped_no_human"] += 1  # type: ignore[operator]
            continue

        _, accession, strand, start, end, human_seq = next(
            row for row in parsed if row[0] == REFERENCE
        )
        chrom = chrom_from_accession(accession)
        if chrom is None:
            stats["skipped_unknown_chrom"] += 1  # type: ignore[operator]
            continue

        if len({len(row[5]) for row in parsed}) != 1:
            stats["skipped_empty"] += 1  # type: ignore[operator]
            continue
        human_cols = np.array(
            [index for index, char in enumerate(human_seq) if char != "-"],
            dtype=np.int64,
        )
        if human_cols.size == 0:
            stats["skipped_empty"] += 1  # type: ignore[operator]
            continue

        if strand == "+":
            cols = human_cols
        else:
            cols = human_cols[::-1]
        start0 = start - 1
        span = int(cols.size)
        if start0 < 0 or start0 + span > CHROM_SIZES[chrom]:
            stats["skipped_unknown_chrom"] += 1  # type: ignore[operator]
            continue

        regions = written.setdefault(chrom, [])
        insert_at = bisect.bisect_left(regions, (start0, -1))
        if insert_at > 0 and regions[insert_at - 1][1] > start0:
            stats["skipped_overlap"] += 1  # type: ignore[operator]
            continue
        if insert_at < len(regions) and regions[insert_at][0] < start0 + span:
            stats["skipped_overlap"] += 1  # type: ignore[operator]
            continue
        regions.insert(insert_at, (start0, start0 + span))

        stats["elements_written"] += 1  # type: ignore[operator]
        stats["bases_written"] += span  # type: ignore[operator]
        per_chrom[chrom] = per_chrom.get(chrom, 0) + 1
        yield Element(chrom, start0, span, cols, strand, human_seq, parsed)

    stats["per_chrom"] = dict(sorted(per_chrom.items()))
    stats["unknown_species"] = sorted(stats["unknown_species"])  # type: ignore[arg-type]
    stats["species_order"] = SPECIES
    stats["n_species"] = N_SPECIES
    iter_usable_elements.stats = stats  # type: ignore[attr-defined]
