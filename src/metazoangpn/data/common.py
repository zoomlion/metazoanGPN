"""Shared constants and helpers for the Gnathostomata CNE -> GPN-Star data build."""

from __future__ import annotations

import bisect
import gzip
import os
import zipfile
from collections.abc import Iterator
from typing import NamedTuple

import numpy as np

from metazoangpn.data.specs import REF_LABEL, CladeSpec, chrom_name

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


def _open_alignment(path: str):
    """Open a ``.zip`` / ``.gz`` / plain FASTA alignment and return (closer, handle)."""

    suffix = os.path.splitext(path)[1].lower()
    if suffix == ".zip":
        archive = zipfile.ZipFile(path)
        return archive, archive.open(archive.namelist()[0])
    if suffix == ".gz":
        handle = gzip.open(path, "rb")
        return handle, handle
    handle = open(path, "rb")
    return handle, handle


def iter_headers(path: str) -> Iterator[str]:
    """Stream FASTA/zip/gz headers without parsing sequences (fast species scan)."""

    closer, handle = _open_alignment(path)
    try:
        buffer = b""
        while True:
            data = handle.read(8 << 20)
            if not data:
                if buffer.startswith(b">"):
                    yield buffer[1:].split()[0].decode("ascii", "replace")
                return
            buffer += data
            lines = buffer.split(b"\n")
            buffer = lines.pop()
            for line in lines:
                if line.startswith(b">"):
                    yield line[1:].split()[0].decode("ascii", "replace")
    finally:
        closer.close()


def iter_blocks(path: str) -> Iterator[list[tuple[str, str]]]:
    """Yield one ``(header, sequence)`` list per ``###``-delimited element.

    Reads in large binary chunks and only decodes the assembled rows, which is
    several times faster than line-by-line text mode on multi-GB alignments.
    """

    closer, handle = _open_alignment(path)
    rows: list[list[str]] = []
    current: list[str] | None = None
    buffer = b""
    try:
        while True:
            data = handle.read(8 << 20)
            if not data:
                break
            buffer += data
            lines = buffer.split(b"\n")
            buffer = lines.pop()
            for raw in lines:
                if raw.endswith(b"\r"):
                    raw = raw[:-1]
                if raw.startswith(b"###"):
                    if rows:
                        yield [(row[0], row[1]) for row in rows]
                    rows = []
                    current = None
                    continue
                if not raw:
                    continue
                if raw[:1] == b">":
                    current = [raw[1:].strip().decode("ascii", "replace"), ""]
                    rows.append(current)
                elif current is not None:
                    current[1] += raw.decode("ascii", "replace")
        if buffer:
            raw = buffer.rstrip(b"\r")
            if raw.startswith(b"###"):
                if rows:
                    yield [(row[0], row[1]) for row in rows]
            elif raw[:1] == b">":
                current = [raw[1:].strip().decode("ascii", "replace"), ""]
                rows.append(current)
            elif current is not None:
                current[1] += raw.decode("ascii", "replace")
        if rows:
            yield [(row[0], row[1]) for row in rows]
    finally:
        closer.close()


class AlignElement(NamedTuple):
    """One aligned CNE block, optionally without a ``ref`` skeleton row."""

    chrom: str
    start0: int
    span: int
    strand: str
    frame_seq: str  # skeleton sequence, else anchor/first row (used for lowercase)
    rows: list[tuple[str, str, str, int, int, str]]
    n_rows: int
    has_ref: bool


class Packer:
    """Deterministic element-space packing (no genome coordinates needed)."""

    def __init__(self, pseudo_len: int = 1 << 20) -> None:
        self.pseudo_len = pseudo_len
        self.chrom_index = 0
        self.offset = 0

    def put(self, span: int) -> tuple[str, int]:
        if span <= 0 or span > self.pseudo_len:
            raise ValueError(f"block span {span} does not fit a pseudo chromosome")
        if self.offset + span > self.pseudo_len:
            self.chrom_index += 1
            self.offset = 0
        chrom = f"pseudo_{self.chrom_index:04d}"
        start = self.offset
        self.offset += span
        return chrom, start


def orient_sequence(seq: str, strand: str) -> str:
    """Reverse-complement when the skeleton row is on the minus strand."""

    if strand == "-":
        return seq.translate(COMPLEMENT_TABLE)[::-1]
    return seq


def iter_alignment_elements(
    path: str, spec: CladeSpec, limit: int | None = None
) -> Iterator[AlignElement]:
    """Yield CNE blocks in alignment order.

    With a ``ref`` row the frame is the skeleton (scaffold + coordinates); the
    row itself is pruned.  Without one (e.g. extended alignments) the block is
    emitted with ``has_ref=False`` and the caller packs it into element space.
    """

    stats: dict[str, object] = {
        "elements_total": 0,
        "elements_written": 0,
        "blocks_without_ref": 0,
        "skipped_duplicate_species": 0,
        "skipped_malformed": 0,
        "anchor_missing_blocks": 0,
        "bases_written": 0,
        "unknown_species": set(),
        "per_chrom": {},
    }
    spec_index = spec.index()

    for rows in iter_blocks(path):
        if limit is not None and stats["elements_total"] >= limit:  # type: ignore[operator]
            break
        stats["elements_total"] += 1  # type: ignore[operator]

        ref_seq: str | None = None
        ref_header: str | None = None
        parsed: list[tuple[str, str, str, int, int, str]] = []
        seen: set[str] = set()
        duplicate = False

        for header, seq in rows:
            species = header.split(".", 1)[0]
            if species == REF_LABEL:
                ref_header, ref_seq = header, seq
                continue
            if species not in spec_index:
                stats["unknown_species"].add(species)  # type: ignore[union-attr]
                continue
            if species in seen:
                duplicate = True
                break
            seen.add(species)
            try:
                parsed.append((*parse_header(header), seq))
            except (ValueError, IndexError):
                duplicate = True
                break

        if duplicate:
            stats["skipped_duplicate_species"] += 1  # type: ignore[operator]
            continue
        if not parsed:
            stats["skipped_malformed"] += 1  # type: ignore[operator]
            continue

        lengths = {len(row[5]) for row in parsed}
        if len(lengths) != 1:
            stats["skipped_malformed"] += 1  # type: ignore[operator]
            continue
        span = lengths.pop()
        if span == 0:
            stats["skipped_malformed"] += 1  # type: ignore[operator]
            continue

        if ref_header is not None and ref_seq is not None:
            if len(ref_seq) != span:
                stats["skipped_malformed"] += 1  # type: ignore[operator]
                continue
            _, accession, strand, start, end = parse_header(ref_header)
            if end - start + 1 != span:
                stats["skipped_malformed"] += 1  # type: ignore[operator]
                continue
            chrom = chrom_name(accession)
            start0 = start - 1
            frame_seq = ref_seq
            has_ref = True
        else:
            stats["blocks_without_ref"] += 1  # type: ignore[operator]
            chrom = ""
            start0 = 0
            strand = "+"
            anchor_row = next(
                (row[5] for row in parsed if row[0] == spec.anchor), parsed[0][5]
            )
            frame_seq = anchor_row
            has_ref = False

        if spec.anchor not in seen:
            stats["anchor_missing_blocks"] += 1  # type: ignore[operator]

        stats["elements_written"] += 1  # type: ignore[operator]
        stats["bases_written"] += span  # type: ignore[operator]
        per_chrom = stats["per_chrom"]  # type: ignore[assignment]
        per_chrom[chrom] = per_chrom.get(chrom, 0) + 1  # type: ignore[union-attr]

        yield AlignElement(
            chrom, start0, span, strand, frame_seq, parsed, len(parsed), has_ref
        )

    stats["unknown_species"] = sorted(stats["unknown_species"])  # type: ignore[arg-type]
    stats["n_species"] = spec.n_species
    stats["anchor"] = spec.anchor
    stats["species_order"] = spec.species
    iter_alignment_elements.stats = stats  # type: ignore[attr-defined]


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
