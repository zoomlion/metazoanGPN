"""Lightweight CPU tests for data-prep scripts (no external binaries or large data)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _load_script(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cnex_parse_contig_header():
    mod = _load_script("scripts/cnex_to_elements.py", "cnex_to_elements")
    assert mod.parse_contig_header("7.NC_000007.14:118762426-118762750(+)") == (
        "7",
        "NC_000007.14",
        "118762426",
        "118762750",
        "+",
    )
    assert mod.parse_contig_header("12.chr2:10-200(-)") == ("12", "chr2", "10", "200", "-")
    assert mod.parse_contig_header("malformed_header") is None


def test_cnex_exact_coords_and_lossless_default():
    mod = _load_script("scripts/cnex_to_elements.py", "cnex_to_elements")
    assert mod._MIN_COL_SPECIES == 0
    assert mod.refseq_to_chr("NC_000001.11") == "chr1"
    assert mod.refseq_to_chr("NC_000023.11") == "chrX"
    assert mod.refseq_to_chr("NC_000024.10") == "chrY"
    assert mod.refseq_to_chr("NT_187519.1") == "NT_187519.1"

    chrom = "A" * 100 + "ACGTACGTCCGGTTAA" + "T" * 100
    # Plus strand exact lookup (window intentionally wider than contig)
    res_p = mod.resolve_exact_coords("ACGTACGTCCGGTTAA", chrom, 80, 150, "+", pad=50)
    assert res_p == (101, 116, "+")
    assert res_p[1] - res_p[0] + 1 == 16
    # Minus strand exact lookup (CNEX stores sequence reverse-complemented)
    rc_q = mod.revcomp("ACGTACGTCCGGTTAA")
    res_m = mod.resolve_exact_coords(rc_q, chrom, 80, 150, "-", pad=50)
    assert res_m == (101, 116, "-")
    assert mod.resolve_exact_coords("GGGGGGGGGGGG", chrom, 80, 150, "+", pad=50) is None


def test_elements_to_windows_trim_and_gap_filter(tmp_path: Path):
    species = ["SpA", "SpB", "SpC", "SpD", "SpE", "SpF"]
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(
        json.dumps({"name": "Mini", "anchor": "SpA", "species": species, "layout": "packed"})
    )

    # Block 1: only 2 species present -> must be dropped completely (must not advance packer!)
    # Block 2: 20bp single-species overhang + 140bp core across all 6 species + 20bp overhang
    fas = tmp_path / "elements.fas"
    lines = [
        "###",
        ">SpA.chr1+:1-160",
        "A" * 160,
        ">SpB.chr1+:1-160",
        "C" * 160,
        "###",
        ">SpA.chr2+:1-180",
        "G" * 20 + "ACGT" * 35 + "T" * 20,
    ]
    for sp in species[1:]:
        lines.append(f">{sp}.chr2+:1-180")
        lines.append("-" * 20 + "ACGT" * 35 + "-" * 20)
    fas.write_text("\n".join(lines) + "\n")

    out_dir = tmp_path / "windows"
    env = {"PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/elements_to_windows.py"),
            "--elements",
            str(fas),
            "--spec",
            str(spec_path),
            "--out",
            str(out_dir),
            "--min-col-species",
            "4",
            "--drop-sparse-cols",
            "--max-gap-frac",
            "0.25",
            "--validation-frac",
            "0.0",
            "--force",
        ],
        env={**env, "PATH": ""},
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["splits"]["train"]["elements"] == 1
    assert manifest["splits"]["train"]["windows"] == 2  # + and - strands of 140bp core
    assert manifest["mean_gap_frac"] == 0.0
    assert manifest["mean_species_per_col"] == 6.0

    arr = np.load(out_dir / "train.npy")
    assert arr.shape == (2, 128, 6)
    assert arr.dtype == np.uint8
    assert (arr != 0).all()

    meta = pd.read_parquet(out_dir / "train_meta.parquet")
    # Dropped Block 1 must NOT leave a phantom offset before Block 2.
    assert meta["start"].tolist() == [0, 0]
    assert meta["end"].tolist() == [128, 128]
    assert meta["strand"].tolist() == ["+", "-"]


def test_build_orthogroups_graph_bidirectional_cov(tmp_path: Path):
    species = ["SpA", "SpB", "SpC", "SpD"]
    sp_file = tmp_path / "species.txt"
    sp_file.write_text("\n".join(species) + "\n")

    pep_dir = tmp_path / "pep"
    pep_dir.mkdir()
    for sp in species:
        (pep_dir / f"{sp}.pep").write_text(
            f">g1\n{'M' * 100}\n>frag\n{'K' * 100}\n"
        )

    # Full 4-species clique of RBH hits for g1 (cov >= 0.8), plus an asymmetric
    # short-domain bridge from SpA|frag -> SpB|g1 (qcov=0.9, tcov=0.2) that must
    # be pruned by --min-cov 0.5.
    hits = tmp_path / "hits.m8"
    rows = []
    for sp in species:
        rows.append(f"{sp}|g1\t{sp}|g1\t100.0\t1.0\t1.0\t500\t0")
    for i, s1 in enumerate(species):
        for s2 in species[i + 1 :]:
            rows.append(f"{s1}|g1\t{s2}|g1\t85.0\t0.9\t0.9\t400\t1e-50")
            rows.append(f"{s2}|g1\t{s1}|g1\t85.0\t0.9\t0.9\t400\t1e-50")
    rows.append("SpA|frag\tSpB|g1\t90.0\t0.9\t0.2\t450\t1e-20")
    rows.append("SpB|g1\tSpA|frag\t90.0\t0.2\t0.9\t450\t1e-20")
    hits.write_text("\n".join(rows) + "\n")

    out_tsv = tmp_path / "orthogroups.tsv"
    report_json = tmp_path / "report.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/build_orthogroups_graph.py"),
            "--hits",
            str(hits),
            "--out",
            str(out_tsv),
            "--report",
            str(report_json),
            "--pep",
            str(pep_dir),
            "--species",
            str(sp_file),
            "--min-cov",
            "0.5",
            "--mcl-bin",
            "/nonexistent/mcl",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(report_json.read_text())
    assert report["filtered_cov"] == 2
    assert report["groups_kept"] == 1
    assert report["groups_with_paralog_ambiguity"] == 0
    assert report["dropped_too_large"] == 0
