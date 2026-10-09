"""Download the official benchmark files into benchmark/data/raw and verify sha256.

Only the files required by this benchmark are fetched (no whole-repo clones).
Falls back to hf-mirror.com when huggingface.co fails. sha256 for the
gpn-star-scores shard is queried from the Hugging Face API at runtime.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
RAW = BENCH / "data/raw"
TIMEOUT = "1800"
MIRROR = "https://hf-mirror.com"

MANIFEST: list[tuple[str, str, int, str | None]] = [
    ("songlab/gnomad_balanced", "test.parquet", 66742954,
     "def925367fbb7b61c5a078295cccfea2fee09dfc05234013791417f8664f8497"),
    ("songlab/gnomad_balanced", "predictions/GPN-Star-V100.parquet", 55411822,
     "b965db1c4086db8d1ac845c5ac8e347e53363e2fd7080e93106229ed9056bc37"),
    ("songlab/gnomad_balanced", "predictions/PhyloP-V100.parquet", 21567471,
     "5dd8d2fadec9c8a5aa66bc567656315a205571fe905694a88b10dafe011f07be"),
    ("songlab/gnomad_balanced", "predictions/PhastCons-V100.parquet", 12392580,
     "6ca4f695bc9da0f721f68428d0b3878d9e53c16bd5e7e25c91d62a5bbe437f25"),
    ("songlab/omim_traitgym", "test.parquet", 50636,
     "2d70998c105630f1458658d9cabbeebb19b3776ec0cf03601d154692efcc34da"),
    ("songlab/omim_traitgym", "predictions/GPN-Star-V100.parquet", 20255,
     "e3524f1074996219b3f8482c2b63937d99d80ff01f1f6b08f4fe46b72f4d7dfe"),
    ("songlab/ukb_finemapped_nc_traitgym", "test.parquet", 411768,
     "5595e961b940e584f8013f274d44e1e52f7f8feea0030eb2541402ede90e6902"),
    ("songlab/ukb_finemapped_nc_traitgym", "predictions/GPN-Star-V100.parquet", 67197,
     "665ae13d210e780a3d2d2ef42a87ad7afa17034038b0b170dfa5061a5b9768fc"),
    ("songlab/clinvar_vs_benign", "test.parquet", 797911,
     "7dfa2ddeeb015c2521502f2c8aba966a0b5034ab838e337476c7e576ebed5dc5"),
    ("songlab/cosmic", "test.parquet", 468335,
     "6cc7478e2b9d5d7b81309ff2a14e4db72492f77946cd981db4355995f190860a"),
    ("songlab/ukb_finemapped_coding", "test.parquet", 100055,
     "9ab296eef83541f233be2f4ad3b324fca2bd8e7ee5721e34bddcdea357747276"),
    ("songlab/gpn-star-scores", "data/gpn-star-hg38-v100-200m/llr/llr_chr22.parquet",
     783031200, None),
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def api_sha256(repo: str, wanted: str) -> str | None:
    url = f"https://huggingface.co/api/datasets/{repo}?blobs=true"
    result = subprocess.run(
        ["curl", "-sSL", "--max-time", "120", url], capture_output=True, text=True
    )
    if result.returncode != 0:
        return None
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        return None
    for sibling in payload.get("siblings", []):
        if sibling.get("rfilename") == wanted:
            return (sibling.get("lfs") or {}).get("sha256")
    return None


def download(repo: str, filename: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    for base in ("https://huggingface.co", MIRROR):
        url = f"{base}/datasets/{repo}/resolve/main/{filename}"
        for attempt in range(4):
            command = [
                "curl", "-sSL", "--retry", "2", "--retry-delay", "3",
                "--max-time", TIMEOUT, "-C", "-", "-o", str(part), url,
            ]
            result = subprocess.run(command)
            if result.returncode == 0 and part.exists() and part.stat().st_size > 0:
                part.replace(dest)
                return
            print(f"     retry {attempt + 1} via {base} for {filename}")
            time.sleep(5)
    raise SystemExit(f"download failed: {repo}/{filename}")


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    sums: list[str] = []
    for repo, filename, size, sha in MANIFEST:
        dest = RAW / repo / filename
        expected = sha or api_sha256(repo, filename)
        if dest.exists() and dest.stat().st_size == size:
            actual = sha256_file(dest)
            if expected is None or actual == expected:
                print(f"OK   {repo}/{filename} ({size} bytes, cached)")
                sums.append(f"{actual}  {repo}/{filename}")
                continue
        print(f"GET  {repo}/{filename} ({size/1e6:.1f} MB)")
        if dest.exists():
            dest.unlink()
        download(repo, filename, dest)
        actual_size = dest.stat().st_size
        if actual_size != size:
            raise SystemExit(f"size mismatch for {repo}/{filename}: {actual_size} != {size}")
        actual = sha256_file(dest)
        if expected is not None and actual != expected:
            raise SystemExit(f"sha256 mismatch for {repo}/{filename}")
        print(f"DONE {repo}/{filename}")
        sums.append(f"{actual}  {repo}/{filename}")
    (RAW / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(f"wrote {RAW / 'SHA256SUMS'} ({len(sums)} files)")


if __name__ == "__main__":
    main()
