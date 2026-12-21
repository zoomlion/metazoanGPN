"""Compare our exon-VEP scores with the official baseline predictions.

For each curated dataset we score every ``predictions/*.parquet`` shipped with
the Hugging Face dataset, plus our own ``<dataset>__<tag>.parquet`` when present.
All methods are evaluated on the *same* rows: the intersection of the variants
our model could locate (``ref_match``) and the baseline's finite values.

Baselines differ in sign convention (LLR models score deleterious as negative,
annotation tracks as positive), so a baseline whose raw AUROC is below 0.5 is
flipped and flagged as ``sign_flipped``.

Example
-------
    python benchmark/scripts/eval_all_curated.py \
      --raw benchmark/data/raw/songlab \
      --results benchmark/results/axial --tag exon64_ho \
      --datasets clinvar_vs_benign cosmic ukb_finemapped_coding
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from eval_taxon_scores import auroc, average_precision


def prf(y: np.ndarray, s: np.ndarray) -> dict:
    """AUROC/AUPRC, flipping the sign when a baseline ranks the wrong way."""
    raw = auroc(y, s)
    flipped = False
    if raw < 0.5:
        s = -s
        raw = auroc(y, s)
        flipped = True
    return {
        "auroc": round(raw, 4),
        "auprc": round(average_precision(y, s), 4),
        "sign_flipped": flipped,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=None)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    all_rows = []
    for dataset in args.datasets:
        test = pd.read_parquet(args.raw / dataset / "test.parquet")
        label_col = "label" if "label" in test.columns else "y"
        labels = test[label_col]
        if not pd.api.types.is_numeric_dtype(labels):
            mapping = {"pathogenic": 1, "benign": 0, "true": 1, "false": 0}
            norm = labels.astype(str).str.strip().str.lower()
            labels = norm.map(lambda v: mapping.get(v, v))
        y_all = labels.astype(int).to_numpy()
        keep = np.ones(len(test), dtype=bool)

        ours = None
        if args.results and args.tag:
            path = args.results / f"{dataset}__{args.tag}.parquet"
            if path.exists():
                ours = pd.read_parquet(path)
                if "ref_match" in ours.columns:
                    keep &= ours["ref_match"].to_numpy()
                if len(ours) != len(test):
                    print(f"{dataset}: our frame has {len(ours)} rows vs test {len(test)}, skipping")
                    ours = None

        pred_dir = args.raw / dataset / "predictions"
        preds = {}
        for path in sorted(pred_dir.glob("*.parquet")):
            pred = pd.read_parquet(path)
            if len(pred) != len(test) or "score" not in pred.columns:
                continue
            preds[path.stem] = pred["score"].to_numpy()
            keep &= np.isfinite(preds[path.stem])
        if ours is not None:
            keep &= np.isfinite(ours["score"].to_numpy())

        y = y_all[keep]
        rows = []
        for name, score in preds.items():
            rows.append({"dataset": dataset, "method": name, "n": int(keep.sum()),
                         "n_pos": int(y.sum()), **prf(y, score[keep])})
        if ours is not None:
            rows.append({"dataset": dataset, "method": f"axial-{args.tag}", "n": int(keep.sum()),
                         "n_pos": int(y.sum()), **prf(y, -ours["score"].to_numpy()[keep])})

        rows.sort(key=lambda r: -r["auroc"])
        all_rows.extend(rows)
        print(f"\n== {dataset}  n={int(keep.sum())} pos={int(y.sum())}")
        print(pd.DataFrame(rows)[["method", "auroc", "auprc", "sign_flipped"]].to_string(index=False))

    frame = pd.DataFrame(all_rows)
    print("\n== all")
    print(frame[["dataset", "method", "n", "n_pos", "auroc", "auprc"]].to_string(index=False))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(all_rows, indent=2) + "\n")
        frame.to_csv(args.out.with_suffix(".csv"), index=False)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
