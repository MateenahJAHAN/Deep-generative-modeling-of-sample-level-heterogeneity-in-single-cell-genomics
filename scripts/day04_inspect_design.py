#!/usr/bin/env python3
"""
Day 4: Inspect experimental design columns (sample key, batch key, labels).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import scanpy as sc


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect sample/batch/label metadata")
    parser.add_argument(
        "--input-h5ad",
        default="data/processed/haniffa_hvg_10k.h5ad",
        help="Input preprocessed h5ad path.",
    )
    parser.add_argument("--sample-key", default="patient_id")
    parser.add_argument("--batch-key", default="Site")
    parser.add_argument("--label-key", default="initial_clustering")
    parser.add_argument(
        "--out-dir",
        default="results/report",
        help="Directory for design summaries.",
    )
    args = parser.parse_args()

    adata = sc.read_h5ad(args.input_h5ad)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    for key_name in [args.sample_key, args.batch_key, args.label_key]:
        if key_name not in adata.obs.columns:
            raise KeyError(
                f"Column '{key_name}' not found in adata.obs. "
                "Please choose a valid metadata key."
            )

    print("Design keys found:")
    print(f"- sample_key: {args.sample_key}")
    print(f"- batch_key:  {args.batch_key}")
    print(f"- label_key:  {args.label_key}")

    summary = pd.DataFrame(
        {
            "n_cells": [adata.n_obs],
            "n_genes": [adata.n_vars],
            "n_samples": [adata.obs[args.sample_key].nunique()],
            "n_batches": [adata.obs[args.batch_key].nunique()],
            "n_labels": [adata.obs[args.label_key].nunique()],
        }
    )

    sample_counts = (
        adata.obs.groupby(args.sample_key, observed=False)
        .size()
        .sort_values(ascending=False)
        .rename("n_cells")
        .to_frame()
    )
    batch_counts = (
        adata.obs.groupby(args.batch_key, observed=False)
        .size()
        .sort_values(ascending=False)
        .rename("n_cells")
        .to_frame()
    )
    label_counts = (
        adata.obs.groupby(args.label_key, observed=False)
        .size()
        .sort_values(ascending=False)
        .rename("n_cells")
        .to_frame()
    )

    summary.to_csv(out_dir / "day4_design_summary.csv", index=False)
    sample_counts.to_csv(out_dir / "day4_sample_cell_counts.csv")
    batch_counts.to_csv(out_dir / "day4_batch_cell_counts.csv")
    label_counts.to_csv(out_dir / "day4_label_cell_counts.csv")

    print(f"Saved summaries in: {out_dir}")
    print("Day 4 complete.")


if __name__ == "__main__":
    main()
