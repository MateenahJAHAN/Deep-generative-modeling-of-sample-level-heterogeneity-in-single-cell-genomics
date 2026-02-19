#!/usr/bin/env python3
"""
Day 3: Basic preprocessing and highly variable gene selection.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import scanpy as sc


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess Haniffa tutorial dataset")
    parser.add_argument(
        "--input-h5ad",
        default="data/raw/haniffa_tutorial_subset.h5ad",
        help="Input h5ad path.",
    )
    parser.add_argument(
        "--output-h5ad",
        default="data/processed/haniffa_hvg_10k.h5ad",
        help="Output h5ad path.",
    )
    parser.add_argument(
        "--n-top-genes",
        type=int,
        default=10000,
        help="Number of highly variable genes to keep.",
    )
    args = parser.parse_args()

    input_path = Path(args.input_h5ad).resolve()
    output_path = Path(args.output_h5ad).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[read] {input_path}")
    adata = sc.read_h5ad(input_path)
    print(f"[shape before] cells={adata.n_obs}, genes={adata.n_vars}")

    # Keep raw counts for models that require/count on raw count values.
    adata.layers["counts"] = adata.X.copy()

    print(
        "[step] Selecting highly variable genes "
        f"(n_top_genes={args.n_top_genes}, flavor='seurat_v3')."
    )
    try:
        sc.pp.highly_variable_genes(
            adata,
            n_top_genes=args.n_top_genes,
            flavor="seurat_v3",
            subset=True,
            inplace=True,
        )
    except Exception as exc:
        print(
            "[warn] seurat_v3 failed. Falling back to flavor='seurat'. "
            f"Reason: {exc}"
        )
        sc.pp.highly_variable_genes(
            adata,
            n_top_genes=args.n_top_genes,
            flavor="seurat",
            subset=True,
            inplace=True,
        )

    print(f"[shape after] cells={adata.n_obs}, genes={adata.n_vars}")
    print(f"[write] {output_path}")
    adata.write_h5ad(output_path)
    print("Day 3 complete.")


if __name__ == "__main__":
    main()
