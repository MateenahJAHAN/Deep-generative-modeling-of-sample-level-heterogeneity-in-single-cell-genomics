#!/usr/bin/env python3
"""
Day 6: Extract latent representation and visualize cell embedding.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import scanpy as sc
import scvi


def get_mrvi_class():
    try:
        from scvi.external import MRVI  # type: ignore

        return MRVI
    except Exception:
        from scvi.external import MrVI  # type: ignore

        return MrVI


def main() -> None:
    parser = argparse.ArgumentParser(description="Create latent embedding plots")
    parser.add_argument(
        "--input-h5ad",
        default="data/processed/haniffa_hvg_10k.h5ad",
        help="Input processed h5ad path.",
    )
    parser.add_argument("--model-dir", default="results/model/mrvi_model")
    parser.add_argument(
        "--output-h5ad",
        default="data/processed/haniffa_hvg_10k_with_u.h5ad",
        help="Output h5ad including latent coordinates.",
    )
    parser.add_argument("--label-key", default="initial_clustering")
    parser.add_argument("--status-key", default="Status")
    parser.add_argument("--figure-dir", default="results/figures")
    args = parser.parse_args()

    adata = sc.read_h5ad(args.input_h5ad)
    MRVI = get_mrvi_class()
    model = MRVI.load(args.model_dir, adata=adata)

    print("[step] Getting U latent representation.")
    u = model.get_latent_representation()
    adata.obsm["X_mrvi_u"] = u

    print("[step] Building 2D embedding from U.")
    try:
        u_mde = scvi.model.utils.mde(u)
        adata.obsm["u_mde"] = u_mde
    except Exception as exc:
        print(f"[warn] MDE failed ({exc}). Falling back to UMAP.")
        sc.pp.neighbors(adata, use_rep="X_mrvi_u")
        sc.tl.umap(adata)
        adata.obsm["u_mde"] = adata.obsm["X_umap"]

    figure_dir = Path(args.figure_dir).resolve()
    figure_dir.mkdir(parents=True, exist_ok=True)

    for key in [args.label_key, args.status_key]:
        if key not in adata.obs.columns:
            print(f"[warn] Key '{key}' not found in adata.obs. Skipping figure.")
            continue
        fig = sc.pl.embedding(
            adata,
            basis="u_mde",
            color=key,
            show=False,
            return_fig=True,
        )
        out_path = figure_dir / f"day6_u_mde_{key}.png"
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(f"[saved] {out_path}")

    output_h5ad = Path(args.output_h5ad).resolve()
    output_h5ad.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(output_h5ad)
    print(f"[saved] {output_h5ad}")
    print("Day 6 complete.")


if __name__ == "__main__":
    main()
