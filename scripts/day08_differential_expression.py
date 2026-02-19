#!/usr/bin/env python3
"""
Day 8: Guided analysis with MrVI differential expression.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
import xarray as xr


def get_mrvi_class():
    try:
        from scvi.external import MRVI  # type: ignore

        return MRVI
    except Exception:
        from scvi.external import MrVI  # type: ignore

        return MrVI


def as_dataset(result_obj: xr.Dataset | xr.DataArray) -> xr.Dataset:
    if isinstance(result_obj, xr.Dataset):
        return result_obj
    return result_obj.to_dataset(name="value")


def pick_var(dataset: xr.Dataset, preferred: str) -> str:
    if preferred in dataset.data_vars:
        return preferred
    for name in dataset.data_vars:
        if preferred in name:
            return name
    return list(dataset.data_vars.keys())[0]


def pick_dim(dataset: xr.Dataset, candidates: list[str]) -> str | None:
    for dim in candidates:
        if dim in dataset.dims:
            return dim
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run differential expression with MrVI")
    parser.add_argument(
        "--input-h5ad",
        default="data/processed/haniffa_hvg_10k_with_u.h5ad",
    )
    parser.add_argument("--model-dir", default="results/model/mrvi_model")
    parser.add_argument("--sample-cov-key", default="Status")
    parser.add_argument(
        "--target-level",
        default="Covid",
        help="Category level to contrast against reference (e.g., Covid).",
    )
    parser.add_argument("--label-key", default="initial_clustering")
    parser.add_argument(
        "--cell-types",
        default="CD16,DCs,CD14,B_cell",
        help="Comma-separated list of cell types for top-gene heatmap.",
    )
    parser.add_argument("--de-out", default="results/de/day8_de_results.nc")
    parser.add_argument(
        "--effect-figure-out",
        default="results/figures/day8_de_effect_embedding.png",
    )
    parser.add_argument(
        "--heatmap-out",
        default="results/figures/day8_de_top_genes_heatmap.png",
    )
    args = parser.parse_args()

    adata = sc.read_h5ad(args.input_h5ad)
    MRVI = get_mrvi_class()
    model = MRVI.load(args.model_dir, adata=adata)

    # Match tutorial behavior where coefficient corresponds to Covid.
    if hasattr(model, "sample_info") and args.sample_cov_key in model.sample_info.columns:
        cov_series = model.sample_info[args.sample_cov_key]
        if str(cov_series.dtype) == "category":
            categories = list(cov_series.cat.categories)
            if "Healthy" in categories and args.target_level in categories:
                new_order = ["Healthy"] + [c for c in categories if c != "Healthy"]
                model.sample_info[args.sample_cov_key] = cov_series.cat.reorder_categories(new_order)

    print("[step] Running differential expression.")
    de_res_raw = model.differential_expression(
        sample_cov_keys=[args.sample_cov_key],
        store_lfc=True,
    )
    de_res = as_dataset(de_res_raw)

    de_out = Path(args.de_out).resolve()
    de_out.parent.mkdir(parents=True, exist_ok=True)
    de_res.to_netcdf(de_out)
    print(f"[saved] {de_out}")

    cov_dim = pick_dim(de_res, ["covariate", args.sample_cov_key])
    cell_dim = pick_dim(de_res, ["cell_name", "cell"])
    gene_dim = pick_dim(de_res, ["gene", "var"])
    covariate_label = f"{args.sample_cov_key}_{args.target_level}"

    effect_var = pick_var(de_res, "effect_size")
    lfc_var = pick_var(de_res, "lfc")

    if cov_dim is not None and cell_dim is not None:
        effect_da = de_res[effect_var].sel({cov_dim: covariate_label})
        effect_series = effect_da.to_series()
        adata.obs["de_effect_size"] = effect_series.reindex(adata.obs_names).values

        if "u_mde" in adata.obsm:
            fig = sc.pl.embedding(
                adata,
                basis="u_mde",
                color=[args.label_key, "de_effect_size"],
                ncols=1,
                show=False,
                return_fig=True,
                vmax=np.quantile(np.asarray(effect_da.values).ravel(), 0.95),
                cmap="viridis",
            )
            effect_figure_out = Path(args.effect_figure_out).resolve()
            effect_figure_out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(effect_figure_out, dpi=180, bbox_inches="tight")
            plt.close(fig)
            print(f"[saved] {effect_figure_out}")
        else:
            print("[warn] 'u_mde' not found in adata.obsm; skipped embedding figure.")

    # Top genes heatmap by selected cell types
    if cov_dim is not None and cell_dim is not None and gene_dim is not None:
        requested_cell_types = [ct.strip() for ct in args.cell_types.split(",") if ct.strip()]
        top_genes_per_cell_type: dict[str, set[str]] = {}
        for cell_type in requested_cell_types:
            if cell_type not in set(adata.obs[args.label_key].astype(str)):
                continue
            cell_ids = adata.obs_names[adata.obs[args.label_key].astype(str) == cell_type]
            if len(cell_ids) == 0:
                continue
            lfc_mean = (
                de_res.sel({cell_dim: cell_ids, cov_dim: covariate_label})[lfc_var]
                .mean(dim=cell_dim)
                .to_pandas()
            )
            top_genes_per_cell_type[cell_type] = set(lfc_mean.abs().nlargest(5).index.tolist())

        if top_genes_per_cell_type:
            all_top_genes = sorted(set.union(*top_genes_per_cell_type.values()))
            rows = []
            row_labels = []
            for cell_type in requested_cell_types:
                if cell_type not in top_genes_per_cell_type:
                    continue
                cell_ids = adata.obs_names[adata.obs[args.label_key].astype(str) == cell_type]
                lfc_vals = (
                    de_res.sel({cell_dim: cell_ids, gene_dim: all_top_genes, cov_dim: covariate_label})[
                        lfc_var
                    ]
                    .mean(dim=cell_dim)
                    .values
                )
                rows.append(np.asarray(lfc_vals).ravel())
                row_labels.append(cell_type)

            heatmap_df = pd.DataFrame(rows, index=row_labels, columns=all_top_genes)
            grid = sns.clustermap(heatmap_df, annot=True, cmap="viridis", fmt=".2f")
            heatmap_out = Path(args.heatmap_out).resolve()
            heatmap_out.parent.mkdir(parents=True, exist_ok=True)
            grid.fig.savefig(heatmap_out, dpi=180, bbox_inches="tight")
            plt.close(grid.fig)
            print(f"[saved] {heatmap_out}")

    print("Day 8 complete.")


if __name__ == "__main__":
    main()
