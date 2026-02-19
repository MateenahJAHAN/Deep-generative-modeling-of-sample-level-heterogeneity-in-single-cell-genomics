#!/usr/bin/env python3
"""
Day 9: Guided analysis with MrVI differential abundance.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import scanpy as sc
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


def pick_dim(dataset: xr.Dataset, candidates: list[str]) -> str | None:
    for dim in candidates:
        if dim in dataset.dims:
            return dim
    return None


def pick_var(dataset: xr.Dataset, preferred_substring: str) -> str:
    for name in dataset.data_vars:
        if preferred_substring in name:
            return name
    return list(dataset.data_vars.keys())[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run differential abundance with MrVI")
    parser.add_argument(
        "--input-h5ad",
        default="data/processed/haniffa_hvg_10k_with_u.h5ad",
    )
    parser.add_argument("--model-dir", default="results/model/mrvi_model")
    parser.add_argument("--sample-cov-key", default="Status")
    parser.add_argument("--target-level", default="Covid")
    parser.add_argument("--reference-level", default="Healthy")
    parser.add_argument("--label-key", default="initial_clustering")
    parser.add_argument("--da-out", default="results/da/day9_da_results.nc")
    parser.add_argument(
        "--figure-out",
        default="results/figures/day9_da_effect_embedding.png",
    )
    parser.add_argument(
        "--output-h5ad",
        default="data/processed/haniffa_hvg_10k_with_u_da.h5ad",
    )
    args = parser.parse_args()

    adata = sc.read_h5ad(args.input_h5ad)
    MRVI = get_mrvi_class()
    model = MRVI.load(args.model_dir, adata=adata)

    print("[step] Running differential abundance.")
    da_res_raw = model.differential_abundance(sample_cov_keys=[args.sample_cov_key])
    da_res = as_dataset(da_res_raw)

    da_out = Path(args.da_out).resolve()
    da_out.parent.mkdir(parents=True, exist_ok=True)
    da_res.to_netcdf(da_out)
    print(f"[saved] {da_out}")

    log_prob_var = pick_var(da_res, "log_probs")
    status_dim = pick_dim(da_res, [args.sample_cov_key, "Status", "covariate"])
    cell_dim = pick_dim(da_res, ["cell_name", "cell"])

    if status_dim is None or cell_dim is None:
        print(
            f"[warn] Could not find expected dims in DA result. dims={da_res.dims}. "
            "Skipping DA embedding figure."
        )
    else:
        target_log_probs = da_res[log_prob_var].sel({status_dim: args.target_level})
        ref_log_probs = da_res[log_prob_var].sel({status_dim: args.reference_level})
        da_score = target_log_probs - ref_log_probs

        da_series = da_score.to_series()
        adata.obs["da_log_prob_ratio"] = da_series.reindex(adata.obs_names).values

        if "u_mde" in adata.obsm:
            fig = sc.pl.embedding(
                adata,
                basis="u_mde",
                color=[args.label_key, "da_log_prob_ratio"],
                ncols=1,
                show=False,
                return_fig=True,
                vmin=-1,
                vmax=1,
                cmap="coolwarm",
            )
            figure_out = Path(args.figure_out).resolve()
            figure_out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(figure_out, dpi=180, bbox_inches="tight")
            plt.close(fig)
            print(f"[saved] {figure_out}")
        else:
            print("[warn] 'u_mde' not found in adata.obsm; skipped DA embedding figure.")

    output_h5ad = Path(args.output_h5ad).resolve()
    output_h5ad.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(output_h5ad)
    print(f"[saved] {output_h5ad}")
    print("Day 9 complete.")


if __name__ == "__main__":
    main()
