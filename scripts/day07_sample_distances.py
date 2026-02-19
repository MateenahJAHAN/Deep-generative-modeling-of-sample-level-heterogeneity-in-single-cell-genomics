#!/usr/bin/env python3
"""
Day 7: Compute local sample-sample distances and plot a cluster heatmap.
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
from matplotlib.colors import to_hex
from scipy.cluster.hierarchy import linkage, optimal_leaf_ordering
from scipy.spatial.distance import squareform


def get_mrvi_class():
    try:
        from scvi.external import MRVI  # type: ignore

        return MRVI
    except Exception:
        from scvi.external import MrVI  # type: ignore

        return MrVI


def pick_distance_array(obj: xr.Dataset | xr.DataArray, groupby: str) -> xr.DataArray:
    if isinstance(obj, xr.DataArray):
        return obj
    if groupby in obj.data_vars:
        return obj[groupby]
    if "distance" in obj.data_vars:
        return obj["distance"]
    first_key = list(obj.data_vars.keys())[0]
    return obj[first_key]


def build_sample_info(
    adata,
    sample_key: str,
    status_key: str,
    onset_key: str,
    model,
) -> pd.DataFrame:
    if hasattr(model, "sample_info"):
        sample_info = model.sample_info.copy()
        if "sample_id" not in sample_info.columns and sample_key in sample_info.columns:
            sample_info = sample_info.rename(columns={sample_key: "sample_id"})
        return sample_info

    cols = [sample_key]
    for key in [status_key, onset_key]:
        if key in adata.obs.columns:
            cols.append(key)
    sample_info = (
        adata.obs[cols].drop_duplicates(subset=[sample_key]).rename(columns={sample_key: "sample_id"})
    )
    return sample_info


def get_row_colors(sample_info: pd.DataFrame, sample_order: list[str], status_key: str, onset_key: str):
    sample_info = sample_info.set_index("sample_id")
    sample_info = sample_info.reindex(sample_order)
    covid_map = {"Covid": "red", "Healthy": "green"}

    def onset_color(value):
        cmap = sns.color_palette("viridis", as_cmap=True)
        if pd.isna(value):
            return to_hex(np.array([0.7, 0.7, 0.7, 1.0]))
        if str(value).lower() == "healthy":
            return to_hex(np.array([0.5, 0.5, 0.5, 1.0]))
        try:
            scaled = float(value) / 30.0
            scaled = max(0.0, min(1.0, scaled))
            return to_hex(cmap(scaled))
        except ValueError:
            return to_hex(np.array([0.7, 0.7, 0.7, 1.0]))

    covid_colors = (
        sample_info[status_key].map(covid_map).fillna("#b0b0b0")
        if status_key in sample_info.columns
        else pd.Series(["#b0b0b0"] * len(sample_info), index=sample_info.index)
    )
    onset_colors = (
        sample_info[onset_key].map(onset_color)
        if onset_key in sample_info.columns
        else pd.Series(["#b0b0b0"] * len(sample_info), index=sample_info.index)
    )
    return pd.DataFrame({"status": covid_colors, "onset": onset_colors})


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute local sample distances from MrVI")
    parser.add_argument(
        "--input-h5ad",
        default="data/processed/haniffa_hvg_10k_with_u.h5ad",
        help="Input h5ad path.",
    )
    parser.add_argument("--model-dir", default="results/model/mrvi_model")
    parser.add_argument("--groupby", default="initial_clustering")
    parser.add_argument("--cluster-name", default="CD16")
    parser.add_argument("--sample-key", default="patient_id")
    parser.add_argument("--status-key", default="Status")
    parser.add_argument("--onset-key", default="Days_from_onset")
    parser.add_argument(
        "--distance-out",
        default="results/distances/day7_local_sample_distances.nc",
        help="Output NetCDF for local distance tensors.",
    )
    parser.add_argument(
        "--figure-out",
        default="results/figures/day7_cd16_sample_distance_heatmap.png",
        help="Output heatmap figure path.",
    )
    args = parser.parse_args()

    adata = sc.read_h5ad(args.input_h5ad)
    MRVI = get_mrvi_class()
    model = MRVI.load(args.model_dir, adata=adata)

    print("[step] Computing local sample distances.")
    dists = model.get_local_sample_distances(
        keep_cell=False,
        groupby=args.groupby,
        batch_size=32,
    )

    distance_out = Path(args.distance_out).resolve()
    distance_out.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(dists, xr.DataArray):
        dists.to_dataset(name="distance").to_netcdf(distance_out)
    else:
        dists.to_netcdf(distance_out)
    print(f"[saved] {distance_out}")

    darray = pick_distance_array(dists, args.groupby)
    group_dim = None
    for candidate in [f"{args.groupby}_name", args.groupby]:
        if candidate in darray.dims:
            group_dim = candidate
            break
    if group_dim is None:
        raise ValueError(
            f"Could not find group dimension for groupby='{args.groupby}'. Dims: {darray.dims}"
        )

    d_cluster = darray.sel({group_dim: args.cluster_name})
    df = d_cluster.to_pandas()
    sample_order = list(df.index.astype(str))

    condensed = squareform(df.values)
    linkage_matrix = linkage(condensed, method="ward")
    linkage_matrix = optimal_leaf_ordering(linkage_matrix, condensed)

    sample_info = build_sample_info(
        adata=adata,
        sample_key=args.sample_key,
        status_key=args.status_key,
        onset_key=args.onset_key,
        model=model,
    )
    row_colors = get_row_colors(
        sample_info=sample_info,
        sample_order=sample_order,
        status_key=args.status_key,
        onset_key=args.onset_key,
    )

    cluster_grid = sns.clustermap(
        df,
        row_linkage=linkage_matrix,
        col_linkage=linkage_matrix,
        row_colors=row_colors,
        xticklabels=False,
        yticklabels=False,
        cmap="viridis",
    )

    figure_out = Path(args.figure_out).resolve()
    figure_out.parent.mkdir(parents=True, exist_ok=True)
    cluster_grid.fig.savefig(figure_out, dpi=180, bbox_inches="tight")
    plt.close(cluster_grid.fig)
    print(f"[saved] {figure_out}")
    print("Day 7 complete.")


if __name__ == "__main__":
    main()
