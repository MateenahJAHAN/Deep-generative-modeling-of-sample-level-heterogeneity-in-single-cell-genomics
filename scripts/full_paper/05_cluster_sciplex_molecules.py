#!/usr/bin/env python3
"""
Cluster sciplex samples into molecule groups from MrVI distance matrices.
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
from scipy.cluster.hierarchy import fcluster, linkage, optimal_leaf_ordering
from scipy.spatial.distance import squareform


def get_data_array(path: Path) -> xr.DataArray:
    try:
        ds = xr.open_dataset(path)
        if "distance" in ds.data_vars:
            return ds["distance"]
        first = list(ds.data_vars.keys())[0]
        return ds[first]
    except Exception:
        return xr.open_dataarray(path)


def pick_sample_dims(dims: tuple[str, ...]) -> tuple[str, str]:
    sample_x = None
    sample_y = None
    for d in dims:
        dl = d.lower()
        if sample_x is None and ("sample_x" in dl or dl == "sample"):
            sample_x = d
        elif sample_y is None and ("sample_y" in dl or dl == "sample"):
            sample_y = d
    if sample_x is None or sample_y is None:
        sample_like = [d for d in dims if "sample" in d.lower()]
        if len(sample_like) >= 2:
            sample_x, sample_y = sample_like[0], sample_like[1]
        else:
            sample_x, sample_y = dims[-2], dims[-1]
    return sample_x, sample_y


def main() -> None:
    parser = argparse.ArgumentParser(description="Cluster sciplex molecule groups")
    parser.add_argument("--distance-nc", required=True)
    parser.add_argument("--adata-h5ad", required=True)
    parser.add_argument("--sample-key", required=True)
    parser.add_argument("--molecule-key", required=True)
    parser.add_argument("--n-groups", type=int, default=8)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    darray = get_data_array(Path(args.distance_nc).resolve())
    sample_x_dim, sample_y_dim = pick_sample_dims(tuple(darray.dims))

    # Average across non-sample dims (e.g., cell-type/cluster dimension).
    reduce_dims = [d for d in darray.dims if d not in [sample_x_dim, sample_y_dim]]
    if reduce_dims:
        avg = darray.mean(dim=reduce_dims)
    else:
        avg = darray

    dist_df = avg.to_pandas()
    dist_df = dist_df.astype(float)
    dist_df.to_csv(out_dir / "global_sample_distance_matrix.csv")

    condensed = squareform(dist_df.values)
    Z = linkage(condensed, method="ward")
    Z = optimal_leaf_ordering(Z, condensed)
    groups = fcluster(Z, t=args.n_groups, criterion="maxclust")

    sample_ids = dist_df.index.astype(str).tolist()
    assign_df = pd.DataFrame(
        {"sample_id": sample_ids, "mrvi_group": [f"G{g}" for g in groups]}
    )

    adata = sc.read_h5ad(args.adata_h5ad)
    if args.sample_key not in adata.obs.columns:
        raise KeyError(f"sample key missing from adata.obs: {args.sample_key}")
    if args.molecule_key not in adata.obs.columns:
        raise KeyError(f"molecule key missing from adata.obs: {args.molecule_key}")

    sample_to_molecule = (
        adata.obs[[args.sample_key, args.molecule_key]]
        .astype(str)
        .groupby(args.sample_key)[args.molecule_key]
        .agg(lambda x: x.value_counts().index[0])
    )
    assign_df["molecule"] = assign_df["sample_id"].map(sample_to_molecule)
    assign_df.to_csv(out_dir / "sample_group_assignments.csv", index=False)

    molecule_group_counts = (
        assign_df.groupby(["molecule", "mrvi_group"]).size().rename("n_samples").reset_index()
    )
    molecule_group_counts.to_csv(out_dir / "molecule_group_counts.csv", index=False)

    dominant_group = (
        molecule_group_counts.sort_values("n_samples", ascending=False)
        .drop_duplicates("molecule")
        .rename(columns={"mrvi_group": "dominant_group"})
    )
    dominant_group.to_csv(out_dir / "molecule_dominant_group.csv", index=False)

    ordered = pd.DataFrame(dist_df.values, index=sample_ids, columns=sample_ids)
    group_map = assign_df.set_index("sample_id")["mrvi_group"]
    row_colors = group_map.reindex(ordered.index).fillna("NA")
    palette = dict(zip(sorted(row_colors.unique()), sns.color_palette("tab20", n_colors=len(sorted(row_colors.unique())))))
    color_vector = row_colors.map(palette)

    grid = sns.clustermap(
        ordered,
        row_linkage=Z,
        col_linkage=Z,
        row_colors=color_vector,
        col_colors=color_vector,
        xticklabels=False,
        yticklabels=False,
        cmap="viridis",
    )
    grid.fig.savefig(out_dir / "molecule_group_heatmap.png", dpi=200, bbox_inches="tight")
    plt.close(grid.fig)

    print(f"[saved] {out_dir / 'sample_group_assignments.csv'}")
    print(f"[saved] {out_dir / 'molecule_group_heatmap.png'}")
    print("Molecule grouping complete.")


if __name__ == "__main__":
    main()
