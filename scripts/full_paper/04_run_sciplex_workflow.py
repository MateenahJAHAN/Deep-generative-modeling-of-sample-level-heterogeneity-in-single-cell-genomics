#!/usr/bin/env python3
"""
Phase 2 - SCIPLEX workflow for molecule grouping with MrVI.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import scanpy as sc


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def run_cmd(cmd: list[str]) -> None:
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def choose_first_existing(columns: list[str], candidates: list[str]) -> str:
    for key in candidates:
        if key in columns:
            return key
    raise KeyError(f"None of these keys found: {candidates}")


def detect_keys(h5ad_path: Path) -> dict[str, str]:
    adata = sc.read_h5ad(h5ad_path)
    cols = list(adata.obs.columns)
    sample_key = choose_first_existing(cols, ["product_dose", "sample_assignment", "product_name"])
    batch_key = choose_first_existing(cols, ["plate_oligo", "replicate", "plate", "batch"])
    label_key = choose_first_existing(cols, ["cell_type", "Celltype", "initial_clustering", "leiden"])
    molecule_key = choose_first_existing(cols, ["product_name", "product", "treatment"])
    return {
        "sample_key": sample_key,
        "batch_key": batch_key,
        "label_key": label_key,
        "molecule_key": molecule_key,
    }


def pick_cluster_name(h5ad_path: Path, label_key: str) -> str:
    adata = sc.read_h5ad(h5ad_path)
    return str(adata.obs[label_key].value_counts().index[0])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SCIPLEX MrVI workflow")
    parser.add_argument("--input-h5ad", default="data/raw/sciplex_from_paper.h5ad")
    parser.add_argument("--sample-key", default="")
    parser.add_argument("--batch-key", default="")
    parser.add_argument("--label-key", default="")
    parser.add_argument("--molecule-key", default="")
    parser.add_argument("--n-top-genes", type=int, default=5000)
    parser.add_argument("--max-epochs", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--n-groups", type=int, default=8)
    args = parser.parse_args()

    root = repo_root()
    py = sys.executable
    input_h5ad = (root / args.input_h5ad).resolve()
    if not input_h5ad.exists():
        raise FileNotFoundError(
            f"Input SCIPLEX dataset not found: {input_h5ad}\n"
            "Download with: python scripts/full_paper/01_download_phase2_data.py --download-sciplex"
        )

    detected = detect_keys(input_h5ad)
    sample_key = args.sample_key or detected["sample_key"]
    batch_key = args.batch_key or detected["batch_key"]
    label_key = args.label_key or detected["label_key"]
    molecule_key = args.molecule_key or detected["molecule_key"]

    print("Using keys:")
    print(f"- sample_key:   {sample_key}")
    print(f"- batch_key:    {batch_key}")
    print(f"- label_key:    {label_key}")
    print(f"- molecule_key: {molecule_key}")

    processed_h5ad = root / "data/processed/sciplex_hvg.h5ad"
    with_u_h5ad = root / "data/processed/sciplex_with_u.h5ad"
    report_dir = root / "results/full_paper/sciplex/report"
    model_dir = root / "results/full_paper/sciplex/model/mrvi_model"
    fig_dir = root / "results/full_paper/sciplex/figures"
    dist_nc = root / "results/full_paper/sciplex/distances/local_sample_distances.nc"
    dist_fig = root / "results/full_paper/sciplex/figures/sample_distance_heatmap.png"

    run_cmd(
        [
            py,
            str(root / "scripts/day03_preprocess_data.py"),
            "--input-h5ad",
            str(input_h5ad),
            "--output-h5ad",
            str(processed_h5ad),
            "--n-top-genes",
            str(args.n_top_genes),
        ]
    )
    run_cmd(
        [
            py,
            str(root / "scripts/day04_inspect_design.py"),
            "--input-h5ad",
            str(processed_h5ad),
            "--sample-key",
            sample_key,
            "--batch-key",
            batch_key,
            "--label-key",
            label_key,
            "--out-dir",
            str(report_dir),
        ]
    )
    run_cmd(
        [
            py,
            str(root / "scripts/day05_train_mrvi.py"),
            "--input-h5ad",
            str(processed_h5ad),
            "--sample-key",
            sample_key,
            "--batch-key",
            batch_key,
            "--model-dir",
            str(model_dir),
            "--max-epochs",
            str(args.max_epochs),
            "--batch-size",
            str(args.batch_size),
        ]
    )
    run_cmd(
        [
            py,
            str(root / "scripts/day06_latent_and_embedding.py"),
            "--input-h5ad",
            str(processed_h5ad),
            "--model-dir",
            str(model_dir),
            "--output-h5ad",
            str(with_u_h5ad),
            "--label-key",
            label_key,
            "--status-key",
            molecule_key,
            "--figure-dir",
            str(fig_dir),
        ]
    )

    cluster_name = pick_cluster_name(processed_h5ad, label_key)
    run_cmd(
        [
            py,
            str(root / "scripts/day07_sample_distances.py"),
            "--input-h5ad",
            str(with_u_h5ad),
            "--model-dir",
            str(model_dir),
            "--groupby",
            label_key,
            "--cluster-name",
            cluster_name,
            "--sample-key",
            sample_key,
            "--status-key",
            molecule_key,
            "--onset-key",
            batch_key,
            "--distance-out",
            str(dist_nc),
            "--figure-out",
            str(dist_fig),
        ]
    )
    run_cmd(
        [
            py,
            str(root / "scripts/full_paper/05_cluster_sciplex_molecules.py"),
            "--distance-nc",
            str(dist_nc),
            "--adata-h5ad",
            str(with_u_h5ad),
            "--sample-key",
            sample_key,
            "--molecule-key",
            molecule_key,
            "--n-groups",
            str(args.n_groups),
            "--out-dir",
            str(root / "results/full_paper/sciplex/molecule_groups"),
        ]
    )

    print("SCIPLEX workflow complete.")
    print("Outputs root: results/full_paper/sciplex")


if __name__ == "__main__":
    main()
