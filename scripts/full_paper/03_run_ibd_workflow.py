#!/usr/bin/env python3
"""
Phase 2 - IBD cohort workflow.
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


def choose_cluster(adata_path: Path, label_key: str) -> str:
    adata = sc.read_h5ad(adata_path)
    if label_key not in adata.obs.columns:
        raise KeyError(f"label key '{label_key}' missing in dataset.")
    return str(adata.obs[label_key].value_counts().index[0])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run IBD MrVI workflow")
    parser.add_argument(
        "--input-h5ad",
        default="data/raw/ibd_scp1884.h5ad",
        help="Path to IBD h5ad (manual download expected).",
    )
    parser.add_argument("--sample-key", default="biosample_id")
    parser.add_argument("--batch-key", default="Layer_Chem")
    parser.add_argument("--label-key", default="Celltype")
    parser.add_argument(
        "--covariate-key",
        default="Type",
        help="Sample-level covariate for guided DE/DA (optional).",
    )
    parser.add_argument(
        "--target-level",
        default="CD",
        help="Target category inside covariate key for guided DE/DA.",
    )
    parser.add_argument(
        "--cluster-name",
        default="",
        help="Cluster to visualize in Day 7 heatmap. If empty, top-frequency cluster is used.",
    )
    parser.add_argument("--run-guided", action="store_true")
    parser.add_argument("--max-epochs", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--n-top-genes", type=int, default=10000)
    args = parser.parse_args()

    root = repo_root()
    py = sys.executable
    input_h5ad = (root / args.input_h5ad).resolve()
    if not input_h5ad.exists():
        raise FileNotFoundError(
            f"Input IBD dataset not found: {input_h5ad}\n"
            "See manual instructions in data/raw/IBD_manual_download_instructions.md"
        )

    processed_h5ad = root / "data/processed/ibd_hvg.h5ad"
    with_u_h5ad = root / "data/processed/ibd_with_u.h5ad"
    report_dir = root / "results/full_paper/ibd/report"
    model_dir = root / "results/full_paper/ibd/model/mrvi_model"
    fig_dir = root / "results/full_paper/ibd/figures"
    dist_nc = root / "results/full_paper/ibd/distances/local_sample_distances.nc"
    dist_fig = root / "results/full_paper/ibd/figures/sample_distance_heatmap.png"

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
            args.sample_key,
            "--batch-key",
            args.batch_key,
            "--label-key",
            args.label_key,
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
            args.sample_key,
            "--batch-key",
            args.batch_key,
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
            args.label_key,
            "--status-key",
            args.covariate_key,
            "--figure-dir",
            str(fig_dir),
        ]
    )

    cluster_name = args.cluster_name or choose_cluster(processed_h5ad, args.label_key)
    print(f"Using cluster for heatmap: {cluster_name}")

    run_cmd(
        [
            py,
            str(root / "scripts/day07_sample_distances.py"),
            "--input-h5ad",
            str(with_u_h5ad),
            "--model-dir",
            str(model_dir),
            "--groupby",
            args.label_key,
            "--cluster-name",
            cluster_name,
            "--sample-key",
            args.sample_key,
            "--status-key",
            args.covariate_key,
            "--onset-key",
            args.batch_key,
            "--distance-out",
            str(dist_nc),
            "--figure-out",
            str(dist_fig),
        ]
    )

    if args.run_guided:
        run_cmd(
            [
                py,
                str(root / "scripts/day08_differential_expression.py"),
                "--input-h5ad",
                str(with_u_h5ad),
                "--model-dir",
                str(model_dir),
                "--sample-cov-key",
                args.covariate_key,
                "--target-level",
                args.target_level,
                "--label-key",
                args.label_key,
                "--de-out",
                str(root / "results/full_paper/ibd/de/de_results.nc"),
                "--effect-figure-out",
                str(root / "results/full_paper/ibd/figures/de_effect_embedding.png"),
                "--heatmap-out",
                str(root / "results/full_paper/ibd/figures/de_top_genes_heatmap.png"),
            ]
        )
        run_cmd(
            [
                py,
                str(root / "scripts/day09_differential_abundance.py"),
                "--input-h5ad",
                str(with_u_h5ad),
                "--model-dir",
                str(model_dir),
                "--sample-cov-key",
                args.covariate_key,
                "--target-level",
                args.target_level,
                "--reference-level",
                "Healthy",
                "--label-key",
                args.label_key,
                "--da-out",
                str(root / "results/full_paper/ibd/da/da_results.nc"),
                "--figure-out",
                str(root / "results/full_paper/ibd/figures/da_effect_embedding.png"),
                "--output-h5ad",
                str(root / "data/processed/ibd_with_u_da.h5ad"),
            ]
        )
    else:
        print("Guided DE/DA skipped. Use --run-guided to include them.")

    print("IBD workflow complete.")
    print("Outputs root: results/full_paper/ibd")


if __name__ == "__main__":
    main()
