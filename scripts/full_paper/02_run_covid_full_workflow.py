#!/usr/bin/env python3
"""
Phase 2 - full COVID cohort workflow (Haniffa).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def repo_root() -> Path:
    here = Path(__file__).resolve()
    return here.parents[2]


def run_cmd(cmd: list[str]) -> None:
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full COVID MrVI workflow")
    parser.add_argument(
        "--input-h5ad",
        default="data/raw/haniffa21.processed.h5ad",
        help="Path to full Haniffa COVID h5ad.",
    )
    parser.add_argument("--sample-key", default="patient_id")
    parser.add_argument("--batch-key", default="Site")
    parser.add_argument("--label-key", default="initial_clustering")
    parser.add_argument("--status-key", default="Status")
    parser.add_argument("--onset-key", default="Days_from_onset")
    parser.add_argument("--target-level", default="Covid")
    parser.add_argument("--max-epochs", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--n-top-genes", type=int, default=10000)
    args = parser.parse_args()

    root = repo_root()
    py = sys.executable
    input_h5ad = (root / args.input_h5ad).resolve()
    if not input_h5ad.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {input_h5ad}\n"
            "Download with: python scripts/full_paper/01_download_phase2_data.py --download-covid-full"
        )

    processed_h5ad = root / "data/processed/covid_full_haniffa_hvg.h5ad"
    with_u_h5ad = root / "data/processed/covid_full_haniffa_with_u.h5ad"
    report_dir = root / "results/full_paper/covid/report"
    model_dir = root / "results/full_paper/covid/model/mrvi_model"
    fig_dir = root / "results/full_paper/covid/figures"
    dist_nc = root / "results/full_paper/covid/distances/local_sample_distances.nc"
    dist_fig = root / "results/full_paper/covid/figures/cd16_sample_distance_heatmap.png"
    de_nc = root / "results/full_paper/covid/de/de_results.nc"
    de_fig = root / "results/full_paper/covid/figures/de_effect_embedding.png"
    de_heatmap = root / "results/full_paper/covid/figures/de_top_genes_heatmap.png"
    da_nc = root / "results/full_paper/covid/da/da_results.nc"
    da_fig = root / "results/full_paper/covid/figures/da_effect_embedding.png"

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
            args.status_key,
            "--figure-dir",
            str(fig_dir),
        ]
    )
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
            "CD16",
            "--sample-key",
            args.sample_key,
            "--status-key",
            args.status_key,
            "--onset-key",
            args.onset_key,
            "--distance-out",
            str(dist_nc),
            "--figure-out",
            str(dist_fig),
        ]
    )
    run_cmd(
        [
            py,
            str(root / "scripts/day08_differential_expression.py"),
            "--input-h5ad",
            str(with_u_h5ad),
            "--model-dir",
            str(model_dir),
            "--sample-cov-key",
            args.status_key,
            "--target-level",
            args.target_level,
            "--label-key",
            args.label_key,
            "--de-out",
            str(de_nc),
            "--effect-figure-out",
            str(de_fig),
            "--heatmap-out",
            str(de_heatmap),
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
            args.status_key,
            "--target-level",
            args.target_level,
            "--reference-level",
            "Healthy",
            "--label-key",
            args.label_key,
            "--da-out",
            str(da_nc),
            "--figure-out",
            str(da_fig),
            "--output-h5ad",
            str(root / "data/processed/covid_full_haniffa_with_u_da.h5ad"),
        ]
    )

    print("COVID full workflow complete.")
    print("Outputs root: results/full_paper/covid")


if __name__ == "__main__":
    main()
