#!/usr/bin/env python3
"""
Day 10: Build a simple final reproducibility report.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


EXPECTED_FILES = [
    "data/raw/haniffa_tutorial_subset.h5ad",
    "data/processed/haniffa_hvg_10k.h5ad",
    "results/model/mrvi_model/training_metadata.json",
    "results/figures/day6_u_mde_initial_clustering.png",
    "results/figures/day6_u_mde_Status.png",
    "results/distances/day7_local_sample_distances.nc",
    "results/figures/day7_cd16_sample_distance_heatmap.png",
    "results/de/day8_de_results.nc",
    "results/figures/day8_de_effect_embedding.png",
    "results/figures/day8_de_top_genes_heatmap.png",
    "results/da/day9_da_results.nc",
    "results/figures/day9_da_effect_embedding.png",
]


def maybe_read_shape(h5ad_path: Path) -> tuple[int, int] | None:
    try:
        import anndata as ad  # type: ignore

        adata = ad.read_h5ad(h5ad_path)
        return int(adata.n_obs), int(adata.n_vars)
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Day 10 final summary report")
    parser.add_argument("--project-root", default=".")
    parser.add_argument(
        "--output-md",
        default="results/report/day10_final_summary.md",
        help="Output markdown report path.",
    )
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    output_md = Path(args.output_md).resolve()
    output_md.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    lines.append("# Day 10 Final Reproducibility Report")
    lines.append("")
    lines.append(f"- Generated at (UTC): {datetime.now(timezone.utc).isoformat()}")
    lines.append(f"- Project root: `{root}`")
    lines.append("")
    lines.append("## Checklist")
    lines.append("")

    missing = []
    for rel_path in EXPECTED_FILES:
        abs_path = root / rel_path
        if abs_path.exists():
            lines.append(f"- [x] `{rel_path}`")
        else:
            lines.append(f"- [ ] `{rel_path}`")
            missing.append(rel_path)

    lines.append("")
    lines.append("## Quick dataset summary")
    lines.append("")
    preprocessed = root / "data/processed/haniffa_hvg_10k.h5ad"
    shape = maybe_read_shape(preprocessed)
    if shape is None:
        lines.append("- Could not read `data/processed/haniffa_hvg_10k.h5ad` shape.")
    else:
        lines.append(f"- Preprocessed data shape: **{shape[0]} cells x {shape[1]} genes**")

    training_meta_path = root / "results/model/mrvi_model/training_metadata.json"
    if training_meta_path.exists():
        try:
            meta = json.loads(training_meta_path.read_text(encoding="utf-8"))
            lines.append("- MrVI training metadata:")
            lines.append(f"  - max_epochs: {meta.get('max_epochs', 'N/A')}")
            lines.append(f"  - batch_size: {meta.get('batch_size', 'N/A')}")
            lines.append(f"  - sample_key: {meta.get('sample_key', 'N/A')}")
            lines.append(f"  - batch_key: {meta.get('batch_key', 'N/A')}")
            lines.append(f"  - scvi-tools: {meta.get('scvi_tools_version', 'N/A')}")
        except Exception:
            lines.append("- Could not parse training metadata JSON.")
    else:
        lines.append("- Training metadata file not found.")

    lines.append("")
    lines.append("## Result interpretation (expected)")
    lines.append("")
    lines.append(
        "- The U-space embedding should group cells mainly by biology (cell states) instead of sample ID."
    )
    lines.append(
        "- The CD16 sample-distance heatmap should show meaningful sample structure (not random noise)."
    )
    lines.append(
        "- Differential expression and abundance maps should highlight cell-state-specific Covid effects."
    )
    lines.append("")

    if missing:
        lines.append("## Status")
        lines.append("")
        lines.append("Some files are still missing. Re-run the corresponding day scripts.")
    else:
        lines.append("## Status")
        lines.append("")
        lines.append("All expected tutorial outputs are present.")

    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] {output_md}")
    print("Day 10 complete.")


if __name__ == "__main__":
    main()
