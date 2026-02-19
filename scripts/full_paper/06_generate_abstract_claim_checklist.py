#!/usr/bin/env python3
"""
Generate abstract-claim checklist for full-paper tutorial outputs.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path


def exists(root: Path, rel: str) -> bool:
    return (root / rel).exists()


def status(flag: bool) -> str:
    return "DONE" if flag else "MISSING"


def main() -> None:
    parser = argparse.ArgumentParser(description="Create abstract claim checklist markdown")
    parser.add_argument("--project-root", default=".")
    parser.add_argument(
        "--output-md",
        default="results/full_paper/abstract_claim_checklist.md",
    )
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    out = Path(args.output_md).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    checks = [
        (
            "MrVI stratifies samples at single-cell resolution (COVID workflow)",
            [
                "results/full_paper/covid/distances/local_sample_distances.nc",
                "results/full_paper/covid/figures/cd16_sample_distance_heatmap.png",
            ],
        ),
        (
            "MrVI provides clinically relevant stratification for COVID (guided outputs)",
            [
                "results/full_paper/covid/de/de_results.nc",
                "results/full_paper/covid/da/da_results.nc",
                "results/full_paper/covid/figures/de_effect_embedding.png",
                "results/full_paper/covid/figures/da_effect_embedding.png",
            ],
        ),
        (
            "MrVI provides stratification workflow for IBD cohort",
            [
                "results/full_paper/ibd/distances/local_sample_distances.nc",
                "results/full_paper/ibd/figures/sample_distance_heatmap.png",
            ],
        ),
        (
            "MrVI de novo groups small molecules in perturbation data (SCIPLEX)",
            [
                "results/full_paper/sciplex/molecule_groups/sample_group_assignments.csv",
                "results/full_paper/sciplex/molecule_groups/molecule_group_heatmap.png",
            ],
        ),
        (
            "Cellular/molecular effect outputs available for perturbation analysis",
            [
                "results/full_paper/sciplex/distances/local_sample_distances.nc",
                "results/full_paper/sciplex/figures/sample_distance_heatmap.png",
            ],
        ),
    ]

    lines = []
    lines.append("# Abstract Claim Checklist")
    lines.append("")
    lines.append(f"- Generated at (UTC): {datetime.now(timezone.utc).isoformat()}")
    lines.append(f"- Project root: `{root}`")
    lines.append("")
    lines.append("| Claim | Status | Evidence files |")
    lines.append("|---|---|---|")

    completed = 0
    for claim, rel_paths in checks:
        flags = [exists(root, p) for p in rel_paths]
        ok = all(flags)
        if ok:
            completed += 1
        evidence = "<br>".join(
            [f"`{p}` ({status(f)})" for p, f in zip(rel_paths, flags)]
        )
        lines.append(f"| {claim} | **{status(ok)}** | {evidence} |")

    lines.append("")
    lines.append(f"## Progress: {completed}/{len(checks)} claims have required outputs present.")
    lines.append("")
    lines.append(
        "If a claim is marked MISSING, run the corresponding Phase 2 workflow script and regenerate this checklist."
    )

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
