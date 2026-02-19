#!/usr/bin/env python3
"""
Day 1: Environment check and folder setup for the MrVI tutorial.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path


REQUIRED_DIRS = [
    "data/raw",
    "data/processed",
    "results/model",
    "results/figures",
    "results/de",
    "results/da",
    "results/distances",
    "results/report",
]

PACKAGE_NAMES = [
    "anndata",
    "matplotlib",
    "numpy",
    "pandas",
    "scanpy",
    "scvi-tools",
    "scipy",
    "seaborn",
    "xarray",
]


def get_package_version(package_name: str) -> str:
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return "NOT INSTALLED"


def detect_gpu() -> dict:
    details = {
        "torch_gpu_available": False,
        "torch_cuda_version": "N/A",
        "jax_gpu_devices": 0,
    }

    try:
        import torch  # type: ignore

        details["torch_gpu_available"] = bool(torch.cuda.is_available())
        details["torch_cuda_version"] = str(torch.version.cuda)
    except Exception:
        pass

    try:
        import jax  # type: ignore

        gpu_devices = [d for d in jax.devices() if d.platform == "gpu"]
        details["jax_gpu_devices"] = len(gpu_devices)
    except Exception:
        pass

    return details


def main() -> None:
    parser = argparse.ArgumentParser(description="Day 1 environment setup/check")
    parser.add_argument(
        "--project-root",
        default=".",
        help="Project root where data/ and results/ should exist.",
    )
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    for rel_dir in REQUIRED_DIRS:
        (root / rel_dir).mkdir(parents=True, exist_ok=True)

    package_versions = {name: get_package_version(name) for name in PACKAGE_NAMES}
    gpu_details = detect_gpu()

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "package_versions": package_versions,
        "gpu_details": gpu_details,
    }

    report_json = root / "results" / "report" / "day1_environment_report.json"
    report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    report_txt = root / "results" / "report" / "day1_environment_report.txt"
    with report_txt.open("w", encoding="utf-8") as f:
        f.write("Day 1 Environment Report\n")
        f.write("========================\n\n")
        f.write(f"Project root: {root}\n")
        f.write(f"Python: {sys.version.splitlines()[0]}\n")
        f.write(f"Platform: {platform.platform()}\n\n")
        f.write("Packages\n")
        f.write("--------\n")
        for name, version in package_versions.items():
            f.write(f"- {name}: {version}\n")
        f.write("\nGPU details\n")
        f.write("-----------\n")
        for key, value in gpu_details.items():
            f.write(f"- {key}: {value}\n")

    print("Day 1 complete.")
    print(f"Created folders under: {root}")
    print(f"Saved report: {report_txt}")


if __name__ == "__main__":
    main()
