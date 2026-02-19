#!/usr/bin/env python3
"""
Day 2: Download paper-related datasets for the tutorial.
"""

from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
from pathlib import Path


# Official links from the paper/tutorial ecosystem.
# We prefer ndownloader.figshare.com because figshare.com/ndownloader can return WAF
# challenge pages in some cloud environments.
HANIFFA_SUBSET_URL = "https://ndownloader.figshare.com/files/46017615"
HANIFFA_FULL_URL = (
    "https://covid19.cog.sanger.ac.uk/submissions/release1/haniffa21.processed.h5ad"
)
SCIPLEX_URL = "https://ndownloader.figshare.com/files/33979517"
PBMC_68K_PAGE_URL = (
    "https://support.10xgenomics.com/single-cell-gene-expression/datasets/1.1.0/"
    "fresh_68k_pbmc_donor_a?"
)
IBD_PAGE_URL = (
    "https://singlecell.broadinstitute.org/single_cell/study/SCP1884/"
    "human-cd-atlas-study-between-colon-and-terminal-ileum"
)


def human_size(size_bytes: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(size_bytes)
    unit_idx = 0
    while size >= 1024 and unit_idx < len(units) - 1:
        size /= 1024.0
        unit_idx += 1
    return f"{size:.2f} {units[unit_idx]}"


def download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        print(f"[skip] Already exists: {destination}")
        return
    if destination.exists() and destination.stat().st_size == 0:
        destination.unlink()

    print(f"[download] {url}")
    print(f"[save to]  {destination}")

    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request) as response, destination.open("wb") as out_file:
        total_size = int(response.headers.get("Content-Length", 0))
        downloaded = 0
        chunk_size = 1024 * 1024

        while True:
            chunk = response.read(chunk_size)
            if not chunk:
                break
            out_file.write(chunk)
            downloaded += len(chunk)
            if total_size > 0:
                pct = 100.0 * downloaded / total_size
                print(
                    f"\r  progress: {pct:6.2f}% "
                    f"({human_size(downloaded)} / {human_size(total_size)})",
                    end="",
                    flush=True,
                )
            else:
                print(
                    f"\r  downloaded: {human_size(downloaded)}",
                    end="",
                    flush=True,
                )
    print("\n[done]")
    if destination.stat().st_size == 0:
        destination.unlink(missing_ok=True)
        raise RuntimeError(
            "Downloaded file is empty. This can happen due temporary web challenge "
            "or blocked request. Please retry."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download MrVI paper datasets")
    parser.add_argument(
        "--data-dir",
        default="data/raw",
        help="Folder to store downloaded files.",
    )
    parser.add_argument(
        "--also-download-full-covid",
        action="store_true",
        help="Download full Haniffa COVID dataset (large).",
    )
    parser.add_argument(
        "--also-download-sciplex",
        action="store_true",
        help="Download sciplex dataset from paper data-availability section.",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)

    print("Paper data links (for transparency):")
    print(f"- Haniffa subset (official tutorial): {HANIFFA_SUBSET_URL}")
    print(f"- Full Haniffa COVID dataset:        {HANIFFA_FULL_URL}")
    print(f"- SCIPLEX dataset:                   {SCIPLEX_URL}")
    print(f"- Semi-synthetic source dataset page:{PBMC_68K_PAGE_URL}")
    print(f"- IBD dataset page:                  {IBD_PAGE_URL}")
    print()

    try:
        download_file(HANIFFA_SUBSET_URL, data_dir / "haniffa_tutorial_subset.h5ad")
        if args.also_download_full_covid:
            download_file(HANIFFA_FULL_URL, data_dir / "haniffa21.processed.h5ad")
        if args.also_download_sciplex:
            download_file(SCIPLEX_URL, data_dir / "sciplex_from_paper.h5ad")
    except urllib.error.HTTPError as exc:
        print(f"\n[error] HTTP error {exc.code} while downloading: {exc.url}", file=sys.stderr)
        raise
    except urllib.error.URLError as exc:
        print(f"\n[error] Network error while downloading: {exc.reason}", file=sys.stderr)
        raise

    print("\nDay 2 complete. Dataset download step finished.")


if __name__ == "__main__":
    main()
