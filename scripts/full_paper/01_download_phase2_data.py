#!/usr/bin/env python3
"""
Phase 2 - download datasets for full-paper reproduction tutorial.
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path


COVID_FULL_URL = "https://covid19.cog.sanger.ac.uk/submissions/release1/haniffa21.processed.h5ad"
SCIPLEX_URL = "https://ndownloader.figshare.com/files/33979517"
IBD_PAGE_URL = (
    "https://singlecell.broadinstitute.org/single_cell/study/SCP1884/"
    "human-cd-atlas-study-between-colon-and-terminal-ileum"
)


def human_size(size_bytes: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(size_bytes)
    idx = 0
    while size >= 1024 and idx < len(units) - 1:
        size /= 1024.0
        idx += 1
    return f"{size:.2f} {units[idx]}"


def download(url: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 0:
        print(f"[skip] {out_path} already exists")
        return

    if out_path.exists() and out_path.stat().st_size == 0:
        out_path.unlink()

    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    print(f"[download] {url}")
    print(f"[save to ] {out_path}")
    with urllib.request.urlopen(request) as response, out_path.open("wb") as f:
        total_size = int(response.headers.get("Content-Length", 0))
        downloaded = 0
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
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
                print(f"\r  downloaded: {human_size(downloaded)}", end="", flush=True)
    print("\n[done]")


def write_manual_instructions(path: Path) -> None:
    text = f"""# Manual Download Instructions (IBD)

The IBD dataset in the paper data-availability section is hosted at:
{IBD_PAGE_URL}

Place your downloaded file here after conversion/download:
- data/raw/ibd_scp1884.h5ad

Expected keys for tutorial defaults (can be changed in scripts):
- sample_key: biosample_id
- batch_key: Layer_Chem
- label_key: Celltype
- covariate key candidate: Type
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"[wrote] {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Phase 2 datasets")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument(
        "--download-covid-full",
        action="store_true",
        help="Download full Haniffa COVID dataset.",
    )
    parser.add_argument(
        "--download-sciplex",
        action="store_true",
        help="Download SCIPLEX h5ad from paper data-availability link.",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)

    print("Phase 2 dataset sources:")
    print(f"- COVID full: {COVID_FULL_URL}")
    print(f"- SCIPLEX:    {SCIPLEX_URL}")
    print(f"- IBD page:   {IBD_PAGE_URL}")

    if args.download_covid_full:
        download(COVID_FULL_URL, data_dir / "haniffa21.processed.h5ad")
    if args.download_sciplex:
        download(SCIPLEX_URL, data_dir / "sciplex_from_paper.h5ad")

    write_manual_instructions(data_dir / "IBD_manual_download_instructions.md")
    print("Phase 2 data step complete.")


if __name__ == "__main__":
    main()
