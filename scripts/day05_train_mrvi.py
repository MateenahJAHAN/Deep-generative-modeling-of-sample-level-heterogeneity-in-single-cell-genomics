#!/usr/bin/env python3
"""
Day 5: Train MrVI on the processed Haniffa dataset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import scanpy as sc
import scvi


def get_mrvi_class():
    try:
        from scvi.external import MRVI  # type: ignore

        return MRVI
    except Exception:
        from scvi.external import MrVI  # type: ignore

        return MrVI


def save_history(model: object, history_dir: Path) -> None:
    history_dir.mkdir(parents=True, exist_ok=True)
    history = getattr(model, "history", None)
    if history is None:
        history = getattr(model, "history_", None)
    if history is None:
        return

    if hasattr(history, "items"):
        for key, value in history.items():
            if hasattr(value, "to_csv"):
                value.to_csv(history_dir / f"{key}.csv")
    elif hasattr(history, "to_csv"):
        history.to_csv(history_dir / "history.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MrVI model")
    parser.add_argument(
        "--input-h5ad",
        default="data/processed/haniffa_hvg_10k.h5ad",
        help="Input preprocessed h5ad path.",
    )
    parser.add_argument("--sample-key", default="patient_id")
    parser.add_argument("--batch-key", default="Site")
    parser.add_argument("--model-dir", default="results/model/mrvi_model")
    parser.add_argument("--max-epochs", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    scvi.settings.seed = args.seed
    MRVI = get_mrvi_class()

    adata = sc.read_h5ad(args.input_h5ad)
    if args.sample_key not in adata.obs.columns:
        raise KeyError(f"sample key '{args.sample_key}' not found in adata.obs")
    if args.batch_key and args.batch_key not in adata.obs.columns:
        raise KeyError(f"batch key '{args.batch_key}' not found in adata.obs")

    setup_kwargs = {"sample_key": args.sample_key}
    if args.batch_key:
        setup_kwargs["batch_key"] = args.batch_key
    MRVI.setup_anndata(adata, **setup_kwargs)

    model = MRVI(adata)
    model.train(max_epochs=args.max_epochs, batch_size=args.batch_size)

    model_dir = Path(args.model_dir).resolve()
    model_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        model.save(model_dir, overwrite=True, save_anndata=False)
    except TypeError:
        # Backward-compatible save signature.
        model.save(dir_path=model_dir, overwrite=True, save_anndata=False)

    save_history(model, model_dir / "history")

    metadata = {
        "input_h5ad": str(Path(args.input_h5ad).resolve()),
        "sample_key": args.sample_key,
        "batch_key": args.batch_key,
        "max_epochs": args.max_epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "model_dir": str(model_dir),
        "scvi_tools_version": scvi.__version__,
    }
    (model_dir / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("Day 5 complete.")
    print(f"Model saved at: {model_dir}")


if __name__ == "__main__":
    main()
