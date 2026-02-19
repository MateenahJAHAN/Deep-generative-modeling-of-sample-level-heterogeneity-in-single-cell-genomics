"""
Day 4: Data Preprocessing Pipeline
====================================
Preprocesses the tutorial dataset for MrVI training.

Usage:
    python scripts/day04_preprocess.py
"""

import scanpy as sc
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

# --- Settings ---
N_TOP_GENES = 1500
MIN_GENES = 100
MIN_COUNTS = 200
MIN_CELLS = 3
DATA_IN = "data/tutorial_dataset.h5ad"
DATA_OUT = "data/preprocessed_dataset.h5ad"

print("=" * 60)
print("MrVI Tutorial — Day 4: Preprocessing")
print("=" * 60)

# --- Load Data ---
print("\nStep 1: Loading data...")
adata = sc.read_h5ad(DATA_IN)
print(f"  Raw data: {adata.shape[0]} cells x {adata.shape[1]} genes")
print(f"  Samples: {adata.obs['sample'].nunique()}")
print(f"  Batches: {adata.obs['batch'].nunique()}")
print(f"  Cell types: {adata.obs['cell_type'].nunique()}")

# --- Quality Control ---
print("\nStep 2: Quality control...")
n_before = adata.shape[0]
sc.pp.filter_cells(adata, min_genes=MIN_GENES)
sc.pp.filter_cells(adata, min_counts=MIN_COUNTS)
sc.pp.filter_genes(adata, min_cells=MIN_CELLS)
print(f"  Removed {n_before - adata.shape[0]} cells")
print(f"  After QC: {adata.shape[0]} cells x {adata.shape[1]} genes")

# --- HVG Selection ---
print(f"\nStep 3: Selecting top {N_TOP_GENES} highly variable genes...")
try:
    sc.pp.highly_variable_genes(adata, n_top_genes=N_TOP_GENES, flavor='seurat_v3', subset=True)
except Exception:
    sc.pp.highly_variable_genes(adata, n_top_genes=N_TOP_GENES, subset=True)
print(f"  After HVG: {adata.shape[0]} cells x {adata.shape[1]} genes")

# --- Save Raw Counts ---
print("\nStep 4: Saving raw counts...")
adata.layers['counts'] = adata.X.copy()
print(f"  Raw counts saved to adata.layers['counts']")

# --- Normalize for Visualization ---
print("\nStep 5: Normalizing and log-transforming...")
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

# --- Dimensionality Reduction ---
print("\nStep 6: Running PCA...")
sc.tl.pca(adata, svd_solver='arpack', n_comps=min(50, adata.shape[1] - 1))

print("Building neighbor graph...")
sc.pp.neighbors(adata, n_neighbors=15, n_pcs=min(50, adata.shape[1] - 1))

print("Computing UMAP...")
sc.tl.umap(adata)

print("Running Leiden clustering...")
try:
    sc.tl.leiden(adata, resolution=0.5)
except Exception:
    print("  Leiden clustering skipped (install leidenalg: pip install leidenalg)")

# --- Save ---
os.makedirs(os.path.dirname(DATA_OUT), exist_ok=True)
adata.write(DATA_OUT)

print(f"\n{'=' * 60}")
print(f"Preprocessing complete!")
print(f"{'=' * 60}")
print(f"  Saved to: {DATA_OUT}")
print(f"  Shape: {adata.shape[0]} cells x {adata.shape[1]} genes")
print(f"  Layers: {list(adata.layers.keys())}")
print(f"  Obs columns: {list(adata.obs.columns)}")
print(f"\nReady for Day 7 (training)!")
