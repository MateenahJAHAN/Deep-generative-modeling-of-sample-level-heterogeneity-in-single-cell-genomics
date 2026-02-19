"""
Day 3: Preprocessing the Data for MrVI
=======================================
Paper: Deep Generative Modeling of Sample-Level Heterogeneity 
       in Single-Cell Genomics (Nature Methods, 2024)
"""

import scvi
import scanpy as sc
import matplotlib.pyplot as plt
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

scvi.settings.seed = 42
os.makedirs('figures', exist_ok=True)
os.makedirs('data', exist_ok=True)

print("=" * 60)
print("Day 3: Preprocessing for MrVI")
print("=" * 60)

# Load
adata = scvi.data.heart_cell_atlas_subsampled()
print(f"\nRaw: {adata.n_obs} cells × {adata.n_vars} genes")

# Filter genes expressed in fewer than 10 cells
sc.pp.filter_genes(adata, min_cells=10)
print(f"After gene filter: {adata.n_obs} cells × {adata.n_vars} genes")

# Save raw counts
adata.layers["counts"] = adata.X.copy()

# Normalize and log-transform (temporarily, just for HVG selection)
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

# Find 2000 highly variable genes (batch-aware)
sc.pp.highly_variable_genes(adata, n_top_genes=2000, batch_key='donor')
print(f"Highly variable genes: {adata.var['highly_variable'].sum()}")

# Subset to HVGs and restore raw counts
adata = adata[:, adata.var['highly_variable']].copy()
adata.X = adata.layers["counts"].copy()
del adata.layers["counts"]
print(f"Final: {adata.n_obs} cells × {adata.n_vars} genes (raw counts)")

# Verify raw counts
if hasattr(adata.X, 'data'):
    is_counts = np.allclose(adata.X.data, adata.X.data.astype(int))
else:
    is_counts = np.allclose(adata.X, adata.X.astype(int))
print(f"Data contains integer counts: {is_counts}")

# Baseline UMAP (before MrVI)
print("\nComputing baseline UMAP...")
adata_viz = adata.copy()
sc.pp.normalize_total(adata_viz, target_sum=1e4)
sc.pp.log1p(adata_viz)
sc.tl.pca(adata_viz, n_comps=50)
sc.pp.neighbors(adata_viz, n_pcs=30)
sc.tl.umap(adata_viz)

fig, axes = plt.subplots(1, 3, figsize=(20, 6))
sc.pl.umap(adata_viz, color='cell_type', ax=axes[0], show=False,
           title='Cell Types (PCA baseline)', frameon=False)
sc.pl.umap(adata_viz, color='donor', ax=axes[1], show=False,
           title='Donors (PCA baseline)', frameon=False)
sc.pl.umap(adata_viz, color='gender', ax=axes[2], show=False,
           title='Gender (PCA baseline)', frameon=False)
plt.tight_layout()
plt.savefig('figures/day03_baseline_umap.png', dpi=150, bbox_inches='tight')
plt.close()
del adata_viz
print("Saved figures/day03_baseline_umap.png")

# Save preprocessed data
adata.write('data/heart_atlas_preprocessed.h5ad')
print(f"Saved data/heart_atlas_preprocessed.h5ad")
print(f"\nPreprocessing complete!")
print(f"  {adata.n_obs} cells × {adata.n_vars} genes")
print(f"  {adata.obs['sample'].nunique()} samples from {adata.obs['donor'].nunique()} donors")
