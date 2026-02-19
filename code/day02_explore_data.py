"""
Day 2: Exploring the Heart Cell Atlas Dataset
==============================================
Paper: Deep Generative Modeling of Sample-Level Heterogeneity 
       in Single-Cell Genomics (Nature Methods, 2024)
"""

import scvi
import scanpy as sc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
import warnings
warnings.filterwarnings('ignore')

scvi.settings.seed = 42
os.makedirs('figures', exist_ok=True)
os.makedirs('data', exist_ok=True)

print("=" * 60)
print("Day 2: Exploring the Heart Cell Atlas")
print("=" * 60)

# Load dataset
adata = scvi.data.heart_cell_atlas_subsampled()
print(f"\nDataset: {adata.n_obs} cells × {adata.n_vars} genes")
print(f"\nMetadata columns: {list(adata.obs.columns)}")

# Cell types
print("\n--- Cell Types ---")
ct_counts = adata.obs['cell_type'].value_counts()
for ct, count in ct_counts.items():
    pct = count / len(adata) * 100
    bar = "█" * int(pct / 2)
    print(f"  {ct:30s} {count:5d} ({pct:5.1f}%) {bar}")

# Donors
print("\n--- Donors ---")
donor_info = adata.obs.groupby('donor').agg({
    'gender': 'first', 'age_group': 'first', 'cell_type': 'count'
}).rename(columns={'cell_type': 'n_cells'}).sort_values('n_cells', ascending=False)
print(donor_info.to_string())

# Samples
print(f"\nTotal unique samples: {adata.obs['sample'].nunique()}")
print(f"(Each sample = donor × heart region)")

# Data sparsity
print("\n--- Data Sparsity ---")
if hasattr(adata.X, 'toarray'):
    X_sub = adata.X[:500].toarray()
else:
    X_sub = adata.X[:500]
pct_zero = (X_sub == 0).sum() / X_sub.size * 100
print(f"  % zeros (first 500 cells): {pct_zero:.1f}%")
print(f"  (This is normal for single-cell data!)")

# Create overview figure
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

ct_counts.plot.barh(ax=axes[0], color='steelblue')
axes[0].set_xlabel('Number of cells')
axes[0].set_title('Cell Types')
axes[0].invert_yaxis()

donor_counts = adata.obs['donor'].value_counts()
colors = ['salmon' if adata.obs[adata.obs['donor']==d]['gender'].iloc[0]=='Female' else 'steelblue'
          for d in donor_counts.index]
donor_counts.plot.barh(ax=axes[1], color=colors)
axes[1].set_xlabel('Number of cells')
axes[1].set_title('Donors (Blue=Male, Red=Female)')
axes[1].invert_yaxis()

region_counts = adata.obs['region'].value_counts()
region_counts.plot.barh(ax=axes[2], color='mediumseagreen')
axes[2].set_xlabel('Number of cells')
axes[2].set_title('Heart Regions')
axes[2].invert_yaxis()

plt.tight_layout()
plt.savefig('figures/day02_data_overview.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nSaved figures/day02_data_overview.png")
print("\nDay 2 complete!")
