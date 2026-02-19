"""
Day 7: Computing Local Sample Distances
========================================
Paper: Deep Generative Modeling of Sample-Level Heterogeneity 
       in Single-Cell Genomics (Nature Methods, 2024)
"""

import scvi
import scanpy as sc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import anndata
import os
import warnings
warnings.filterwarnings('ignore')

scvi.settings.seed = 42
os.makedirs('figures', exist_ok=True)

print("=" * 60)
print("Day 7: Local Sample Distances")
print("=" * 60)

# Load data and model
from scvi.external import MRVI

print("\nLoading data and model...")
adata = anndata.read_h5ad('data/heart_atlas_preprocessed.h5ad')
MRVI.setup_anndata(adata, sample_key='sample', batch_key='donor',
                   labels_key='cell_type', backend='torch')
model = MRVI.load('models/mrvi_heart_atlas', adata=adata)

# Compute sample distances per cell type
print("\nComputing sample distances (this may take a few minutes)...")
sample_distances = model.get_local_sample_distances(
    adata,
    groupby=['cell_type'],
    keep_cell=False,
    batch_size=256,
    normalize_distances=True,
)
print(f"  Result: {dict(sample_distances.dims)}")

# Extract distance data
dist_var = list(sample_distances.data_vars)[0]
dist_data = sample_distances[dist_var]

# Build donor-level distance matrices
sample_to_donor = adata.obs.groupby('sample')['donor'].first().to_dict()
donors = sorted(adata.obs['donor'].unique())
samples = dist_data.coords['sample_x'].values if 'sample_x' in dist_data.coords else []

def get_donor_distance_matrix(ct):
    """Average sample distances to donor level for a given cell type."""
    mat = np.zeros((len(donors), len(donors)))
    for i, d1 in enumerate(donors):
        for j, d2 in enumerate(donors):
            s1 = [s for s in samples if sample_to_donor.get(s) == d1]
            s2 = [s for s in samples if sample_to_donor.get(s) == d2]
            if s1 and s2:
                try:
                    if 'cell_type' in dist_data.dims:
                        vals = dist_data.sel(cell_type=ct, sample_x=s1, sample_y=s2).values
                    else:
                        vals = dist_data.sel(sample_x=s1, sample_y=s2).values
                    mat[i, j] = np.nanmean(vals)
                except:
                    pass
    return (mat + mat.T) / 2

# Heatmaps per cell type
cell_types = ['Ventricular_Cardiomyocyte', 'Endothelial', 'Fibroblast',
              'Myeloid', 'Lymphoid', 'Pericytes']

fig, axes = plt.subplots(2, 3, figsize=(24, 16))
for idx, ct in enumerate(cell_types):
    ax = axes[idx // 3, idx % 3]
    try:
        mat = get_donor_distance_matrix(ct)
        np.fill_diagonal(mat, 0)
        im = ax.imshow(mat, cmap='viridis', aspect='auto')
        ax.set_xticks(range(len(donors)))
        ax.set_xticklabels(donors, rotation=45, fontsize=8)
        ax.set_yticks(range(len(donors)))
        ax.set_yticklabels(donors, fontsize=8)
        plt.colorbar(im, ax=ax, shrink=0.8)
        ax.set_title(ct, fontsize=12, fontweight='bold')
    except Exception as e:
        ax.text(0.5, 0.5, str(e)[:50], transform=ax.transAxes, ha='center')

plt.suptitle('MrVI Local Sample Distances by Cell Type', fontsize=16)
plt.tight_layout()
plt.savefig('figures/day07_sample_distances_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved figures/day07_sample_distances_heatmap.png")

# Dendrogram for cardiomyocytes
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform

mat = get_donor_distance_matrix('Ventricular_Cardiomyocyte')
np.fill_diagonal(mat, 0)
condensed = squareform(mat)
Z = linkage(condensed, method='ward')

fig, ax = plt.subplots(1, 1, figsize=(12, 6))
donor_genders = {d: adata.obs[adata.obs['donor']==d]['gender'].iloc[0] for d in donors}
dendrogram(Z, labels=donors, ax=ax, leaf_rotation=45)
for lbl in ax.get_xticklabels():
    d = lbl.get_text()
    if d in donor_genders:
        lbl.set_color('steelblue' if donor_genders[d] == 'Male' else 'salmon')
        lbl.set_fontweight('bold')
        lbl.set_fontsize(11)
ax.set_ylabel('Distance')
ax.set_title('Donor Clustering (Cardiomyocytes)\nBlue=Male, Red=Female', fontsize=14)
plt.tight_layout()
plt.savefig('figures/day07_donor_dendrogram.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved figures/day07_donor_dendrogram.png")

# Cross-cell-type correlation
from itertools import combinations
print("\nCross-cell-type distance correlations:")
ct_mats = {ct: get_donor_distance_matrix(ct) for ct in cell_types}
mask = np.triu_indices(len(donors), k=1)
for ct1, ct2 in combinations(cell_types, 2):
    d1 = ct_mats[ct1][mask]
    d2 = ct_mats[ct2][mask]
    if d1.std() > 0 and d2.std() > 0:
        corr = np.corrcoef(d1, d2)[0, 1]
        print(f"  {ct1:30s} vs {ct2:30s}: r={corr:.3f}")

print("\nDay 7 complete!")
