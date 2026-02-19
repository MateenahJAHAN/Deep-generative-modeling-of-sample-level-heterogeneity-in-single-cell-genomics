"""
Day 8: Extract & Visualize MrVI Results
=========================================
Extracts latent representations and creates visualizations.

Usage:
    python scripts/day08_visualize.py
"""

import scanpy as sc
import scvi
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import silhouette_score, pairwise_distances
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, dendrogram
import os
import warnings
warnings.filterwarnings('ignore')

MODEL_DIR = "models/mrvi_trained"
os.makedirs('figures', exist_ok=True)

print("=" * 60)
print("MrVI Tutorial — Day 8: Visualization")
print("=" * 60)

# --- Load Model ---
print("\nLoading trained model...")
model = scvi.external.MRVI.load(MODEL_DIR)
adata = model.adata
print(f"  Loaded: {adata.shape[0]} cells, {adata.shape[1]} genes")

# --- Extract Latent Spaces ---
print("\nExtracting u representation (sample-unaware)...")
adata.obsm["X_mrvi_u"] = model.get_latent_representation(give_z=False)
print(f"  u shape: {adata.obsm['X_mrvi_u'].shape}")

print("Extracting z representation (sample-aware)...")
adata.obsm["X_mrvi_z"] = model.get_latent_representation(give_z=True)
print(f"  z shape: {adata.obsm['X_mrvi_z'].shape}")

# --- UMAP from u ---
print("\nComputing UMAP from u space...")
sc.pp.neighbors(adata, use_rep="X_mrvi_u", key_added="mrvi_u")
sc.tl.umap(adata, neighbors_key="mrvi_u")
adata.obsm["X_umap_u"] = adata.obsm["X_umap"].copy()

# --- UMAP from z ---
print("Computing UMAP from z space...")
sc.pp.neighbors(adata, use_rep="X_mrvi_z", key_added="mrvi_z")
sc.tl.umap(adata, neighbors_key="mrvi_z")
adata.obsm["X_umap_z"] = adata.obsm["X_umap"].copy()

# --- Plot u vs z comparison ---
print("\nCreating comparison plots...")
fig, axes = plt.subplots(2, 3, figsize=(20, 12))

adata.obsm["X_umap"] = adata.obsm["X_umap_u"]
sc.pl.umap(adata, color='cell_type', ax=axes[0, 0], show=False, title='u: Cell Types')
sc.pl.umap(adata, color='sample', ax=axes[0, 1], show=False, title='u: Samples', legend_loc='none')
sc.pl.umap(adata, color='batch', ax=axes[0, 2], show=False, title='u: Batch')

adata.obsm["X_umap"] = adata.obsm["X_umap_z"]
sc.pl.umap(adata, color='cell_type', ax=axes[1, 0], show=False, title='z: Cell Types')
sc.pl.umap(adata, color='sample', ax=axes[1, 1], show=False, title='z: Samples', legend_loc='none')
sc.pl.umap(adata, color='batch', ax=axes[1, 2], show=False, title='z: Batch')

axes[0, 0].set_ylabel('u (sample-unaware)', fontsize=14, fontweight='bold')
axes[1, 0].set_ylabel('z (sample-aware)', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('figures/u_vs_z_comparison.png', dpi=150, bbox_inches='tight')
print("  Saved: figures/u_vs_z_comparison.png")

# --- Integration Metrics ---
print("\nComputing integration metrics...")
n_sub = min(5000, adata.shape[0])
idx = np.random.RandomState(42).choice(adata.shape[0], n_sub, replace=False)

u_sub = adata.obsm["X_mrvi_u"][idx]
z_sub = adata.obsm["X_mrvi_z"][idx]
ct_sub = adata.obs['cell_type'].values[idx]
batch_sub = adata.obs['batch'].values[idx]

u_ct_sil = silhouette_score(u_sub, ct_sub)
u_batch_sil = silhouette_score(u_sub, batch_sub)
z_ct_sil = silhouette_score(z_sub, ct_sub)
z_batch_sil = silhouette_score(z_sub, batch_sub)

print(f"\n  {'Metric':<35} {'u space':<12} {'z space':<12}")
print(f"  {'-'*55}")
print(f"  {'Cell type separation':<35} {u_ct_sil:<12.3f} {z_ct_sil:<12.3f}")
print(f"  {'Batch mixing (lower=better)':<35} {u_batch_sil:<12.3f} {z_batch_sil:<12.3f}")

# --- Sample Distance Heatmap ---
print("\nComputing sample distances from z space...")
sample_names = sorted(adata.obs['sample'].unique())
cell_types = sorted(adata.obs['cell_type'].unique())

sample_z = {}
for s in sample_names:
    mask = adata.obs['sample'] == s
    sample_z[s] = adata.obsm['X_mrvi_z'][mask].mean(axis=0)

z_matrix = np.array([sample_z[s] for s in sample_names])
dists = pairwise_distances(z_matrix, metric='euclidean')

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(pd.DataFrame(dists, index=sample_names, columns=sample_names),
            cmap='viridis_r', ax=ax, square=True)
ax.set_title('Global Sample-Sample Distances (from z)')
plt.tight_layout()
plt.savefig('figures/sample_distances_heatmap.png', dpi=150, bbox_inches='tight')
print("  Saved: figures/sample_distances_heatmap.png")

# --- Cell-Type-Specific Distances ---
print("\nComputing cell-type-specific sample distances...")
n_ct = len(cell_types)
fig, axes = plt.subplots(1, n_ct, figsize=(6 * n_ct, 5))
if n_ct == 1:
    axes = [axes]

for idx_ct, ct in enumerate(cell_types):
    mask = adata.obs['cell_type'] == ct
    ct_z = adata.obsm['X_mrvi_z'][mask]
    ct_samples = adata.obs['sample'][mask]

    s_z = {}
    for s in sample_names:
        s_mask = ct_samples == s
        if s_mask.sum() > 0:
            s_z[s] = ct_z[s_mask].mean(axis=0)

    present = [s for s in sample_names if s in s_z]
    if len(present) < 2:
        continue

    z_mat = np.array([s_z[s] for s in present])
    d = pairwise_distances(z_mat, metric='euclidean')

    ax = axes[idx_ct]
    sns.heatmap(pd.DataFrame(d, index=present, columns=present),
                cmap='YlOrRd', ax=ax, square=True, cbar_kws={'shrink': 0.8})
    ax.set_title(f'{ct}', fontsize=14, fontweight='bold')

plt.suptitle('Cell-Type-Specific Sample Distances', fontsize=16, y=1.02)
plt.tight_layout()
plt.savefig('figures/celltype_specific_distances.png', dpi=150, bbox_inches='tight')
print("  Saved: figures/celltype_specific_distances.png")

# --- Dendrograms ---
print("\nCreating sample dendrograms by cell type...")
fig, axes = plt.subplots(1, n_ct, figsize=(5 * n_ct, 5))
if n_ct == 1:
    axes = [axes]

for idx_ct, ct in enumerate(cell_types):
    mask = adata.obs['cell_type'] == ct
    ct_z = adata.obsm['X_mrvi_z'][mask]
    ct_samples = adata.obs['sample'][mask]

    s_z = {}
    for s in sorted(adata.obs['sample'].unique()):
        s_mask = ct_samples == s
        if s_mask.sum() > 0:
            s_z[s] = ct_z[s_mask].mean(axis=0)

    if len(s_z) < 3:
        continue

    z_mat = np.array(list(s_z.values()))
    d = pairwise_distances(z_mat, metric='euclidean')
    condensed = squareform(d)
    condensed = np.maximum(condensed, 0)
    Z = linkage(condensed, method='ward')

    ax = axes[idx_ct]
    dendrogram(Z, labels=list(s_z.keys()), ax=ax, leaf_rotation=90)
    ax.set_title(f'{ct}', fontweight='bold')
    ax.set_ylabel('Distance')

plt.suptitle('Hierarchical Clustering of Samples by Cell Type', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/sample_dendrograms.png', dpi=150, bbox_inches='tight')
print("  Saved: figures/sample_dendrograms.png")

# --- Save Updated AnnData ---
adata.write("data/mrvi_results.h5ad")
print("\nSaved results to: data/mrvi_results.h5ad")

print(f"\n{'=' * 60}")
print("Visualization complete! Ready for Day 9 (analysis).")
print(f"{'=' * 60}")
