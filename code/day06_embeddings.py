"""
Day 6: Exploring MrVI Latent Representations
=============================================
Paper: Deep Generative Modeling of Sample-Level Heterogeneity 
       in Single-Cell Genomics (Nature Methods, 2024)
"""

import scvi
import scanpy as sc
import matplotlib.pyplot as plt
import numpy as np
import anndata
import os
import warnings
warnings.filterwarnings('ignore')

scvi.settings.seed = 42
os.makedirs('figures', exist_ok=True)

print("=" * 60)
print("Day 6: Exploring Latent Representations")
print("=" * 60)

# Load data and model
from scvi.external import MRVI

print("\nLoading data and model...")
adata = anndata.read_h5ad('data/heart_atlas_preprocessed.h5ad')
MRVI.setup_anndata(adata, sample_key='sample', batch_key='donor',
                   labels_key='cell_type', backend='torch')
model = MRVI.load('models/mrvi_heart_atlas', adata=adata)
print(f"  Loaded: {adata.n_obs} cells")

# Get embeddings
print("\nExtracting embeddings...")
u = model.get_latent_representation(give_z=False)
z = model.get_latent_representation(give_z=True)
adata.obsm['X_mrvi_u'] = u
adata.obsm['X_mrvi_z'] = z
print(f"  u shape: {u.shape}")
print(f"  z shape: {z.shape}")

# Compute UMAPs
print("\nComputing UMAPs...")
for emb_name, emb_key in [('u', 'X_mrvi_u'), ('z', 'X_mrvi_z')]:
    adata_tmp = adata.copy()
    sc.pp.neighbors(adata_tmp, use_rep=emb_key)
    sc.tl.umap(adata_tmp)
    adata.obsm[f'X_umap_{emb_name}'] = adata_tmp.obsm['X_umap'].copy()
    del adata_tmp
    print(f"  UMAP for {emb_name}: done")

# Figure: u vs z comparison
fig, axes = plt.subplots(2, 3, figsize=(22, 14))

adata.obsm['X_umap'] = adata.obsm['X_umap_u']
sc.pl.umap(adata, color='cell_type', ax=axes[0,0], show=False,
           title='u: Cell Types', frameon=False)
sc.pl.umap(adata, color='donor', ax=axes[0,1], show=False,
           title='u: Donors', frameon=False)
sc.pl.umap(adata, color='gender', ax=axes[0,2], show=False,
           title='u: Gender', frameon=False)

adata.obsm['X_umap'] = adata.obsm['X_umap_z']
sc.pl.umap(adata, color='cell_type', ax=axes[1,0], show=False,
           title='z: Cell Types', frameon=False)
sc.pl.umap(adata, color='donor', ax=axes[1,1], show=False,
           title='z: Donors', frameon=False)
sc.pl.umap(adata, color='gender', ax=axes[1,2], show=False,
           title='z: Gender', frameon=False)

axes[0,0].set_ylabel('Cell Embedding (u)', fontsize=14, fontweight='bold')
axes[1,0].set_ylabel('Sample-Aware (z)', fontsize=14, fontweight='bold')
plt.suptitle('MrVI: Cell-Level (u) vs Sample-Aware (z) Embeddings', fontsize=16, y=1.01)
plt.tight_layout()
plt.savefig('figures/day06_u_vs_z_embeddings.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nSaved figures/day06_u_vs_z_embeddings.png")

# Cardiomyocyte zoom
cm_mask = adata.obs['cell_type'] == 'Ventricular_Cardiomyocyte'
adata_cm = adata[cm_mask].copy()
adata_cm.obsm['X_umap'] = adata.obsm['X_umap_z'][cm_mask]

fig, axes = plt.subplots(1, 4, figsize=(24, 5))
sc.pl.umap(adata_cm, color='donor', ax=axes[0], show=False, title='Donor', frameon=False)
sc.pl.umap(adata_cm, color='gender', ax=axes[1], show=False, title='Gender', frameon=False)
sc.pl.umap(adata_cm, color='age_group', ax=axes[2], show=False, title='Age', frameon=False)
sc.pl.umap(adata_cm, color='region', ax=axes[3], show=False, title='Region', frameon=False)
plt.suptitle('Ventricular Cardiomyocytes (z embedding)', fontsize=14)
plt.tight_layout()
plt.savefig('figures/day06_cardiomyocyte_zoom.png', dpi=150, bbox_inches='tight')
plt.close()
del adata_cm
print("Saved figures/day06_cardiomyocyte_zoom.png")

# Silhouette scores
from sklearn.metrics import silhouette_score
sub = np.random.choice(len(adata), min(5000, len(adata)), replace=False)
for name, key in [('u', 'X_mrvi_u'), ('z', 'X_mrvi_z')]:
    ct_sil = silhouette_score(adata.obsm[key][sub], adata.obs['cell_type'].values[sub])
    batch_sil = silhouette_score(adata.obsm[key][sub], adata.obs['donor'].values[sub])
    print(f"\n  {name}: cell_type silhouette={ct_sil:.3f}, batch silhouette={batch_sil:.3f}")

# Save
adata.write('data/heart_atlas_with_embeddings.h5ad')
print("\nSaved data/heart_atlas_with_embeddings.h5ad")
print("Day 6 complete!")
