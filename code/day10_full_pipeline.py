"""
Day 10: Complete MrVI Pipeline - Heart Cell Atlas Analysis
==========================================================
Reproducing: "Deep Generative Modeling of Sample-Level
              Heterogeneity in Single-Cell Genomics"
              (Nature Methods, 2024)

This single script runs the ENTIRE pipeline from data loading
to final figures. Run this to reproduce all results.

Usage: python3 day10_full_pipeline.py
Estimated time: ~20-40 min on CPU, ~5-10 min on GPU
"""

import scvi
import scanpy as sc
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import pandas as pd
import anndata
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score
import os
import warnings
warnings.filterwarnings('ignore')

scvi.settings.seed = 42
os.makedirs('figures', exist_ok=True)
os.makedirs('data', exist_ok=True)
os.makedirs('models', exist_ok=True)

print("=" * 70)
print("  MrVI Complete Pipeline: Heart Cell Atlas Analysis")
print("  Paper: Deep Generative Modeling of Sample-Level Heterogeneity")
print("         in Single-Cell Genomics (Nature Methods, 2024)")
print("=" * 70)

# ═══════════════════════════════════════════════════════════
# PHASE 1: DATA LOADING AND PREPROCESSING
# ═══════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print("  PHASE 1: DATA LOADING AND PREPROCESSING")
print("═" * 70)

adata = scvi.data.heart_cell_atlas_subsampled()
print(f"\n  Raw: {adata.n_obs} cells × {adata.n_vars} genes")
print(f"  Donors: {adata.obs['donor'].nunique()}, Samples: {adata.obs['sample'].nunique()}")
print(f"  Cell types: {adata.obs['cell_type'].nunique()}")

sc.pp.filter_genes(adata, min_cells=10)
adata.layers["counts"] = adata.X.copy()
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000, batch_key='donor')
adata = adata[:, adata.var['highly_variable']].copy()
adata.X = adata.layers["counts"].copy()
del adata.layers["counts"]

print(f"  Preprocessed: {adata.n_obs} cells × {adata.n_vars} genes (raw counts)")

# ═══════════════════════════════════════════════════════════
# PHASE 2: MODEL SETUP AND TRAINING
# ═══════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print("  PHASE 2: MODEL SETUP AND TRAINING")
print("═" * 70)

from scvi.external import MRVI

MRVI.setup_anndata(
    adata,
    sample_key="sample",
    batch_key="donor",
    labels_key="cell_type",
    backend="torch",
)

model = MRVI(adata)
print("  Training MrVI...")
model.train(
    max_epochs=100,
    batch_size=256,
    early_stopping=True,
    train_size=0.9,
)
epochs = len(model.history['train_loss_epoch'])
print(f"  Done! Epochs: {epochs}")
model.save("models/mrvi_heart_atlas_final", overwrite=True)

# ═══════════════════════════════════════════════════════════
# PHASE 3: EXTRACT EMBEDDINGS
# ═══════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print("  PHASE 3: EXTRACT EMBEDDINGS")
print("═" * 70)

u = model.get_latent_representation(give_z=False)
z = model.get_latent_representation(give_z=True)
adata.obsm['X_mrvi_u'] = u
adata.obsm['X_mrvi_z'] = z
print(f"  u: {u.shape}, z: {z.shape}")

for emb_name, emb_key in [('u', 'X_mrvi_u'), ('z', 'X_mrvi_z')]:
    tmp = adata.copy()
    sc.pp.neighbors(tmp, use_rep=emb_key)
    sc.tl.umap(tmp)
    adata.obsm[f'X_umap_{emb_name}'] = tmp.obsm['X_umap'].copy()
    del tmp
print("  UMAPs computed")

# ═══════════════════════════════════════════════════════════
# PHASE 4: QUALITY METRICS
# ═══════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print("  PHASE 4: QUALITY METRICS")
print("═" * 70)

elbo = model.get_elbo(adata)
sub = np.random.choice(len(adata), min(5000, len(adata)), replace=False)
ct_sil = silhouette_score(u[sub], adata.obs['cell_type'].values[sub])
batch_sil = silhouette_score(u[sub], adata.obs['donor'].values[sub])
print(f"  ELBO: {elbo:.2f}")
print(f"  Cell type silhouette (u): {ct_sil:.3f}")
print(f"  Batch silhouette (u): {batch_sil:.3f}")

# ═══════════════════════════════════════════════════════════
# PHASE 5: SAMPLE DISTANCES
# ═══════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print("  PHASE 5: SAMPLE DISTANCES")
print("═" * 70)

sample_distances = model.get_local_sample_distances(
    adata, groupby=['cell_type'], keep_cell=False,
    batch_size=256, normalize_distances=True,
)
print(f"  Computed: {dict(sample_distances.dims)}")

# ═══════════════════════════════════════════════════════════
# PHASE 6: NORMALIZED EXPRESSION
# ═══════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print("  PHASE 6: NORMALIZED EXPRESSION")
print("═" * 70)

norm_expr = model.get_normalized_expression(adata, return_mean=True)
adata.layers['mrvi_normalized'] = norm_expr
print(f"  Shape: {norm_expr.shape}")

# ═══════════════════════════════════════════════════════════
# PHASE 7: DIFFERENTIAL EXPRESSION
# ═══════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print("  PHASE 7: DIFFERENTIAL EXPRESSION")
print("═" * 70)

de_results = model.differential_expression(
    adata, sample_cov_keys=["gender"],
    batch_size=128, store_lfc=True, delta=0.3, mc_samples=50,
)
print(f"  DE variables: {list(de_results.data_vars)}")

# ═══════════════════════════════════════════════════════════
# PHASE 8: DIFFERENTIAL ABUNDANCE
# ═══════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print("  PHASE 8: DIFFERENTIAL ABUNDANCE")
print("═" * 70)

da_results = model.differential_abundance(
    adata, sample_cov_keys=["gender"], batch_size=128,
)
print(f"  DA variables: {list(da_results.data_vars)}")

# ═══════════════════════════════════════════════════════════
# PHASE 9: ALL FIGURES
# ═══════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print("  PHASE 9: CREATING FIGURES")
print("═" * 70)

# Fig 1: Training curves
fig, ax = plt.subplots(figsize=(10, 6))
train_loss = model.history['train_loss_epoch']['train_loss_epoch'].values
val_loss = model.history['validation_loss']['validation_loss'].values
ax.plot(range(1, len(train_loss)+1), train_loss, 'b-', label='Training', linewidth=2)
ax.plot(range(1, len(val_loss)+1), val_loss, 'r-', label='Validation', linewidth=2)
ax.set_xlabel('Epoch', fontsize=13); ax.set_ylabel('Loss', fontsize=13)
ax.set_title('MrVI Training', fontsize=15); ax.legend(fontsize=12); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('figures/fig1_training.png', dpi=200, bbox_inches='tight'); plt.close()
print("  fig1_training.png")

# Fig 2: UMAP embeddings
fig, axes = plt.subplots(2, 3, figsize=(22, 14))
adata.obsm['X_umap'] = adata.obsm['X_umap_u']
sc.pl.umap(adata, color='cell_type', ax=axes[0,0], show=False, title='u: Cell Types', frameon=False)
sc.pl.umap(adata, color='donor', ax=axes[0,1], show=False, title='u: Donors', frameon=False)
sc.pl.umap(adata, color='gender', ax=axes[0,2], show=False, title='u: Gender', frameon=False)
adata.obsm['X_umap'] = adata.obsm['X_umap_z']
sc.pl.umap(adata, color='cell_type', ax=axes[1,0], show=False, title='z: Cell Types', frameon=False)
sc.pl.umap(adata, color='donor', ax=axes[1,1], show=False, title='z: Donors', frameon=False)
sc.pl.umap(adata, color='gender', ax=axes[1,2], show=False, title='z: Gender', frameon=False)
plt.suptitle('MrVI Embeddings', fontsize=16, y=1.01)
plt.tight_layout()
plt.savefig('figures/fig2_embeddings.png', dpi=200, bbox_inches='tight'); plt.close()
print("  fig2_embeddings.png")

# Fig 3: Abundance
fig, axes = plt.subplots(1, 2, figsize=(18, 7))
props = {}
for g in ['Male', 'Female']:
    props[g] = adata.obs[adata.obs['gender']==g]['cell_type'].value_counts(normalize=True)
pdf = pd.DataFrame(props).fillna(0).sort_values('Male', ascending=True)
x = np.arange(len(pdf)); w = 0.35
axes[0].barh(x-w/2, pdf['Male'], w, label='Male', color='steelblue', alpha=0.8)
axes[0].barh(x+w/2, pdf['Female'], w, label='Female', color='salmon', alpha=0.8)
axes[0].set_yticks(x); axes[0].set_yticklabels(pdf.index)
axes[0].set_xlabel('Proportion'); axes[0].set_title('Cell Type Proportions'); axes[0].legend()
pdf['lr'] = np.log2((pdf['Male']+0.001)/(pdf['Female']+0.001))
axes[1].barh(pdf.index, pdf['lr'], color=['salmon' if v<0 else 'steelblue' for v in pdf['lr']])
axes[1].axvline(x=0, color='black', linewidth=0.5)
axes[1].set_xlabel('Log2(Male/Female)'); axes[1].set_title('Gender Enrichment')
plt.tight_layout()
plt.savefig('figures/fig3_abundance.png', dpi=200, bbox_inches='tight'); plt.close()
print("  fig3_abundance.png")

# Fig 4: Donor composition
ct_by_donor = pd.crosstab(adata.obs['donor'], adata.obs['cell_type'], normalize='index')
donor_meta = adata.obs.groupby('donor').agg({'gender': 'first', 'age_group': 'first'})
fig, ax = plt.subplots(figsize=(14, 8))
im = ax.imshow(ct_by_donor.values, cmap='YlOrRd', aspect='auto')
ax.set_xticks(range(ct_by_donor.shape[1]))
ax.set_xticklabels(ct_by_donor.columns, rotation=45, ha='right', fontsize=9)
ax.set_yticks(range(ct_by_donor.shape[0]))
ax.set_yticklabels([f"{d} ({donor_meta.loc[d,'gender']}, {donor_meta.loc[d,'age_group']})"
                    for d in ct_by_donor.index], fontsize=9)
plt.colorbar(im, ax=ax, label='Proportion', shrink=0.8)
ax.set_title('Cell Type Composition per Donor', fontsize=14)
for i in range(ct_by_donor.shape[0]):
    for j in range(ct_by_donor.shape[1]):
        v = ct_by_donor.values[i, j]
        if v > 0.05:
            ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7,
                   color='white' if v > 0.2 else 'black')
plt.tight_layout()
plt.savefig('figures/fig4_donor_composition.png', dpi=200, bbox_inches='tight'); plt.close()
print("  fig4_donor_composition.png")

# Fig 5: Cardiomyocyte zoom
cm = adata.obs['cell_type'] == 'Ventricular_Cardiomyocyte'
acm = adata[cm].copy()
acm.obsm['X_umap'] = adata.obsm['X_umap_z'][cm]
fig, axes = plt.subplots(1, 4, figsize=(24, 5))
sc.pl.umap(acm, color='donor', ax=axes[0], show=False, title='Donor', frameon=False)
sc.pl.umap(acm, color='gender', ax=axes[1], show=False, title='Gender', frameon=False)
sc.pl.umap(acm, color='age_group', ax=axes[2], show=False, title='Age', frameon=False)
sc.pl.umap(acm, color='region', ax=axes[3], show=False, title='Region', frameon=False)
plt.suptitle('Ventricular Cardiomyocytes (z embedding)', fontsize=15)
plt.tight_layout()
plt.savefig('figures/fig5_cardiomyocyte_zoom.png', dpi=200, bbox_inches='tight'); plt.close()
del acm
print("  fig5_cardiomyocyte_zoom.png")

# Fig 6: Sample distance heatmaps
dist_var = list(sample_distances.data_vars)[0]
dist_data = sample_distances[dist_var]
sample_to_donor = adata.obs.groupby('sample')['donor'].first().to_dict()
donors = sorted(adata.obs['donor'].unique())
samples = list(dist_data.coords['sample_x'].values) if 'sample_x' in dist_data.coords else []

def donor_dist(ct):
    m = np.zeros((len(donors), len(donors)))
    for i, d1 in enumerate(donors):
        for j, d2 in enumerate(donors):
            s1 = [s for s in samples if sample_to_donor.get(s)==d1]
            s2 = [s for s in samples if sample_to_donor.get(s)==d2]
            if s1 and s2:
                try:
                    if 'cell_type' in dist_data.dims:
                        m[i,j] = np.nanmean(dist_data.sel(cell_type=ct, sample_x=s1, sample_y=s2).values)
                    else:
                        m[i,j] = np.nanmean(dist_data.sel(sample_x=s1, sample_y=s2).values)
                except: pass
    return (m + m.T) / 2

cts = ['Ventricular_Cardiomyocyte', 'Endothelial', 'Fibroblast', 'Myeloid', 'Lymphoid', 'Pericytes']
fig, axes = plt.subplots(2, 3, figsize=(24, 16))
for idx, ct in enumerate(cts):
    ax = axes[idx//3, idx%3]
    try:
        m = donor_dist(ct); np.fill_diagonal(m, 0)
        im = ax.imshow(m, cmap='viridis', aspect='auto')
        ax.set_xticks(range(len(donors))); ax.set_xticklabels(donors, rotation=45, fontsize=8)
        ax.set_yticks(range(len(donors))); ax.set_yticklabels(donors, fontsize=8)
        plt.colorbar(im, ax=ax, shrink=0.8)
    except: pass
    ax.set_title(ct, fontweight='bold')
plt.suptitle('Sample Distances by Cell Type', fontsize=16)
plt.tight_layout()
plt.savefig('figures/fig6_sample_distances.png', dpi=200, bbox_inches='tight'); plt.close()
print("  fig6_sample_distances.png")

# Fig 7: Dendrogram
try:
    m = donor_dist('Ventricular_Cardiomyocyte'); np.fill_diagonal(m, 0)
    Z = linkage(squareform(m), method='ward')
    fig, ax = plt.subplots(figsize=(12, 6))
    dg = adata.obs.groupby('donor')['gender'].first().to_dict()
    dendrogram(Z, labels=donors, ax=ax, leaf_rotation=45)
    for lbl in ax.get_xticklabels():
        d = lbl.get_text()
        if d in dg:
            lbl.set_color('steelblue' if dg[d]=='Male' else 'salmon')
            lbl.set_fontweight('bold'); lbl.set_fontsize(11)
    ax.set_title('Donor Clustering (Cardiomyocytes)', fontsize=14)
    plt.tight_layout()
    plt.savefig('figures/fig7_dendrogram.png', dpi=200, bbox_inches='tight'); plt.close()
    print("  fig7_dendrogram.png")
except Exception as e:
    print(f"  Dendrogram error: {e}")

# ═══════════════════════════════════════════════════════════
# PHASE 10: SAVE AND SUMMARIZE
# ═══════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print("  PHASE 10: FINAL SUMMARY")
print("═" * 70)

adata.write('data/heart_atlas_mrvi_complete.h5ad')

print(f"""
  Results:
    Cells:            {adata.n_obs}
    Genes:            {adata.n_vars}
    Samples:          {adata.obs['sample'].nunique()}
    Donors:           {adata.obs['donor'].nunique()}
    Cell types:       {adata.obs['cell_type'].nunique()}
    Epochs:           {epochs}
    ELBO:             {elbo:.2f}
    CT silhouette:    {ct_sil:.3f}
    Batch silhouette: {batch_sil:.3f}
    
  Files:
    Model:  models/mrvi_heart_atlas_final/
    Data:   data/heart_atlas_mrvi_complete.h5ad
    Figs:   figures/fig[1-7]_*.png
""")

print("=" * 70)
print("  PIPELINE COMPLETE!")
print("=" * 70)
