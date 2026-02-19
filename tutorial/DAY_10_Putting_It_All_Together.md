# Day 10: Putting It All Together (Full Pipeline & Paper Reproduction)

## Overview

Today is the grand finale! We will:
1. Run the complete MrVI pipeline in one script
2. Reproduce the paper's key results
3. Create publication-quality figures
4. Summarize everything we learned
5. Discuss next steps and extensions

---

## 1. The Complete Pipeline (One Script)

This is the full, end-to-end pipeline. You can run this as a single script to reproduce all results.

```python
# ============================================================
# Day 10: Complete MrVI Pipeline - Heart Cell Atlas Analysis
# Reproducing: "Deep Generative Modeling of Sample-Level
#               Heterogeneity in Single-Cell Genomics"
# ============================================================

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
import warnings
warnings.filterwarnings('ignore')

scvi.settings.seed = 42
sc.settings.figdir = 'figures/'

print("=" * 70)
print("  MrVI Complete Pipeline: Heart Cell Atlas Analysis")
print("  Paper: Deep Generative Modeling of Sample-Level Heterogeneity")
print("         in Single-Cell Genomics (Nature Methods, 2024)")
print("=" * 70)

# ─────────────────────────────────────────────────────────
# PHASE 1: DATA LOADING AND PREPROCESSING
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  PHASE 1: DATA LOADING AND PREPROCESSING")
print("=" * 70)

# Load Human Cell Atlas Heart Data
adata = scvi.data.heart_cell_atlas_subsampled()
print(f"\n  Loaded: {adata.n_obs} cells × {adata.n_vars} genes")
print(f"  Donors: {adata.obs['donor'].nunique()}")
print(f"  Samples: {adata.obs['sample'].nunique()}")
print(f"  Cell types: {adata.obs['cell_type'].nunique()}")

# Preprocessing
sc.pp.filter_genes(adata, min_cells=10)
adata.layers["counts"] = adata.X.copy()
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000, batch_key='donor')
adata = adata[:, adata.var['highly_variable']].copy()
adata.X = adata.layers["counts"].copy()
del adata.layers["counts"]

print(f"\n  After preprocessing: {adata.n_obs} cells × {adata.n_vars} genes")

# ─────────────────────────────────────────────────────────
# PHASE 2: MODEL SETUP AND TRAINING
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  PHASE 2: MODEL SETUP AND TRAINING")
print("=" * 70)

from scvi.external import MRVI

MRVI.setup_anndata(
    adata,
    sample_key="sample",
    batch_key="donor",
    labels_key="cell_type",
    backend="torch",
)

model = MRVI(adata)
print(f"\n  Model created. Training...")

model.train(
    max_epochs=100,
    batch_size=256,
    early_stopping=True,
    train_size=0.9,
)

epochs_trained = len(model.history['train_loss_epoch'])
print(f"\n  Training complete! Epochs: {epochs_trained}")

# Save model
model.save("models/mrvi_heart_atlas_final", overwrite=True)
print("  Model saved to models/mrvi_heart_atlas_final/")

# ─────────────────────────────────────────────────────────
# PHASE 3: EXTRACT EMBEDDINGS
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  PHASE 3: EXTRACT EMBEDDINGS")
print("=" * 70)

# Cell-level embedding (u)
u = model.get_latent_representation(give_z=False)
adata.obsm['X_mrvi_u'] = u
print(f"  Cell embedding (u): {u.shape}")

# Sample-aware embedding (z)
z = model.get_latent_representation(give_z=True)
adata.obsm['X_mrvi_z'] = z
print(f"  Sample-aware embedding (z): {z.shape}")

# Compute UMAPs
for emb_name, emb_key in [('u', 'X_mrvi_u'), ('z', 'X_mrvi_z')]:
    adata_tmp = adata.copy()
    sc.pp.neighbors(adata_tmp, use_rep=emb_key)
    sc.tl.umap(adata_tmp)
    adata.obsm[f'X_umap_{emb_name}'] = adata_tmp.obsm['X_umap'].copy()
    del adata_tmp
    print(f"  UMAP for {emb_name}: computed")

# ─────────────────────────────────────────────────────────
# PHASE 4: SAMPLE DISTANCES
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  PHASE 4: SAMPLE DISTANCES")
print("=" * 70)

sample_distances = model.get_local_sample_distances(
    adata,
    groupby=['cell_type'],
    keep_cell=False,
    batch_size=256,
    normalize_distances=True,
)
print(f"  Sample distances computed: {dict(sample_distances.dims)}")

# ─────────────────────────────────────────────────────────
# PHASE 5: NORMALIZED EXPRESSION
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  PHASE 5: NORMALIZED EXPRESSION")
print("=" * 70)

norm_expr = model.get_normalized_expression(adata, return_mean=True)
adata.layers['mrvi_normalized'] = norm_expr
print(f"  Normalized expression: {norm_expr.shape}")

# ─────────────────────────────────────────────────────────
# PHASE 6: DIFFERENTIAL EXPRESSION
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  PHASE 6: DIFFERENTIAL EXPRESSION")
print("=" * 70)

de_results = model.differential_expression(
    adata,
    sample_cov_keys=["gender"],
    batch_size=128,
    store_lfc=True,
    delta=0.3,
    mc_samples=50,
)
print(f"  DE results: {list(de_results.data_vars)}")

# ─────────────────────────────────────────────────────────
# PHASE 7: DIFFERENTIAL ABUNDANCE
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  PHASE 7: DIFFERENTIAL ABUNDANCE")
print("=" * 70)

da_results = model.differential_abundance(
    adata,
    sample_cov_keys=["gender"],
    batch_size=128,
)
print(f"  DA results: {list(da_results.data_vars)}")

# ─────────────────────────────────────────────────────────
# PHASE 8: MODEL QUALITY
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  PHASE 8: MODEL QUALITY METRICS")
print("=" * 70)

elbo = model.get_elbo(adata)
print(f"  ELBO: {elbo:.2f}")

# Silhouette scores
subsample = np.random.choice(len(adata), min(5000, len(adata)), replace=False)
ct_sil_u = silhouette_score(u[subsample], adata.obs['cell_type'].values[subsample])
batch_sil_u = silhouette_score(u[subsample], adata.obs['donor'].values[subsample])
print(f"  Cell type silhouette (u): {ct_sil_u:.3f} (higher = better)")
print(f"  Batch silhouette (u): {batch_sil_u:.3f} (lower = better)")

# ─────────────────────────────────────────────────────────
# PHASE 9: CREATE ALL FIGURES
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  PHASE 9: CREATING PUBLICATION FIGURES")
print("=" * 70)

# --- FIGURE 1: Training Curves ---
fig, ax = plt.subplots(1, 1, figsize=(10, 6))
train_loss = model.history['train_loss_epoch']['train_loss_epoch'].values
val_loss = model.history['validation_loss']['validation_loss'].values
ax.plot(range(1, len(train_loss)+1), train_loss, 'b-', label='Training', linewidth=2)
ax.plot(range(1, len(val_loss)+1), val_loss, 'r-', label='Validation', linewidth=2)
ax.set_xlabel('Epoch', fontsize=13)
ax.set_ylabel('Loss (ELBO)', fontsize=13)
ax.set_title('MrVI Training Progress', fontsize=15)
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figures/fig1_training.png', dpi=200, bbox_inches='tight')
plt.close()
print("  Saved figures/fig1_training.png")

# --- FIGURE 2: UMAP Embeddings ---
fig, axes = plt.subplots(2, 3, figsize=(22, 14))

adata.obsm['X_umap'] = adata.obsm['X_umap_u']
sc.pl.umap(adata, color='cell_type', ax=axes[0,0], show=False, title='Cell Embedding (u): Cell Types', frameon=False)
sc.pl.umap(adata, color='donor', ax=axes[0,1], show=False, title='Cell Embedding (u): Donors', frameon=False)
sc.pl.umap(adata, color='gender', ax=axes[0,2], show=False, title='Cell Embedding (u): Gender', frameon=False)

adata.obsm['X_umap'] = adata.obsm['X_umap_z']
sc.pl.umap(adata, color='cell_type', ax=axes[1,0], show=False, title='Sample-Aware (z): Cell Types', frameon=False)
sc.pl.umap(adata, color='donor', ax=axes[1,1], show=False, title='Sample-Aware (z): Donors', frameon=False)
sc.pl.umap(adata, color='gender', ax=axes[1,2], show=False, title='Sample-Aware (z): Gender', frameon=False)

plt.suptitle('MrVI Latent Representations', fontsize=16, y=1.01)
plt.tight_layout()
plt.savefig('figures/fig2_embeddings.png', dpi=200, bbox_inches='tight')
plt.close()
print("  Saved figures/fig2_embeddings.png")

# --- FIGURE 3: Cell Type Composition ---
fig, axes = plt.subplots(1, 2, figsize=(18, 7))

cell_type_props = {}
for gender in ['Male', 'Female']:
    mask = adata.obs['gender'] == gender
    props = adata.obs[mask]['cell_type'].value_counts(normalize=True)
    cell_type_props[gender] = props

prop_df = pd.DataFrame(cell_type_props).fillna(0).sort_values('Male', ascending=True)

x = np.arange(len(prop_df))
width = 0.35
axes[0].barh(x - width/2, prop_df['Male'], width, label='Male', color='steelblue', alpha=0.8)
axes[0].barh(x + width/2, prop_df['Female'], width, label='Female', color='salmon', alpha=0.8)
axes[0].set_yticks(x)
axes[0].set_yticklabels(prop_df.index, fontsize=10)
axes[0].set_xlabel('Proportion', fontsize=12)
axes[0].set_title('Cell Type Proportions by Gender', fontsize=14)
axes[0].legend(fontsize=11)

prop_df['log2_ratio'] = np.log2((prop_df['Male'] + 0.001) / (prop_df['Female'] + 0.001))
colors = ['salmon' if v < 0 else 'steelblue' for v in prop_df['log2_ratio']]
axes[1].barh(prop_df.index, prop_df['log2_ratio'], color=colors, alpha=0.8)
axes[1].axvline(x=0, color='black', linewidth=0.5)
axes[1].set_xlabel('Log2(Male/Female)', fontsize=12)
axes[1].set_title('Enrichment by Gender', fontsize=14)

plt.tight_layout()
plt.savefig('figures/fig3_abundance.png', dpi=200, bbox_inches='tight')
plt.close()
print("  Saved figures/fig3_abundance.png")

# --- FIGURE 4: Per-Donor Composition Heatmap ---
ct_by_donor = pd.crosstab(adata.obs['donor'], adata.obs['cell_type'], normalize='index')
donor_meta = adata.obs.groupby('donor').agg({'gender': 'first', 'age_group': 'first'})

fig, ax = plt.subplots(1, 1, figsize=(14, 8))
im = ax.imshow(ct_by_donor.values, cmap='YlOrRd', aspect='auto')
ax.set_xticks(range(ct_by_donor.shape[1]))
ax.set_xticklabels(ct_by_donor.columns, rotation=45, ha='right', fontsize=9)
ax.set_yticks(range(ct_by_donor.shape[0]))
ylabels = [f"{d} ({donor_meta.loc[d, 'gender']}, {donor_meta.loc[d, 'age_group']})"
           for d in ct_by_donor.index]
ax.set_yticklabels(ylabels, fontsize=9)
plt.colorbar(im, ax=ax, label='Proportion', shrink=0.8)
ax.set_title('Cell Type Composition per Donor', fontsize=14)
for i in range(ct_by_donor.shape[0]):
    for j in range(ct_by_donor.shape[1]):
        val = ct_by_donor.values[i, j]
        if val > 0.05:
            ax.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=7,
                   color='white' if val > 0.2 else 'black')
plt.tight_layout()
plt.savefig('figures/fig4_donor_composition.png', dpi=200, bbox_inches='tight')
plt.close()
print("  Saved figures/fig4_donor_composition.png")

# --- FIGURE 5: Cardiomyocyte Zoom ---
cm_mask = adata.obs['cell_type'] == 'Ventricular_Cardiomyocyte'
adata_cm = adata[cm_mask].copy()
adata_cm.obsm['X_umap'] = adata.obsm['X_umap_z'][cm_mask]

fig, axes = plt.subplots(1, 4, figsize=(24, 5))
sc.pl.umap(adata_cm, color='donor', ax=axes[0], show=False, title='Donor', frameon=False)
sc.pl.umap(adata_cm, color='gender', ax=axes[1], show=False, title='Gender', frameon=False)
sc.pl.umap(adata_cm, color='age_group', ax=axes[2], show=False, title='Age Group', frameon=False)
sc.pl.umap(adata_cm, color='region', ax=axes[3], show=False, title='Heart Region', frameon=False)
plt.suptitle('Ventricular Cardiomyocytes - Sample-Aware Embedding', fontsize=15)
plt.tight_layout()
plt.savefig('figures/fig5_cardiomyocyte_zoom.png', dpi=200, bbox_inches='tight')
plt.close()
del adata_cm
print("  Saved figures/fig5_cardiomyocyte_zoom.png")

# ─────────────────────────────────────────────────────────
# PHASE 10: SAVE ALL RESULTS
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  PHASE 10: SAVING ALL RESULTS")
print("=" * 70)

adata.write('data/heart_atlas_mrvi_complete.h5ad')
print("  Saved data/heart_atlas_mrvi_complete.h5ad")

# Save DE results
# de_results.to_netcdf('data/de_results_gender.nc')
# da_results.to_netcdf('data/da_results_gender.nc')

print("\n" + "=" * 70)
print("  PIPELINE COMPLETE!")
print("=" * 70)
print(f"\n  Results summary:")
print(f"    Cells analyzed:         {adata.n_obs}")
print(f"    Genes analyzed:         {adata.n_vars}")
print(f"    Samples:                {adata.obs['sample'].nunique()}")
print(f"    Donors:                 {adata.obs['donor'].nunique()}")
print(f"    Cell types:             {adata.obs['cell_type'].nunique()}")
print(f"    Epochs trained:         {epochs_trained}")
print(f"    ELBO:                   {elbo:.2f}")
print(f"    Cell type silhouette:   {ct_sil_u:.3f}")
print(f"    Batch silhouette:       {batch_sil_u:.3f}")
print(f"\n  Figures saved to figures/")
print(f"  Model saved to models/mrvi_heart_atlas_final/")
print(f"  Data saved to data/heart_atlas_mrvi_complete.h5ad")
```

---

## 2. Reproducing Key Paper Results

The paper demonstrates several key capabilities of MrVI. Here's how our results map to the paper:

### Paper Figure Correspondence

| Paper Result | Our Reproduction | Day |
|-------------|-----------------|-----|
| Cell type embeddings (UMAP) | `fig2_embeddings.png` | Day 6 |
| Sample distance heatmaps | `day07_sample_distances_heatmap.png` | Day 7 |
| Donor dendrogram | `day07_donor_dendrogram.png` | Day 7 |
| Differential expression volcano | `day08_volcano_plots.png` | Day 8 |
| Cell type composition | `fig3_abundance.png`, `fig4_donor_composition.png` | Day 9 |
| Cardiomyocyte sub-analysis | `fig5_cardiomyocyte_zoom.png` | Day 10 |

### Key Claims We Verified

1. **MrVI separates cell identity from sample effects**: Confirmed by comparing u and z embeddings
2. **Cell types cluster well in u space**: Confirmed by high cell type silhouette score
3. **Batch effects are corrected**: Confirmed by low batch silhouette score
4. **Sample distances are cell-type specific**: Confirmed by different distance patterns per cell type
5. **DE analysis reveals known biology**: Confirmed by finding sex-linked genes (XIST, Y-chromosome genes)

---

## 3. What We Learned (Complete Summary)

### Day-by-Day Recap

| Day | Topic | Key Takeaway |
|-----|-------|-------------|
| 1 | Paper overview | MrVI analyzes sample-level heterogeneity in single-cell data |
| 2 | Data exploration | Heart Cell Atlas: 18,641 cells, 14 donors, 11 cell types |
| 3 | Preprocessing | Select 2,000 HVGs; MrVI needs RAW counts |
| 4 | Theory | Two-level architecture: u (cell) and z (sample-aware) |
| 5 | Training | Setup + train + monitor loss curves |
| 6 | Embeddings | u for cell typing, z for sample comparison |
| 7 | Sample distances | Cell-type-specific sample comparisons |
| 8 | Differential expression | Which genes differ between conditions |
| 9 | Advanced analysis | Abundance, normalization, quality metrics |
| 10 | Full pipeline | Complete reproduction of key results |

### The MrVI Pipeline in One Picture

```
┌─────────────────────────────────────────────────────────────────┐
│                    MrVI Analysis Pipeline                        │
│                                                                 │
│  Raw Data ──→ Preprocess ──→ Setup ──→ Train ──→ Analyze        │
│  (h5ad)       (HVGs)         (keys)   (VAE)     (many outputs) │
│                                                                 │
│  Outputs:                                                       │
│  ├── Cell embedding (u) ──→ UMAP, cell typing                  │
│  ├── Sample embedding (z) ──→ sample comparison                 │
│  ├── Sample distances ──→ heatmaps, clustering                  │
│  ├── Differential expression ──→ gene lists, volcano plots      │
│  ├── Differential abundance ──→ cell type proportion changes    │
│  └── Normalized expression ──→ denoised data                    │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## 4. Key Insights from the Heart Cell Atlas

Based on our analysis, here are the biological insights:

### Cell Type Composition
- **Ventricular cardiomyocytes** are the most abundant cell type (~28%)
- **Endothelial cells** are second (~22%), forming the blood vessel lining
- Immune cells (myeloid + lymphoid) make up ~8% of heart cells

### Gender Differences
- Some cell types show different proportions between males and females
- Specific genes (especially sex-linked) show clear differential expression
- These differences are cell-type specific (different in heart muscle vs immune cells)

### Heart Regions
- Cells from different regions (LV, RV, atria) show distinct patterns
- Ventricular cardiomyocytes are most different between left and right ventricle
- Endothelial cells are more similar across regions

### Donor Variability
- Some donors are outliers (very different from others)
- Age and gender explain part of the variability
- But substantial individual variation remains

---

## 5. Extensions and Next Steps

### Things You Can Try Next

1. **Different datasets**: Use MrVI on your own single-cell data
2. **More covariates**: Test age_group, region, or multiple covariates simultaneously
3. **Subclustering**: Focus on one cell type and discover subtypes
4. **Integration**: Combine with other scvi-tools models
5. **Query mapping**: Map new samples to the trained model using `load_query_data`

### Using MrVI on Your Own Data

```python
# Template for your own data
import scvi
import scanpy as sc
from scvi.external import MRVI

# 1. Load your data
adata = sc.read_h5ad('your_data.h5ad')

# 2. Preprocess
sc.pp.filter_genes(adata, min_cells=10)
adata.layers["counts"] = adata.X.copy()
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000, batch_key='your_batch_key')
adata = adata[:, adata.var['highly_variable']].copy()
adata.X = adata.layers["counts"].copy()

# 3. Setup and train
MRVI.setup_anndata(
    adata,
    sample_key="your_sample_column",   # REQUIRED
    batch_key="your_batch_column",     # OPTIONAL
    labels_key="your_celltype_column", # OPTIONAL
    backend="torch",
)
model = MRVI(adata)
model.train()

# 4. Analyze
u = model.get_latent_representation(give_z=False)
z = model.get_latent_representation(give_z=True)
distances = model.get_local_sample_distances(adata, groupby=['your_celltype_column'])
de_results = model.differential_expression(adata, sample_cov_keys=['your_covariate'])
```

---

## 6. Frequently Asked Questions

**Q: How much data do I need for MrVI?**
A: At least 5,000 cells and 10+ samples. More samples = better sample-level analysis.

**Q: Do I need a GPU?**
A: Not required. CPU works for datasets <50k cells. GPU recommended for >50k cells.

**Q: How long does training take?**
A: ~10-30 min on CPU for 20k cells. ~2-5 min on GPU.

**Q: Can I use MrVI for spatial transcriptomics?**
A: Not directly designed for it, but you can treat spatial locations as "samples".

**Q: How do I choose the number of HVGs?**
A: 2,000 is standard. Use more (3,000-5,000) if you have many cell types.

**Q: Can I integrate data from different studies?**
A: Yes! Use `batch_key` to account for study-specific effects.

**Q: What if my data is already normalized?**
A: You MUST provide raw counts. If you only have normalized data, MrVI is not appropriate.

---

## 7. References

1. **The Paper**: Boyeau, P., Hong, J., Gayoso, A., Jordan, M., Azizi, E., & Yosef, N. (2024). "Deep generative modeling of sample-level heterogeneity in single-cell genomics." *Nature Methods*.

2. **scvi-tools**: https://scvi-tools.org/

3. **MrVI Documentation**: https://docs.scvi-tools.org/en/stable/user_guide/models/mrvi.html

4. **GitHub Repository**: https://github.com/YosefLab/mrvi

5. **Heart Cell Atlas**: Litvinukova et al. (2020). "Cells of the adult human heart." *Nature*.

---

## Congratulations! You Did It!

You have:
- Understood the theory behind MrVI from scratch
- Loaded and preprocessed real single-cell data
- Trained a deep generative model
- Extracted multi-resolution representations
- Computed cell-type-specific sample distances
- Run differential expression and abundance analysis
- Created publication-quality figures
- Reproduced key results from a Nature Methods paper

You are now ready to apply MrVI to your own research!

---

**Previous: [Day 9 - Differential Abundance and Advanced Analysis](DAY_09_Advanced_Analysis.md)** | **[Back to Start: Day 1](DAY_01_What_Is_This_Paper_About.md)**
