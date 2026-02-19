# Day 6: Exploring Latent Representations (What Did MrVI Learn?)

## Overview

Today we will:
1. Extract the cell-level embedding (u) and sample-aware embedding (z)
2. Visualize them with UMAP
3. Compare u vs z: what's different?
4. Understand what each embedding captures

---

## 1. Two Types of Embeddings

Remember from Day 4:

| Embedding | Symbol | What It Captures | Analogy |
|-----------|--------|-----------------|---------|
| **Cell embedding** | `u` | Cell identity (type) - shared across samples | "I am a heart muscle cell" |
| **Sample-aware embedding** | `z` | Cell identity + sample-specific effects | "I am a heart muscle cell from a 70-year-old male's left ventricle" |

---

## 2. Extract and Visualize (Code)

```python
# ============================================================
# Day 6: Visualizing MrVI Latent Representations
# ============================================================

import scvi
import scanpy as sc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import anndata
import warnings
warnings.filterwarnings('ignore')

scvi.settings.seed = 42

# Load preprocessed data (from Day 5) and model
# (If continuing from Day 5, you already have adata and model)
# Otherwise:
# adata = anndata.read_h5ad('data/heart_atlas_preprocessed.h5ad')
# model = MRVI.load('models/mrvi_heart_atlas', adata=adata)

# ─────────────────────────────────────────────────────────
# STEP 1: Get the cell-level embedding (u)
# ─────────────────────────────────────────────────────────
print("Step 1: Getting cell embedding (u)...")
u = model.get_latent_representation(give_z=False)  # Cell embedding
print(f"  Shape: {u.shape}")
print(f"  This gives us a {u.shape[1]}-dimensional summary of each cell")

# Store in AnnData for visualization
adata.obsm['X_mrvi_u'] = u

# ─────────────────────────────────────────────────────────
# STEP 2: Get the sample-aware embedding (z)
# ─────────────────────────────────────────────────────────
print("\nStep 2: Getting sample-aware embedding (z)...")
z = model.get_latent_representation(give_z=True)  # Sample-aware embedding
print(f"  Shape: {z.shape}")

# Store in AnnData
adata.obsm['X_mrvi_z'] = z

# ─────────────────────────────────────────────────────────
# STEP 3: Compute UMAP on both embeddings
# ─────────────────────────────────────────────────────────
print("\nStep 3: Computing UMAP on cell embedding (u)...")
# UMAP on u (cell-level)
adata_u = adata.copy()
adata_u.obsm['X_pca'] = u  # Trick: use u as "PCA" for neighbor computation
sc.pp.neighbors(adata_u, use_rep='X_pca')
sc.tl.umap(adata_u)
adata.obsm['X_umap_u'] = adata_u.obsm['X_umap'].copy()

print("Step 3b: Computing UMAP on sample-aware embedding (z)...")
# UMAP on z (sample-aware)
adata_z = adata.copy()
adata_z.obsm['X_pca'] = z
sc.pp.neighbors(adata_z, use_rep='X_pca')
sc.tl.umap(adata_z)
adata.obsm['X_umap_z'] = adata_z.obsm['X_umap'].copy()

del adata_u, adata_z
```

---

## 3. Visualize: Cell Embedding (u) vs Sample-Aware Embedding (z)

```python
# ─────────────────────────────────────────────────────────
# STEP 4: Side-by-Side Comparison
# ─────────────────────────────────────────────────────────
print("\nStep 4: Creating comparison plots...")

fig, axes = plt.subplots(2, 3, figsize=(22, 14))

# Row 1: Cell embedding (u) - captures cell identity
adata.obsm['X_umap'] = adata.obsm['X_umap_u']

sc.pl.umap(adata, color='cell_type', ax=axes[0, 0], show=False,
           title='u: Cell Types', frameon=False, legend_loc='right margin')
sc.pl.umap(adata, color='donor', ax=axes[0, 1], show=False,
           title='u: Donors', frameon=False)
sc.pl.umap(adata, color='gender', ax=axes[0, 2], show=False,
           title='u: Gender', frameon=False)

# Row 2: Sample-aware embedding (z) - captures cell + sample effects
adata.obsm['X_umap'] = adata.obsm['X_umap_z']

sc.pl.umap(adata, color='cell_type', ax=axes[1, 0], show=False,
           title='z: Cell Types', frameon=False, legend_loc='right margin')
sc.pl.umap(adata, color='donor', ax=axes[1, 1], show=False,
           title='z: Donors', frameon=False)
sc.pl.umap(adata, color='gender', ax=axes[1, 2], show=False,
           title='z: Gender', frameon=False)

# Add row labels
axes[0, 0].set_ylabel('Cell Embedding (u)\n"What type?"', fontsize=14, fontweight='bold')
axes[1, 0].set_ylabel('Sample-Aware (z)\n"How in this sample?"', fontsize=14, fontweight='bold')

plt.suptitle('MrVI Embeddings: Cell-Level (u) vs Sample-Aware (z)', fontsize=16, y=1.02)
plt.tight_layout()
plt.savefig('figures/day06_u_vs_z_embeddings.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved figures/day06_u_vs_z_embeddings.png")
```

### What Should You See?

**Row 1 (Cell embedding u):**
- Clear separation of cell types into distinct clusters
- Donors should be well-mixed within each cell type cluster
- This is because u captures cell IDENTITY, not sample effects

**Row 2 (Sample-aware embedding z):**
- Cell types still form clusters (z includes cell identity)
- But within each cluster, you might see sub-structure by donor/gender/age
- This is because z ALSO captures sample-specific effects

---

## 4. Zoom Into Specific Cell Types

```python
# ─────────────────────────────────────────────────────────
# STEP 5: Focus on specific cell types
# ─────────────────────────────────────────────────────────
print("\nStep 5: Zooming into specific cell types...")

# Let's look at Ventricular Cardiomyocytes (heart muscle cells)
cell_type = "Ventricular_Cardiomyocyte"
mask = adata.obs['cell_type'] == cell_type
adata_sub = adata[mask].copy()

fig, axes = plt.subplots(1, 4, figsize=(24, 5))

# Use z embedding for this cell type
adata_sub.obsm['X_umap'] = adata.obsm['X_umap_z'][mask]

sc.pl.umap(adata_sub, color='donor', ax=axes[0], show=False,
           title=f'{cell_type}\nColored by Donor', frameon=False)
sc.pl.umap(adata_sub, color='gender', ax=axes[1], show=False,
           title=f'{cell_type}\nColored by Gender', frameon=False)
sc.pl.umap(adata_sub, color='age_group', ax=axes[2], show=False,
           title=f'{cell_type}\nColored by Age', frameon=False)
sc.pl.umap(adata_sub, color='region', ax=axes[3], show=False,
           title=f'{cell_type}\nColored by Heart Region', frameon=False)

plt.suptitle(f'MrVI Sample-Aware Embedding: Zooming into {cell_type}', fontsize=14)
plt.tight_layout()
plt.savefig('figures/day06_cardiomyocyte_zoom.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved figures/day06_cardiomyocyte_zoom.png")
```

### What to Look For

Within the cardiomyocyte cluster:
- **Donor coloring**: Are some donors' cells clustered separately? This could indicate patient-specific effects.
- **Gender coloring**: Do male/female cells separate? This could reveal sex-specific differences.
- **Age coloring**: Is there a gradient by age? This could show age-related changes.
- **Region coloring**: Do cells from different heart chambers separate? LV vs RV vs atria have known differences.

---

## 5. Quantitative Comparison: u vs z

```python
# ─────────────────────────────────────────────────────────
# STEP 6: Quantify the difference between u and z
# ─────────────────────────────────────────────────────────
print("\nStep 6: Quantifying u vs z difference...")

from sklearn.metrics import silhouette_score

# Compute silhouette scores for different metadata
for embedding_name, embedding_key in [('u', 'X_mrvi_u'), ('z', 'X_mrvi_z')]:
    print(f"\n  Embedding: {embedding_name}")

    # Cell type silhouette (should be HIGH for both u and z)
    sil_ct = silhouette_score(
        adata.obsm[embedding_key][:5000],
        adata.obs['cell_type'].values[:5000],
        sample_size=5000
    )
    print(f"    Cell type silhouette:  {sil_ct:.3f}")

    # Donor silhouette within cardiomyocytes (should be LOW for u, HIGHER for z)
    mask = adata.obs['cell_type'] == 'Ventricular_Cardiomyocyte'
    if mask.sum() > 100:
        sil_donor = silhouette_score(
            adata.obsm[embedding_key][mask][:2000],
            adata.obs['donor'].values[mask][:2000],
            sample_size=min(2000, mask.sum())
        )
        print(f"    Donor silhouette (CM): {sil_donor:.3f}")

print("\n  Interpretation:")
print("  - Cell type silhouette: Higher = better cell type separation (both should be high)")
print("  - Donor silhouette in CM: Higher in z = z captures sample effects better")
```

---

## 6. Understanding the Results

### The Cell Embedding (u) Tells Us:

```
"These 18,641 cells group into 11 clear types.
 Heart muscle cells cluster together regardless of which patient they came from.
 Immune cells form their own group. Endothelial cells form another group.
 I've successfully REMOVED sample-specific effects to show pure cell identity."
```

### The Sample-Aware Embedding (z) Tells Us:

```
"These same cells still form 11 types, BUT within each type,
 I can see that Patient D6's heart cells look different from Patient H3's.
 Cells from the left ventricle cluster slightly apart from right ventricle cells.
 Male patients' cells show subtle differences from female patients' cells.
 I've PRESERVED sample-specific effects so you can study them."
```

### Why Are Both Useful?

| Use Case | Which Embedding? | Why? |
|----------|-----------------|------|
| Cell type annotation | u | Clean cell identity without sample noise |
| Sample comparison | z | Contains sample-specific information |
| Batch-corrected visualization | u | Removes technical batch effects |
| Patient stratification | z | Groups patients by cellular signatures |

---

## 7. Save Results

```python
# ─────────────────────────────────────────────────────────
# STEP 7: Save everything
# ─────────────────────────────────────────────────────────
print("\nStep 7: Saving results...")

# Save the AnnData with all embeddings
adata.write('data/heart_atlas_with_embeddings.h5ad')
print("  Saved data/heart_atlas_with_embeddings.h5ad")
print("  Contains: X_mrvi_u, X_mrvi_z, X_umap_u, X_umap_z")
```

---

## Summary of Day 6

Today you:
- Extracted **two types of embeddings** from MrVI:
  - **u**: Cell identity (what type of cell)
  - **z**: Sample-aware (how this cell looks in a specific sample)
- Created **UMAP visualizations** of both
- **Zoomed into cardiomyocytes** to see within-cell-type variation
- **Quantified** the difference using silhouette scores
- Learned that **u is for cell typing** and **z is for sample comparison**

Tomorrow we compute the really exciting stuff: sample distances!

---

**Previous: [Day 5 - Setting Up and Training MrVI](DAY_05_Training_MrVI.md)** | **Next: [Day 7 - Sample Distances](DAY_07_Sample_Distances.md)**
