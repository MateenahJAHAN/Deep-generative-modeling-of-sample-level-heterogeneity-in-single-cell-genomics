# Day 3: Preprocessing the Data (Getting It Ready for MrVI)

## Overview

Today we will:
1. Understand WHY we preprocess data
2. Filter out bad genes and cells
3. Select the most informative genes (Highly Variable Genes)
4. Understand what MrVI needs as input

---

## 1. Why Do We Preprocess?

Raw single-cell data is messy. It's like raw ingredients before cooking - you need to wash, peel, and chop before you cook.

### Problems in Raw Data

| Problem | What It Means | How We Fix It |
|---------|--------------|---------------|
| **Low-quality cells** | Some "cells" are actually empty droplets or debris | Filter by gene counts |
| **Doublets** | Two cells stuck together, measured as one | Already removed in this dataset |
| **Uninformative genes** | Genes expressed in 0 or 1 cells tell us nothing | Filter by min cells |
| **Too many genes** | 26,662 genes is a lot - many are noise | Select highly variable genes |
| **Library size differences** | Some cells have 10× more reads than others | MrVI handles this internally |

### Important: What MrVI Expects

MrVI expects **raw count data** (integers: 0, 1, 2, 3, ...) - NOT normalized or log-transformed data. This is because MrVI has its own internal model for handling normalization. Never give it normalized data!

---

## 2. Step-by-Step Preprocessing (Code)

```python
# ============================================================
# Day 3: Preprocessing the Heart Cell Atlas for MrVI
# ============================================================

import scvi
import scanpy as sc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

scvi.settings.seed = 42

# Step 1: Load the data
print("Step 1: Loading data...")
adata = scvi.data.heart_cell_atlas_subsampled()
print(f"  Starting with: {adata.n_obs} cells × {adata.n_vars} genes")
```

### Step 2: Basic Quality Filtering

```python
# Step 2: Filter genes that appear in very few cells
print("\nStep 2: Filtering genes...")

# Keep only genes expressed in at least 10 cells
# WHY? A gene found in only 1-2 cells is probably noise
sc.pp.filter_genes(adata, min_cells=10)
print(f"  After filtering: {adata.n_obs} cells × {adata.n_vars} genes")
```

### Step 3: Select Highly Variable Genes (HVGs)

This is the most important preprocessing step. Here's why:

```
Imagine you have test scores for 26,662 subjects:
- Some subjects, EVERYONE gets 100% (not useful - no variation)
- Some subjects, EVERYONE gets 0% (also not useful)
- Some subjects have a MIX of scores (THIS is interesting!)

Highly Variable Genes = the "subjects" with the most interesting score variation
```

```python
# Step 3: Find Highly Variable Genes
print("\nStep 3: Selecting Highly Variable Genes...")

# First, we need to normalize and log-transform TEMPORARILY
# just to find HVGs. We'll keep the raw counts for MrVI.
adata.layers["counts"] = adata.X.copy()  # Save raw counts!

# Normalize (make cells comparable)
sc.pp.normalize_total(adata, target_sum=1e4)

# Log transform (compress the range of values)
sc.pp.log1p(adata)

# Find the top 2000 most variable genes
# flavor='seurat_v3' uses the method from Seurat (another popular tool)
# But it requires raw counts, so let's use the standard method
sc.pp.highly_variable_genes(
    adata,
    n_top_genes=2000,
    flavor='seurat',  # Method for finding HVGs
    batch_key='donor'  # Account for donor differences when selecting HVGs
)

print(f"  Found {adata.var['highly_variable'].sum()} highly variable genes")

# Step 4: Keep only HVGs but use raw counts
print("\nStep 4: Subsetting to HVGs with raw counts...")
adata = adata[:, adata.var['highly_variable']].copy()

# CRITICAL: Put raw counts back as the main matrix
adata.X = adata.layers["counts"].copy()
del adata.layers["counts"]

print(f"  Final dataset: {adata.n_obs} cells × {adata.n_vars} genes")
print(f"  Data type: {adata.X.dtype}")
print(f"  Values are counts (integers): {np.allclose(adata.X.data, adata.X.data.astype(int))}"
      if hasattr(adata.X, 'data') else "  Checking...")
```

### Why 2,000 Genes?

| Number of Genes | Trade-off |
|----------------|-----------|
| Too few (< 500) | Miss important biological signals |
| 2,000 (standard) | Good balance of signal and efficiency |
| Too many (> 5,000) | More noise, slower training, diminishing returns |

The paper uses approximately 2,000-4,000 HVGs depending on the analysis.

---

## 3. Understanding the `sample_key` (Critical for MrVI!)

MrVI's special power is analyzing differences BETWEEN samples. We need to tell it which column identifies samples:

```python
# Step 5: Verify our sample key
print("\n" + "=" * 60)
print("UNDERSTANDING THE SAMPLE KEY")
print("=" * 60)

print(f"\nColumn we'll use as sample_key: 'sample'")
print(f"Number of unique samples: {adata.obs['sample'].nunique()}")

# How are samples distributed?
cells_per_sample = adata.obs['sample'].value_counts()
print(f"\nCells per sample:")
print(f"  Min:    {cells_per_sample.min()}")
print(f"  Max:    {cells_per_sample.max()}")
print(f"  Mean:   {cells_per_sample.mean():.0f}")
print(f"  Median: {cells_per_sample.median():.0f}")
```

### Why `sample` and Not `donor`?

- `donor` has 14 unique values (too few for MrVI to learn from)
- `sample` has 145 unique values (each donor × region combination)
- More samples = more power to detect differences
- MrVI can then tell us: "Heart cells from the left ventricle of a 70-year-old male look like THIS"

---

## 4. Visualize Before MrVI (Baseline)

Before we run MrVI, let's see what the data looks like with standard methods:

```python
# Step 6: Create a baseline visualization with PCA + UMAP
print("\nStep 6: Creating baseline visualization...")

# We need a normalized version for visualization
adata_viz = adata.copy()
sc.pp.normalize_total(adata_viz, target_sum=1e4)
sc.pp.log1p(adata_viz)

# PCA: Reduce from 2000 genes to 50 principal components
sc.tl.pca(adata_viz, n_comps=50)

# Compute neighbors graph
sc.pp.neighbors(adata_viz, n_pcs=30)

# UMAP: Reduce to 2D for visualization
sc.tl.umap(adata_viz)

# Plot
fig, axes = plt.subplots(1, 3, figsize=(20, 6))

sc.pl.umap(adata_viz, color='cell_type', ax=axes[0], show=False,
           title='Cell Types (before MrVI)', frameon=False)
sc.pl.umap(adata_viz, color='donor', ax=axes[1], show=False,
           title='Donors (before MrVI)', frameon=False)
sc.pl.umap(adata_viz, color='gender', ax=axes[2], show=False,
           title='Gender (before MrVI)', frameon=False)

plt.tight_layout()
plt.savefig('figures/day03_baseline_umap.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved figures/day03_baseline_umap.png")

# Clean up - we'll use the raw count version for MrVI
del adata_viz
```

### What Will We See?

In the baseline UMAP (without MrVI):
- Cell types will form somewhat separate clusters (good!)
- But donors will be mixed up within cell types (we can't see sample effects)
- Batch effects might cause artificial separation

MrVI will fix this by explicitly modeling sample-level variation!

---

## 5. Save the Preprocessed Data

```python
# Step 7: Save preprocessed data for tomorrow
print("\nStep 7: Saving preprocessed data...")
adata.write('data/heart_atlas_preprocessed.h5ad')
print(f"  Saved to data/heart_atlas_preprocessed.h5ad")

# Final summary
print("\n" + "=" * 60)
print("PREPROCESSING COMPLETE!")
print("=" * 60)
print(f"  Cells:    {adata.n_obs}")
print(f"  Genes:    {adata.n_vars}")
print(f"  Samples:  {adata.obs['sample'].nunique()}")
print(f"  Donors:   {adata.obs['donor'].nunique()}")
print(f"  Cell types: {adata.obs['cell_type'].nunique()}")
print(f"\n  Data contains RAW COUNTS (as MrVI requires)")
print(f"  Ready for MrVI training tomorrow!")
```

---

## 6. The Preprocessing Pipeline (Summary Picture)

```
Raw Data (18,641 cells × 26,662 genes)
    │
    ├── Filter genes (min 10 cells)
    │   └── Remove genes expressed in < 10 cells
    │
    ├── Save raw counts to a layer
    │
    ├── Normalize + Log (temporarily)
    │   └── Only to find HVGs
    │
    ├── Select top 2,000 HVGs
    │   └── Batch-aware selection (per donor)
    │
    ├── Subset to HVGs
    │
    └── Restore raw counts
        └── MrVI needs RAW counts, not normalized!

Final: 18,641 cells × 2,000 genes (raw counts)
```

---

## 7. Common Mistakes to Avoid

| Mistake | Why It's Bad | What to Do Instead |
|---------|-------------|-------------------|
| Giving MrVI normalized data | MrVI has its own normalization model | Always use raw counts |
| Not selecting HVGs | Too many genes = slow + noisy | Use top 2,000-4,000 |
| Using too few genes | Miss biological signals | At least 1,000 |
| Forgetting batch_key in HVG selection | Batch-specific genes dominate | Set `batch_key='donor'` |
| Filtering too aggressively | Lose rare cell types | Be conservative with filters |

---

## Summary of Day 3

Today you learned:
- **Why** we preprocess: remove noise, keep signal
- **Highly Variable Genes**: the most informative 2,000 genes
- **MrVI needs raw counts** - never normalize before giving data to MrVI
- The **sample key** tells MrVI which sample each cell belongs to (145 samples)
- We created a **baseline UMAP** to compare with MrVI results later

Tomorrow we dive into the theory: how does MrVI actually work?

---

**Previous: [Day 2 - Understanding the Data](DAY_02_Understanding_The_Data.md)** | **Next: [Day 4 - How MrVI Works](DAY_04_How_MrVI_Works.md)**
