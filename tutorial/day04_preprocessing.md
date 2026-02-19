# Day 4: Data Preprocessing & Exploration

Today we prepare our data for MrVI. This is a critical step — garbage in, garbage out. We will learn each preprocessing step and WHY it matters.

---

## 4.1 The Preprocessing Pipeline (Overview)

Here is the full pipeline we will follow. Every step has a reason:

```
Raw counts
    │
    ├── 1. Quality Control (QC)         → Remove bad cells and bad genes
    │
    ├── 2. Highly Variable Genes (HVG)  → Keep only informative genes
    │
    ├── 3. Library Size Normalization    → Account for sequencing depth differences
    │
    ├── 4. Log Transform                 → Stabilize variance
    │
    └── 5. Store raw counts              → MrVI needs RAW COUNTS (important!)
```

**CRITICAL NOTE**: MrVI (and scvi-tools in general) needs **raw integer counts** as input, NOT normalized data. We normalize only for visualization and exploration. The model does its own internal normalization.

---

## 4.2 Step 1: Quality Control (QC)

### Why QC?

Not all detected "cells" are real cells. Some are:
- **Empty droplets**: The sequencing captured an empty oil droplet with ambient RNA
- **Doublets**: Two cells stuck together in one droplet
- **Dying cells**: Cells that were stressed or dying during processing

### How to Identify Bad Cells

We use three main metrics:

| Metric | What It Measures | Too Low | Too High |
|---|---|---|---|
| **n_genes_by_counts** | Number of genes detected | Empty droplet | Doublet |
| **total_counts** | Total RNA molecules | Empty droplet | Doublet |
| **pct_counts_mt** | % mitochondrial genes | — | Dying cell |

**Why mitochondrial genes?** When a cell is dying, its outer membrane breaks, and cytoplasmic RNA leaks out. But mitochondria (the cell's power plants) are tougher, so their RNA stays. A dying cell has mostly mitochondrial RNA left.

### The Code

```python
import scanpy as sc
import numpy as np
import matplotlib.pyplot as plt

# Load data
adata = sc.read_h5ad("data/tutorial_dataset.h5ad")

# Calculate QC metrics
# First, identify mitochondrial genes (they start with 'MT-' in human)
adata.var['mt'] = adata.var_names.str.startswith('MT-')
# For our simulated data, we'll mark a few genes as "mitochondrial"
# In real data, this happens naturally
adata.var['mt'] = False
adata.var.loc[adata.var_names[:10], 'mt'] = True

sc.pp.calculate_qc_metrics(
    adata, 
    qc_vars=['mt'],
    percent_top=None,
    log1p=False,
    inplace=True
)

# Visualize QC metrics
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].hist(adata.obs['n_genes_by_counts'], bins=50, edgecolor='black')
axes[0].set_xlabel('Number of genes')
axes[0].set_ylabel('Number of cells')
axes[0].set_title('Genes per cell')
axes[0].axvline(x=200, color='red', linestyle='--', label='Min threshold')
axes[0].legend()

axes[1].hist(adata.obs['total_counts'], bins=50, edgecolor='black')
axes[1].set_xlabel('Total counts')
axes[1].set_ylabel('Number of cells')
axes[1].set_title('Counts per cell')

axes[2].hist(adata.obs['pct_counts_mt'], bins=50, edgecolor='black')
axes[2].set_xlabel('% mitochondrial')
axes[2].set_ylabel('Number of cells')
axes[2].set_title('Mitochondrial fraction')
axes[2].axvline(x=20, color='red', linestyle='--', label='Max threshold')
axes[2].legend()

plt.tight_layout()
plt.savefig('figures/qc_metrics.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: figures/qc_metrics.png")
```

### Apply QC Filters

```python
print(f"Before QC: {adata.shape[0]} cells")

# Filter cells
sc.pp.filter_cells(adata, min_genes=200)      # Remove cells with < 200 genes
sc.pp.filter_cells(adata, min_counts=500)      # Remove cells with < 500 total counts

# Filter genes
sc.pp.filter_genes(adata, min_cells=3)         # Remove genes found in < 3 cells

# Remove high mitochondrial cells (for real data)
# adata = adata[adata.obs['pct_counts_mt'] < 20, :].copy()

print(f"After QC: {adata.shape[0]} cells, {adata.shape[1]} genes")
```

---

## 4.3 Step 2: Highly Variable Gene (HVG) Selection

### Why Select HVGs?

Out of ~20,000 genes:
- Many genes are expressed at roughly the same level in all cells (housekeeping genes)
- These genes do not help us distinguish cell types or sample effects
- They just add noise and computational cost

**Highly Variable Genes (HVGs)** are genes whose expression varies a lot across cells. These are the informative genes — the ones that differ between cell types or conditions.

### How HVG Selection Works

The `seurat_v3` method (used in the paper):
1. For each gene, compute its variance across cells
2. Fit a curve of expected variance vs. mean expression
3. Genes with variance much higher than expected are "highly variable"
4. Select the top N (typically 2,000-5,000)

```python
# Select highly variable genes
# The paper uses n_top_genes=3000 with seurat_v3 flavor
sc.pp.highly_variable_genes(
    adata,
    n_top_genes=3000,           # Keep top 3000 most variable genes
    flavor='seurat_v3',         # Method used in the paper
    subset=False                # Don't subset yet — we want to visualize first
)

# How many HVGs were selected?
print(f"Highly variable genes: {adata.var['highly_variable'].sum()}")
print(f"Non-variable genes: {(~adata.var['highly_variable']).sum()}")

# Visualize
sc.pl.highly_variable_genes(adata)
plt.savefig('figures/hvg_selection.png', dpi=150, bbox_inches='tight')
print("Saved: figures/hvg_selection.png")

# NOW subset to only HVGs
adata = adata[:, adata.var['highly_variable']].copy()
print(f"After HVG selection: {adata.shape[0]} cells, {adata.shape[1]} genes")
```

---

## 4.4 Step 3: Save Raw Counts (IMPORTANT!)

**This is the most common mistake beginners make.** scvi-tools (and MrVI) needs **raw integer counts**. But we also need normalized data for visualization. The solution: store raw counts separately.

```python
# IMPORTANT: Save raw counts BEFORE any normalization
# MrVI will use these raw counts for training
adata.layers['counts'] = adata.X.copy()

print("Raw counts saved to adata.layers['counts']")
print(f"Example raw counts (first 5 cells, first 5 genes):")
print(adata.layers['counts'][:5, :5].toarray() if hasattr(adata.layers['counts'], 'toarray') else adata.layers['counts'][:5, :5])
```

---

## 4.5 Step 4: Normalization and Log Transform (For Visualization Only)

```python
# Normalize each cell to have the same total count
# This corrects for different sequencing depths
sc.pp.normalize_total(adata, target_sum=1e4)

# Log transform: log(1 + x)
# This stabilizes variance — highly expressed genes don't dominate
sc.pp.log1p(adata)

# Now adata.X contains normalized, log-transformed data (for visualization)
# adata.layers['counts'] still has the raw counts (for MrVI)

print("Example normalized values (first 5 cells, first 5 genes):")
print(adata.X[:5, :5].toarray() if hasattr(adata.X, 'toarray') else adata.X[:5, :5])
```

### Why Log Transform?

Without log transform:
- Gene A has 10,000 counts, Gene B has 10 counts
- A small change in Gene A (10,000 → 10,100) is not biologically important
- A doubling of Gene B (10 → 20) IS biologically important
- But the absolute change in A (100) is much larger than B (10)

With log transform:
- log(10000) = 9.21, log(10100) = 9.22 → small change
- log(10) = 2.30, log(20) = 3.00 → larger change (correctly!)

---

## 4.6 Step 5: Dimensionality Reduction & Visualization

Now let us look at our data to understand its structure before running MrVI.

```python
# Step 1: PCA (Principal Component Analysis)
# Reduce from 3000 genes to 50 principal components
sc.tl.pca(adata, svd_solver='arpack', n_comps=50)

# Step 2: Build a neighborhood graph
# Find the 15 nearest neighbors for each cell in PCA space
sc.pp.neighbors(adata, n_neighbors=15, n_pcs=50)

# Step 3: UMAP (for visualization)
sc.tl.umap(adata)

# Step 4: Leiden clustering (find cell groups)
sc.tl.leiden(adata, resolution=0.5)

# Now visualize!
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Plot 1: Color by cell type
sc.pl.umap(adata, color='cell_type', ax=axes[0], show=False, title='Cell Types')

# Plot 2: Color by sample
sc.pl.umap(adata, color='sample', ax=axes[1], show=False, title='Samples', legend_loc='none')

# Plot 3: Color by batch
sc.pl.umap(adata, color='batch', ax=axes[2], show=False, title='Batch')

plt.tight_layout()
plt.savefig('figures/umap_before_mrvi.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: figures/umap_before_mrvi.png")
```

### What to Look For in the UMAP

| Pattern | What It Means |
|---|---|
| Clear separated clusters | Different cell types are distinguishable (good!) |
| Cells from different samples mixed within clusters | Samples are well-integrated (good, but might hide sample effects) |
| Cells separated by batch | Batch effects are present (MrVI should fix this) |
| Samples forming subclusters within cell types | Sample-specific biology exists (this is what MrVI will quantify!) |

---

## 4.7 Checking Sample Balance

Before running MrVI, it helps to check how samples are distributed across cell types:

```python
# Cross-tabulation of samples vs cell types
ct_sample_counts = adata.obs.groupby(['cell_type', 'sample']).size().unstack(fill_value=0)
print("Cells per cell type per sample:")
print(ct_sample_counts)

# Visualize
fig, ax = plt.subplots(figsize=(12, 6))
ct_sample_counts.plot(kind='bar', stacked=True, ax=ax, legend=False)
ax.set_xlabel('Cell Type')
ax.set_ylabel('Number of Cells')
ax.set_title('Sample Distribution Across Cell Types')
plt.tight_layout()
plt.savefig('figures/sample_distribution.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: figures/sample_distribution.png")
```

---

## 4.8 The Complete Preprocessing Script

Here is everything together in one runnable script:

```python
"""
Complete preprocessing pipeline for MrVI tutorial.
Run this script to preprocess the data for Days 5-10.

Usage:
    python scripts/day04_preprocess.py
"""
import scanpy as sc
import numpy as np
import os

# --- Settings ---
N_TOP_GENES = 3000
MIN_GENES = 200
MIN_COUNTS = 500
MIN_CELLS = 3

# --- Load Data ---
print("Loading data...")
adata = sc.read_h5ad("data/tutorial_dataset.h5ad")
print(f"Raw data: {adata.shape[0]} cells x {adata.shape[1]} genes")

# --- Quality Control ---
print("\nRunning quality control...")
sc.pp.filter_cells(adata, min_genes=MIN_GENES)
sc.pp.filter_cells(adata, min_counts=MIN_COUNTS)
sc.pp.filter_genes(adata, min_cells=MIN_CELLS)
print(f"After QC: {adata.shape[0]} cells x {adata.shape[1]} genes")

# --- HVG Selection ---
print(f"\nSelecting top {N_TOP_GENES} highly variable genes...")
sc.pp.highly_variable_genes(adata, n_top_genes=N_TOP_GENES, flavor='seurat_v3', subset=True)
print(f"After HVG: {adata.shape[0]} cells x {adata.shape[1]} genes")

# --- Save Raw Counts ---
print("\nSaving raw counts to layers['counts']...")
adata.layers['counts'] = adata.X.copy()

# --- Normalize for Visualization ---
print("Normalizing and log-transforming (for visualization only)...")
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

# --- Dimensionality Reduction ---
print("Running PCA...")
sc.tl.pca(adata, svd_solver='arpack', n_comps=50)

print("Building neighbor graph...")
sc.pp.neighbors(adata, n_neighbors=15, n_pcs=50)

print("Computing UMAP...")
sc.tl.umap(adata)

print("Running Leiden clustering...")
sc.tl.leiden(adata, resolution=0.5)

# --- Save ---
os.makedirs("data", exist_ok=True)
adata.write("data/preprocessed_dataset.h5ad")
print(f"\nPreprocessed data saved to data/preprocessed_dataset.h5ad")
print(f"Final shape: {adata.shape[0]} cells x {adata.shape[1]} genes")
print(f"Layers: {list(adata.layers.keys())}")
print(f"Obs columns: {list(adata.obs.columns)}")
print(f"\nPreprocessing complete!")
```

---

## 4.9 Summary of Day 4

| Step | What We Did | Why |
|---|---|---|
| QC Filtering | Removed low-quality cells and rare genes | Bad cells corrupt the model |
| HVG Selection | Kept top 3,000 variable genes | Informative genes only, reduce noise |
| Save raw counts | Stored counts in `layers['counts']` | MrVI needs raw counts as input |
| Normalize + Log | For visualization and exploration | Humans need normalized data to look at |
| PCA + UMAP | Reduced dimensions for visualization | See the structure in the data |
| Leiden clustering | Found cell groups automatically | Understand cell type composition |

### Key Takeaway

**MrVI eats raw counts.** Always keep raw integer counts available. The normalization and log transform are only for YOUR eyes (visualization and exploration), not for the model.

---

## What is Next?

Tomorrow (Day 5), we dive into the MrVI architecture itself — how the neural network is structured, what the encoder and decoder do, and what makes MrVI special compared to a standard VAE.

---

[← Day 3](day03_setup_and_data.md) | [Day 5 →](day05_architecture.md)
