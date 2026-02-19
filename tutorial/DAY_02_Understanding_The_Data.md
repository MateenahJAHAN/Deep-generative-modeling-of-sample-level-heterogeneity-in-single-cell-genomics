# Day 2: Understanding the Data (What Are We Working With?)

## Overview

Today we will:
1. Load the Heart Cell Atlas dataset
2. Understand every column and row
3. Visualize the raw data
4. Understand what AnnData is

---

## 1. What Is AnnData? (The Data Container)

In single-cell genomics, we use a special data format called **AnnData** (Annotated Data). Think of it like a super-powered spreadsheet:

```
                    Gene1   Gene2   Gene3   ... Gene26662
Cell_1              5       0       12      ... 0
Cell_2              0       3       0       ... 7
Cell_3              8       0       0       ... 0
...
Cell_18641          0       1       4       ... 2
```

But AnnData also stores:
- **obs** (observations = cells): Information about each cell (which donor, cell type, age, etc.)
- **var** (variables = genes): Information about each gene
- **uns** (unstructured): Random extra info (like color palettes)
- **obsm** (observation matrices): Things like UMAP coordinates
- **layers**: Alternative versions of the main data (e.g., raw counts, normalized data)

### Visual Representation

```
AnnData Object:
┌─────────────────────────────────────────────────┐
│                                                 │
│   .X  = Main data matrix (18641 cells × 26662 genes)  │
│                                                 │
│   .obs = Cell metadata (18641 rows)             │
│          - donor, cell_type, age_group, etc.    │
│                                                 │
│   .var = Gene metadata (26662 rows)             │
│          - gene IDs, counts, etc.               │
│                                                 │
│   .uns = Unstructured data                      │
│          - color palettes, etc.                 │
│                                                 │
└─────────────────────────────────────────────────┘
```

---

## 2. Loading the Data (Code)

```python
# ============================================================
# Day 2: Loading and Exploring the Heart Cell Atlas
# ============================================================

import scvi
import scanpy as sc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
scvi.settings.seed = 42

# Download the Heart Cell Atlas (subsampled to ~20k cells)
# This downloads automatically the first time you run it
adata = scvi.data.heart_cell_atlas_subsampled()

# Let's see what we got
print("=" * 60)
print("OUR DATASET")
print("=" * 60)
print(adata)
print()

# This tells us:
# - 18,641 cells (rows)
# - 26,662 genes (columns)
# - 18 metadata columns about cells (obs)
# - 9 metadata columns about genes (var)
```

**Output:**
```
AnnData object with n_obs × n_vars = 18641 × 26662
    obs: 'NRP', 'age_group', 'cell_source', 'cell_type', 'donor', 'gender',
         'n_counts', 'n_genes', 'percent_mito', 'percent_ribo', 'region',
         'sample', 'scrublet_score', 'source', 'type', 'version',
         'cell_states', 'Used'
```

---

## 3. Understanding Each Metadata Column

```python
# Let's look at the cell metadata (obs)
print("CELL METADATA COLUMNS:")
print("-" * 40)
for col in adata.obs.columns:
    n_unique = adata.obs[col].nunique()
    print(f"  {col:25s} -> {n_unique} unique values")
```

Here's what each column means:

| Column | Meaning | Example Values |
|--------|---------|---------------|
| `NRP` | Part of a specific study? | Yes, No |
| `age_group` | Age range of donor | 40-45, 50-55, 60-65, 65-70, 70-75 |
| `cell_source` | How cells were isolated | Nuclei, CD45+, Cells |
| `cell_type` | Type of cell | Ventricular_Cardiomyocyte, Endothelial, Fibroblast |
| `donor` | Which person | D1, D2, ..., D7, H2, H3, ..., H7 |
| `gender` | Biological sex | Male, Female |
| `n_counts` | Total RNA molecules detected in that cell | Numbers (higher = more data) |
| `n_genes` | Number of different genes detected | Numbers |
| `percent_mito` | % of mitochondrial genes (quality metric) | 0-100 |
| `percent_ribo` | % of ribosomal genes | 0-100 |
| `region` | Heart region | LV (left ventricle), RV, LA, RA, AX (apex), SP (septum) |
| `sample` | Unique sample ID | Combination of donor + region |
| `source` | Sequencing method | Nuclei, CD45+, Cells |
| `cell_states` | Fine-grained cell state | vCM1, EC1_cap, FB1, etc. |

---

## 4. Exploring the Cell Types

```python
# What cell types do we have?
print("\n" + "=" * 60)
print("CELL TYPES IN OUR DATA")
print("=" * 60)
cell_type_counts = adata.obs['cell_type'].value_counts()
for ct, count in cell_type_counts.items():
    pct = count / len(adata) * 100
    bar = "█" * int(pct / 2)
    print(f"  {ct:30s} {count:5d} cells ({pct:5.1f}%) {bar}")
```

**Output:**
```
CELL TYPES IN OUR DATA
  Ventricular_Cardiomyocyte       5307 cells (28.5%) ██████████████
  Endothelial                     4109 cells (22.0%) ███████████
  Pericytes                       3204 cells (17.2%) ████████
  Fibroblast                      2446 cells (13.1%) ██████
  Atrial_Cardiomyocyte            1009 cells ( 5.4%) ██
  Myeloid                          957 cells ( 5.1%) ██
  Lymphoid                         653 cells ( 3.5%) █
  Smooth_muscle_cells              641 cells ( 3.4%) █
  Neuronal                         153 cells ( 0.8%)
  Adipocytes                       145 cells ( 0.8%)
  Mesothelial                       17 cells ( 0.1%)
```

### What Are These Cell Types?

- **Ventricular Cardiomyocyte**: Heart muscle cells from the ventricles (main pumping chambers) - the MOST common
- **Endothelial**: Cells that line blood vessels
- **Pericytes**: Cells that wrap around blood vessels, providing support
- **Fibroblast**: Cells that make connective tissue (the "scaffolding" of the heart)
- **Atrial Cardiomyocyte**: Heart muscle cells from the atria (upper chambers)
- **Myeloid**: Immune cells (macrophages, monocytes)
- **Lymphoid**: Other immune cells (T cells, B cells, NK cells)
- **Smooth muscle cells**: Cells in blood vessel walls that control vessel diameter
- **Neuronal**: Nerve cells in the heart
- **Adipocytes**: Fat cells
- **Mesothelial**: Cells that line the outside of the heart

---

## 5. Exploring the Donors

```python
# Who are our donors?
print("\n" + "=" * 60)
print("DONORS IN OUR DATA")
print("=" * 60)

donor_info = adata.obs.groupby('donor').agg({
    'gender': 'first',
    'age_group': 'first',
    'cell_type': 'count'
}).rename(columns={'cell_type': 'n_cells'})
donor_info = donor_info.sort_values('n_cells', ascending=False)

print(donor_info.to_string())
print(f"\nTotal donors: {len(donor_info)}")
print(f"Male: {(donor_info['gender'] == 'Male').sum()}")
print(f"Female: {(donor_info['gender'] == 'Female').sum()}")
```

---

## 6. What Does the Raw Data Look Like?

```python
# Let's peek at the actual gene expression values
print("\n" + "=" * 60)
print("RAW GENE EXPRESSION VALUES")
print("=" * 60)

# Look at first 5 cells, first 10 genes
X_subset = adata.X[:5, :10]
if hasattr(X_subset, 'toarray'):
    X_subset = X_subset.toarray()  # Convert sparse to dense

print("\nFirst 5 cells, first 10 genes:")
print(X_subset)

print(f"\nData type: {type(adata.X)}")
print(f"Data shape: {adata.X.shape}")

# Key statistics
if hasattr(adata.X, 'toarray'):
    X_dense = adata.X[:100].toarray()
else:
    X_dense = adata.X[:100]

print(f"\nMin value: {X_dense.min()}")
print(f"Max value: {X_dense.max()}")
print(f"% zeros: {(X_dense == 0).sum() / X_dense.size * 100:.1f}%")
print("\n(Most values are 0 - this is normal for single-cell data!)")
print("(This is called 'sparsity' - most genes are OFF in any given cell)")
```

### Why So Many Zeros?

Single-cell RNA-seq data is very **sparse** (lots of zeros). This happens because:

1. **Biological reason**: Not all genes are active in every cell. A heart muscle cell doesn't need genes for making antibodies.
2. **Technical reason (dropout)**: The sequencing machine fails to detect some genes even when they are active. This is called "dropout" and is a major challenge.

This is one reason why we need sophisticated models like MrVI - simple statistics don't work well with so many zeros!

---

## 7. Quick Visualization

```python
# Create a simple visualization of cell type distribution
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Plot 1: Cell types
cell_type_counts = adata.obs['cell_type'].value_counts()
axes[0].barh(cell_type_counts.index, cell_type_counts.values, color='steelblue')
axes[0].set_xlabel('Number of cells')
axes[0].set_title('Cell Types')
axes[0].invert_yaxis()

# Plot 2: Donors
donor_counts = adata.obs['donor'].value_counts()
colors = ['salmon' if adata.obs[adata.obs['donor']==d]['gender'].iloc[0]=='Female' else 'steelblue'
          for d in donor_counts.index]
axes[1].barh(donor_counts.index, donor_counts.values, color=colors)
axes[1].set_xlabel('Number of cells')
axes[1].set_title('Donors (Blue=Male, Red=Female)')
axes[1].invert_yaxis()

# Plot 3: Heart Regions
region_counts = adata.obs['region'].value_counts()
axes[2].barh(region_counts.index, region_counts.values, color='mediumseagreen')
axes[2].set_xlabel('Number of cells')
axes[2].set_title('Heart Regions')
axes[2].invert_yaxis()

plt.tight_layout()
plt.savefig('figures/day02_data_overview.png', dpi=150, bbox_inches='tight')
plt.close()
print("Figure saved to figures/day02_data_overview.png")
```

---

## 8. The Key Insight: Sample = Donor + Region

An important concept for MrVI: a **sample** is not just a donor - it's a specific combination of donor AND region:

```python
# Each "sample" is a unique donor-region combination
print("\nSamples per donor:")
samples_per_donor = adata.obs.groupby('donor')['sample'].nunique()
print(samples_per_donor.to_string())

print(f"\nTotal unique samples: {adata.obs['sample'].nunique()}")
print("\nThis means MrVI will learn how cells differ across")
print("145 different samples, not just 14 donors!")
```

This is powerful because MrVI can discover:
- Which heart regions are most different from each other
- Whether donor-level effects (age, sex) are more important than region-level effects
- How cell type composition varies by region and donor

---

## Summary of Day 2

Today you learned:
- **AnnData** is the data container (cells × genes + metadata)
- Our dataset has **18,641 cells**, **26,662 genes**, from **14 donors** and **145 samples**
- There are **11 cell types**, with heart muscle cells being the most common
- Raw data is very **sparse** (mostly zeros) - this is normal!
- A **sample** = donor + heart region, giving us 145 unique samples
- MrVI will analyze how cells differ across all these samples

Tomorrow we start preprocessing the data to prepare it for MrVI!

---

**Previous: [Day 1 - What Is This Paper About?](DAY_01_What_Is_This_Paper_About.md)** | **Next: [Day 3 - Preprocessing the Data](DAY_03_Preprocessing_The_Data.md)**
