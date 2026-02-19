# Day 7: Sample Distances (Which Samples Are Similar?)

## Overview

Today we will:
1. Compute local sample distances (MrVI's killer feature!)
2. Create sample distance heatmaps per cell type
3. Understand what these distances mean biologically
4. Compare sample relationships across cell types

---

## 1. What Are Local Sample Distances?

This is MrVI's most powerful feature. Here's the idea:

**Traditional approach**: Compare sample A to sample B by averaging all cells.
- Problem: This mixes different cell types together. Heart muscle cells and immune cells are averaged.

**MrVI approach**: Compare sample A to sample B **separately for each cell type**.
- For each heart muscle cell: "How would this cell look if it were in sample A vs sample B?"
- Average these differences across all heart muscle cells
- Result: A distance specific to heart muscle cells!

```
Traditional:  distance(Sample_A, Sample_B) = one number (mixes all cell types)

MrVI:         distance(Sample_A, Sample_B, for heart cells)    = number 1
              distance(Sample_A, Sample_B, for immune cells)   = number 2
              distance(Sample_A, Sample_B, for fibroblasts)    = number 3
              → Different cell types may show different patterns!
```

---

## 2. Computing Sample Distances (Code)

```python
# ============================================================
# Day 7: Computing Local Sample Distances with MrVI
# ============================================================

import scvi
import scanpy as sc
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import pandas as pd
import anndata
import xarray as xr
import warnings
warnings.filterwarnings('ignore')

scvi.settings.seed = 42

# Assumes model and adata are loaded from Day 5/6
# If not, reload:
# adata = anndata.read_h5ad('data/heart_atlas_preprocessed.h5ad')
# from scvi.external import MRVI
# MRVI.setup_anndata(adata, sample_key='sample', batch_key='donor',
#                    labels_key='cell_type', backend='torch')
# model = MRVI.load('models/mrvi_heart_atlas', adata=adata)

# ─────────────────────────────────────────────────────────
# STEP 1: Compute local sample distances
# ─────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 1: Computing Local Sample Distances")
print("=" * 60)
print("This may take a few minutes...")

# groupby='cell_type' means: compute distances separately per cell type
# keep_cell=False means: average over cells within each cell type
sample_distances = model.get_local_sample_distances(
    adata,
    groupby=['cell_type'],  # Compute per cell type
    keep_cell=False,         # Average over cells
    batch_size=256,
    normalize_distances=True,  # Normalize for comparability
)

print(f"\nResult type: {type(sample_distances)}")
print(f"Dataset contents: {list(sample_distances.data_vars)}")
```

### Understanding the Output

The result is an `xarray.Dataset` - a labeled multi-dimensional array:

```python
# What's in the result?
print("\nDimensions:")
for dim, size in sample_distances.dims.items():
    print(f"  {dim}: {size}")

# The key variable is 'cell_type' (or similar)
# It has dimensions: (cell_type, sample_x, sample_y)
# Each entry = distance between sample_x and sample_y FOR that cell type
```

---

## 3. Visualize Sample Distances Per Cell Type

```python
# ─────────────────────────────────────────────────────────
# STEP 2: Create distance heatmaps per cell type
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2: Visualizing Sample Distances")
print("=" * 60)

# Get the distance matrix
# We need to extract the right variable from the xarray Dataset
dist_var = list(sample_distances.data_vars)[0]
dist_data = sample_distances[dist_var]

# Get sample and donor info for annotation
sample_to_donor = adata.obs.groupby('sample')['donor'].first().to_dict()
sample_to_gender = adata.obs.groupby('sample')['gender'].first().to_dict()

# Let's focus on donor-level distances (average samples per donor)
# First, let's check what cell types we have
if 'cell_type' in dist_data.dims:
    cell_types = dist_data.coords['cell_type'].values
    print(f"  Cell types available: {list(cell_types)}")
else:
    print("  Checking available dimensions:", dist_data.dims)

# Create heatmaps for top cell types
top_cell_types = ['Ventricular_Cardiomyocyte', 'Endothelial', 'Fibroblast',
                  'Myeloid', 'Lymphoid', 'Pericytes']

fig, axes = plt.subplots(2, 3, figsize=(24, 16))

for idx, ct in enumerate(top_cell_types):
    ax = axes[idx // 3, idx % 3]
    try:
        if 'cell_type' in dist_data.dims:
            ct_dist = dist_data.sel(cell_type=ct).values
        else:
            ct_dist = dist_data.values
        
        # Create a condensed version by donor
        donors = sorted(adata.obs['donor'].unique())
        donor_dist = np.zeros((len(donors), len(donors)))
        
        samples = dist_data.coords['sample_x'].values if 'sample_x' in dist_data.coords else []
        
        if len(samples) > 0:
            for i, d1 in enumerate(donors):
                for j, d2 in enumerate(donors):
                    s1_mask = [s for s in samples if sample_to_donor.get(s) == d1]
                    s2_mask = [s for s in samples if sample_to_donor.get(s) == d2]
                    if len(s1_mask) > 0 and len(s2_mask) > 0:
                        if 'cell_type' in dist_data.dims:
                            vals = dist_data.sel(cell_type=ct, sample_x=s1_mask, sample_y=s2_mask).values
                        else:
                            vals = dist_data.sel(sample_x=s1_mask, sample_y=s2_mask).values
                        donor_dist[i, j] = np.nanmean(vals)
        
            im = ax.imshow(donor_dist, cmap='viridis', aspect='auto')
            ax.set_xticks(range(len(donors)))
            ax.set_xticklabels(donors, rotation=45, fontsize=8)
            ax.set_yticks(range(len(donors)))
            ax.set_yticklabels(donors, fontsize=8)
            plt.colorbar(im, ax=ax, shrink=0.8)
        
        ax.set_title(f'{ct}', fontsize=12, fontweight='bold')
    except Exception as e:
        ax.text(0.5, 0.5, f'Error: {str(e)[:50]}', transform=ax.transAxes,
                ha='center', fontsize=8)
        ax.set_title(f'{ct} (error)', fontsize=12)

plt.suptitle('MrVI Local Sample Distances by Cell Type\n(Darker = More Similar, Brighter = More Different)',
             fontsize=16)
plt.tight_layout()
plt.savefig('figures/day07_sample_distances_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved figures/day07_sample_distances_heatmap.png")
```

---

## 4. What Do These Heatmaps Tell Us?

### Reading the Heatmap

```
         Donor1  Donor2  Donor3  Donor4
Donor1   [ 0.0   0.3     0.8     0.2 ]
Donor2   [ 0.3   0.0     0.7     0.4 ]
Donor3   [ 0.8   0.7     0.0     0.9 ]
Donor4   [ 0.2   0.4     0.9     0.0 ]

Reading: Donor3 is VERY different from all others (high distances)
         Donor1 and Donor4 are similar (low distance of 0.2)
```

### Key Biological Questions These Answer

1. **Do male and female hearts differ?**
   - If male donors cluster together and female donors cluster together in the heatmap, then yes!

2. **Does age matter?**
   - If older donors (70-75) are far from younger donors (40-45), age affects cells

3. **Is the effect the same across cell types?**
   - If heart muscle cells show big male/female differences but immune cells don't, the effect is cell-type specific

4. **Which heart region matters most?**
   - Sample distances can reveal if LV (left ventricle) samples are very different from RA (right atrium) samples

---

## 5. Get Local Sample Representations

Besides distances, MrVI can give us the actual sample-specific representations:

```python
# ─────────────────────────────────────────────────────────
# STEP 3: Get local sample representations
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3: Local Sample Representations")
print("=" * 60)

# This gives the sample-specific representation for each cell
# Shape: (cells, samples, latent_dim)
sample_rep = model.get_local_sample_representation(adata, batch_size=256)

print(f"  Shape: {sample_rep.shape}")
print(f"  Dimensions: {sample_rep.dims}")
print(f"\n  This tells us: for each cell and each sample,")
print(f"  what would the cell's representation look like in that sample?")
```

### What This Means

For cell #42 (a heart muscle cell from Donor D6):
- `sample_rep[42, "D6_LV", :]` = how this cell actually looks (in its real sample)
- `sample_rep[42, "H3_RV", :]` = how this cell WOULD look if it were in Donor H3's right ventricle
- The DIFFERENCE between these tells us what's different between the two samples for this cell type

---

## 6. Hierarchical Clustering of Samples

```python
# ─────────────────────────────────────────────────────────
# STEP 4: Hierarchical clustering of donors
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4: Hierarchical Clustering")
print("=" * 60)

from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform

# Pick a cell type for clustering
ct = 'Ventricular_Cardiomyocyte'
donors = sorted(adata.obs['donor'].unique())

# Build donor distance matrix (averaged across samples)
samples = dist_data.coords['sample_x'].values if 'sample_x' in dist_data.coords else []
donor_dist = np.zeros((len(donors), len(donors)))

if len(samples) > 0:
    for i, d1 in enumerate(donors):
        for j, d2 in enumerate(donors):
            s1_mask = [s for s in samples if sample_to_donor.get(s) == d1]
            s2_mask = [s for s in samples if sample_to_donor.get(s) == d2]
            if len(s1_mask) > 0 and len(s2_mask) > 0:
                try:
                    if 'cell_type' in dist_data.dims:
                        vals = dist_data.sel(cell_type=ct, sample_x=s1_mask, sample_y=s2_mask).values
                    else:
                        vals = dist_data.sel(sample_x=s1_mask, sample_y=s2_mask).values
                    donor_dist[i, j] = np.nanmean(vals)
                except:
                    pass

    # Make symmetric
    donor_dist = (donor_dist + donor_dist.T) / 2
    np.fill_diagonal(donor_dist, 0)

    # Hierarchical clustering
    condensed = squareform(donor_dist)
    Z = linkage(condensed, method='ward')

    fig, ax = plt.subplots(1, 1, figsize=(12, 6))

    # Color labels by gender
    gender_colors = {'Male': 'steelblue', 'Female': 'salmon'}
    donor_genders = [adata.obs[adata.obs['donor']==d]['gender'].iloc[0] for d in donors]
    label_colors = [gender_colors.get(g, 'black') for g in donor_genders]

    dendro = dendrogram(Z, labels=donors, ax=ax, leaf_rotation=45)

    # Color x-axis labels
    xlabels = ax.get_xticklabels()
    for lbl in xlabels:
        donor_name = lbl.get_text()
        idx = donors.index(donor_name) if donor_name in donors else None
        if idx is not None:
            lbl.set_color(label_colors[idx])
            lbl.set_fontweight('bold')
            lbl.set_fontsize(11)

    ax.set_ylabel('Distance', fontsize=12)
    ax.set_title(f'Hierarchical Clustering of Donors\n(Based on {ct} MrVI Distances)\nBlue=Male, Red=Female',
                 fontsize=14)
    plt.tight_layout()
    plt.savefig('figures/day07_donor_dendrogram.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved figures/day07_donor_dendrogram.png")
```

### Interpreting the Dendrogram

```
                    ┌──── D1 (Male, 40-45)
               ┌────┤
               │    └──── D4 (Male, 50-55)
          ┌────┤
          │    │    ┌──── H2 (Female, 55-60)
          │    └────┤
          │         └──── H3 (Female, 60-65)
     ─────┤
          │         ┌──── D6 (Male, 70-75)
          │    ┌────┤
          │    │    └──── D7 (Male, 65-70)
          └────┤
               │    ┌──── H6 (Female, 65-70)
               └────┤
                    └──── H7 (Female, 60-65)
```

If you see males and females clustering separately, it means gender affects heart cell gene expression. If young and old cluster separately, age matters.

---

## 7. Compare Distance Patterns Across Cell Types

```python
# ─────────────────────────────────────────────────────────
# STEP 5: Cross-cell-type comparison
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5: Cross-Cell-Type Distance Comparison")
print("=" * 60)

# For each pair of donors, compare their distance in different cell types
# This answers: "Are donor effects consistent across cell types?"

cell_types_to_compare = ['Ventricular_Cardiomyocyte', 'Endothelial', 'Fibroblast', 'Myeloid']

ct_distances = {}
for ct in cell_types_to_compare:
    dist_matrix = np.zeros((len(donors), len(donors)))
    for i, d1 in enumerate(donors):
        for j, d2 in enumerate(donors):
            s1_mask = [s for s in samples if sample_to_donor.get(s) == d1]
            s2_mask = [s for s in samples if sample_to_donor.get(s) == d2]
            if len(s1_mask) > 0 and len(s2_mask) > 0:
                try:
                    if 'cell_type' in dist_data.dims:
                        vals = dist_data.sel(cell_type=ct, sample_x=s1_mask, sample_y=s2_mask).values
                    else:
                        vals = dist_data.sel(sample_x=s1_mask, sample_y=s2_mask).values
                    dist_matrix[i, j] = np.nanmean(vals)
                except:
                    pass
    ct_distances[ct] = dist_matrix

# Correlate distance patterns between cell types
from itertools import combinations

print("\n  Correlation of donor distance patterns between cell types:")
print("  " + "-" * 50)
for ct1, ct2 in combinations(cell_types_to_compare, 2):
    # Get upper triangle (unique pairs)
    mask = np.triu_indices(len(donors), k=1)
    d1 = ct_distances[ct1][mask]
    d2 = ct_distances[ct2][mask]
    corr = np.corrcoef(d1, d2)[0, 1]
    print(f"  {ct1:30s} vs {ct2:30s}: r = {corr:.3f}")

print("\n  High correlation = same donors are different in both cell types")
print("  Low correlation = different donors matter for different cell types")
```

---

## Summary of Day 7

Today you learned:
- **Local sample distances** are MrVI's unique feature: comparing samples PER CELL TYPE
- We computed distance matrices for each cell type
- **Heatmaps** show which donors are similar/different
- **Dendrograms** reveal hierarchical grouping of donors
- **Cross-cell-type comparison** shows if donor effects are consistent

Key insight: The same two donors might be very similar in heart muscle cells but very different in immune cells. This is information you can ONLY get from MrVI!

Tomorrow we dive into differential expression: which specific genes differ between conditions.

---

**Previous: [Day 6 - Latent Representations](DAY_06_Latent_Representations.md)** | **Next: [Day 8 - Differential Expression](DAY_08_Differential_Expression.md)**
