# Day 8: Extracting & Visualizing Results

Today we harvest the fruits of training! We will extract latent representations, visualize them, and understand what MrVI learned.

---

## 8.1 Loading the Trained Model

```python
"""
Day 8: Extract and visualize MrVI results.

Usage:
    python scripts/day08_visualize.py
"""

import scanpy as sc
import scvi
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, fcluster
import os
import warnings
warnings.filterwarnings('ignore')

os.makedirs('figures', exist_ok=True)

# Load the trained model
print("Loading trained model...")
model = scvi.external.MRVI.load("models/mrvi_trained")
adata = model.adata
print(f"Model loaded: {adata.shape[0]} cells, {adata.shape[1]} genes")
```

---

## 8.2 Extracting the Two Latent Spaces

MrVI's key feature is its TWO latent representations. Let us extract both:

```python
# ============================================================
# Extract u (sample-UNaware representation)
# ============================================================
print("\nExtracting u representation (sample-unaware)...")
adata.obsm["X_mrvi_u"] = model.get_latent_representation(give_z=False)
print(f"  u shape: {adata.obsm['X_mrvi_u'].shape}")
# Shape: (n_cells, n_latent_u) e.g., (10000, 5)

# ============================================================
# Extract z (sample-AWARE representation)
# ============================================================
print("Extracting z representation (sample-aware)...")
adata.obsm["X_mrvi_z"] = model.get_latent_representation(give_z=True)
print(f"  z shape: {adata.obsm['X_mrvi_z'].shape}")
# Shape: (n_cells, n_latent) e.g., (10000, 30)
```

### What Are u and z?

| | u (sample-unaware) | z (sample-aware) |
|---|---|---|
| **Dimension** | Small (5-10) | Larger (30) |
| **Captures** | Cell type / state | Cell type + sample-specific effects |
| **Batch effects** | Removed | Removed |
| **Sample effects** | Removed | Preserved |
| **Best for** | Clustering cell types | Comparing samples |

---

## 8.3 Visualizing u: The Cell-Type Map

The u representation should give us clean cell-type clusters, regardless of which sample a cell came from:

```python
# Compute UMAP from u representation
print("\nComputing UMAP from u representation...")
sc.pp.neighbors(adata, use_rep="X_mrvi_u", key_added="mrvi_u")
sc.tl.umap(adata, neighbors_key="mrvi_u")

# Store UMAP coordinates
adata.obsm["X_umap_u"] = adata.obsm["X_umap"].copy()

# Plot u space
fig, axes = plt.subplots(1, 3, figsize=(20, 6))

# Color by cell type — should see clear clusters!
sc.pl.embedding(adata, basis="umap_u", color="cell_type", 
                ax=axes[0], show=False, title="u space: Cell Types")

# Color by sample — should be MIXED within clusters!
sc.pl.embedding(adata, basis="umap_u", color="sample",
                ax=axes[1], show=False, title="u space: Samples", legend_loc="none")

# Color by batch — should also be MIXED (batch corrected!)
sc.pl.embedding(adata, basis="umap_u", color="batch",
                ax=axes[2], show=False, title="u space: Batch")

plt.tight_layout()
plt.savefig('figures/umap_u_space.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: figures/umap_u_space.png")
```

### What to Expect

**Good u space:**
- Clear cell-type clusters (T cells together, B cells together, etc.)
- Cells from different samples are **mixed** within clusters
- Cells from different batches are **mixed** within clusters
- This means MrVI successfully removed both batch and sample effects

**Bad u space:**
- Samples form separate clusters → sample effects not removed
- Batches form separate clusters → batch effects not removed
- No cell-type structure → model hasn't converged

---

## 8.4 Visualizing z: The Sample-Aware Map

The z representation preserves sample-specific biology:

```python
# Compute UMAP from z representation
print("\nComputing UMAP from z representation...")
sc.pp.neighbors(adata, use_rep="X_mrvi_z", key_added="mrvi_z")
sc.tl.umap(adata, neighbors_key="mrvi_z")
adata.obsm["X_umap_z"] = adata.obsm["X_umap"].copy()

# Plot z space
fig, axes = plt.subplots(1, 3, figsize=(20, 6))

# Color by cell type
sc.pl.embedding(adata, basis="umap_z", color="cell_type",
                ax=axes[0], show=False, title="z space: Cell Types")

# Color by sample — may see some sample-specific subclusters!
sc.pl.embedding(adata, basis="umap_z", color="sample",
                ax=axes[1], show=False, title="z space: Samples", legend_loc="none")

# Color by batch — should still be mixed (batch corrected)
sc.pl.embedding(adata, basis="umap_z", color="batch",
                ax=axes[2], show=False, title="z space: Batch")

plt.tight_layout()
plt.savefig('figures/umap_z_space.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: figures/umap_z_space.png")
```

### What to Expect in z Space

- **Cell types** are still separated (z includes cell-type information)
- **Samples** may form subclusters within cell types (sample effects preserved!)
- **Batches** are still mixed (batch effects removed)

---

## 8.5 Comparing u and z: Side by Side

```python
fig, axes = plt.subplots(2, 3, figsize=(20, 12))

# Top row: u space
sc.pl.embedding(adata, basis="umap_u", color="cell_type",
                ax=axes[0,0], show=False, title="u: Cell Types")
sc.pl.embedding(adata, basis="umap_u", color="sample",
                ax=axes[0,1], show=False, title="u: Samples", legend_loc="none")
sc.pl.embedding(adata, basis="umap_u", color="batch",
                ax=axes[0,2], show=False, title="u: Batch")

# Bottom row: z space
sc.pl.embedding(adata, basis="umap_z", color="cell_type",
                ax=axes[1,0], show=False, title="z: Cell Types")
sc.pl.embedding(adata, basis="umap_z", color="sample",
                ax=axes[1,1], show=False, title="z: Samples", legend_loc="none")
sc.pl.embedding(adata, basis="umap_z", color="batch",
                ax=axes[1,2], show=False, title="z: Batch")

axes[0,0].set_ylabel('u (sample-unaware)', fontsize=14, fontweight='bold')
axes[1,0].set_ylabel('z (sample-aware)', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('figures/u_vs_z_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: figures/u_vs_z_comparison.png")
```

---

## 8.6 Integration Metrics: Did Batch Correction Work?

We can quantify how well MrVI integrated the data across batches:

```python
from sklearn.metrics import silhouette_score

# Subsample for speed
n_sub = min(5000, adata.shape[0])
idx = np.random.choice(adata.shape[0], n_sub, replace=False)

results = {}

# u space metrics
u_sub = adata.obsm["X_mrvi_u"][idx]
results['u_celltype_silhouette'] = silhouette_score(u_sub, adata.obs['cell_type'].values[idx])
results['u_batch_silhouette'] = silhouette_score(u_sub, adata.obs['batch'].values[idx])
results['u_sample_silhouette'] = silhouette_score(u_sub, adata.obs['sample'].values[idx])

# z space metrics
z_sub = adata.obsm["X_mrvi_z"][idx]
results['z_celltype_silhouette'] = silhouette_score(z_sub, adata.obs['cell_type'].values[idx])
results['z_batch_silhouette'] = silhouette_score(z_sub, adata.obs['batch'].values[idx])
results['z_sample_silhouette'] = silhouette_score(z_sub, adata.obs['sample'].values[idx])

print("\n=== Integration Metrics (Silhouette Score) ===")
print(f"{'Metric':<35} {'u space':<12} {'z space':<12}")
print("-" * 60)
print(f"{'Cell type separation':<35} {results['u_celltype_silhouette']:<12.3f} {results['z_celltype_silhouette']:<12.3f}")
print(f"{'Batch mixing (lower=better)':<35} {results['u_batch_silhouette']:<12.3f} {results['z_batch_silhouette']:<12.3f}")
print(f"{'Sample mixing (u) / structure (z)':<35} {results['u_sample_silhouette']:<12.3f} {results['z_sample_silhouette']:<12.3f}")

print("\nInterpretation:")
print("  - High cell type silhouette → cell types well separated (GOOD)")
print("  - Low batch silhouette → batches well mixed (GOOD)")
print("  - u: Low sample silhouette → samples mixed (EXPECTED)")
print("  - z: Higher sample silhouette → sample effects preserved (EXPECTED)")
```

---

## 8.7 Sample Embeddings: How Does MrVI See Patients?

MrVI learns an embedding for each sample. Let us visualize how samples relate to each other:

```python
# If the model has sample embeddings accessible
# We can extract the learned sample representations

# Method: Use the average z per sample as a sample-level representation
sample_embeddings = {}
for sample in adata.obs['sample'].unique():
    mask = adata.obs['sample'] == sample
    sample_embeddings[sample] = adata.obsm['X_mrvi_z'][mask].mean(axis=0)

sample_embed_df = pd.DataFrame(sample_embeddings).T
sample_embed_df.columns = [f'z_{i}' for i in range(sample_embed_df.shape[1])]

# Compute sample-sample distances
from sklearn.metrics import pairwise_distances
sample_distances = pairwise_distances(sample_embed_df.values, metric='euclidean')
sample_dist_df = pd.DataFrame(
    sample_distances, 
    index=sample_embed_df.index, 
    columns=sample_embed_df.index
)

# Plot heatmap
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(sample_dist_df, cmap='viridis_r', ax=ax, square=True)
ax.set_title('Sample-Sample Distances (from average z)')
plt.tight_layout()
plt.savefig('figures/sample_distances_heatmap.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: figures/sample_distances_heatmap.png")
```

---

## 8.8 Cell-Type-Specific Sample Analysis

This is where MrVI really shines. Let us look at how samples differ **within each cell type**:

```python
fig, axes = plt.subplots(2, 2, figsize=(16, 14))

cell_types = adata.obs['cell_type'].unique()[:4]

for idx, ct in enumerate(cell_types):
    row, col = idx // 2, idx % 2
    ax = axes[row, col]
    
    # Get cells of this type
    mask = adata.obs['cell_type'] == ct
    ct_data = adata[mask]
    
    # Compute average z per sample for this cell type
    sample_z = {}
    for sample in ct_data.obs['sample'].unique():
        s_mask = ct_data.obs['sample'] == sample
        sample_z[sample] = ct_data.obsm['X_mrvi_z'][s_mask].mean(axis=0)
    
    if len(sample_z) < 2:
        continue
        
    z_matrix = np.array(list(sample_z.values()))
    dists = pairwise_distances(z_matrix, metric='euclidean')
    
    sns.heatmap(
        pd.DataFrame(dists, index=list(sample_z.keys()), columns=list(sample_z.keys())),
        cmap='viridis_r', ax=ax, square=True,
        cbar_kws={'label': 'Distance'}
    )
    ax.set_title(f'{ct}', fontsize=14, fontweight='bold')

plt.suptitle('Sample Distances by Cell Type', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('figures/celltype_specific_distances.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: figures/celltype_specific_distances.png")
```

### What This Tells Us

Different cell types may show **different patterns of sample similarity**:
- In T cells, Samples 1-8 might be similar (Group A)
- In B cells, Samples 1-4 and 9-12 might be similar (different Group A)
- This reveals **cell-type-specific** sample heterogeneity that global methods miss!

---

## 8.9 Hierarchical Clustering of Samples

We can use the distance matrices to hierarchically cluster samples:

```python
from scipy.cluster.hierarchy import dendrogram, linkage

fig, axes = plt.subplots(1, len(cell_types), figsize=(5*len(cell_types), 6))
if len(cell_types) == 1:
    axes = [axes]

for idx, ct in enumerate(cell_types):
    ax = axes[idx]
    
    mask = adata.obs['cell_type'] == ct
    ct_data = adata[mask]
    
    sample_z = {}
    for sample in sorted(ct_data.obs['sample'].unique()):
        s_mask = ct_data.obs['sample'] == sample
        if s_mask.sum() > 0:
            sample_z[sample] = ct_data.obsm['X_mrvi_z'][s_mask].mean(axis=0)
    
    if len(sample_z) < 3:
        continue
    
    z_matrix = np.array(list(sample_z.values()))
    dists = pairwise_distances(z_matrix, metric='euclidean')
    condensed = squareform(dists)
    Z = linkage(condensed, method='ward')
    
    dendrogram(Z, labels=list(sample_z.keys()), ax=ax, leaf_rotation=90)
    ax.set_title(f'{ct}', fontsize=12, fontweight='bold')
    ax.set_ylabel('Distance')

plt.suptitle('Hierarchical Clustering of Samples by Cell Type', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/sample_dendrograms.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: figures/sample_dendrograms.png")
```

---

## 8.10 Summary of Day 8

| What We Did | What It Shows |
|---|---|
| Extracted u representation | Clean cell-type map (batch + sample corrected) |
| Extracted z representation | Cell-type map with sample-specific biology |
| UMAP of u | Cell types cluster, batches/samples mixed |
| UMAP of z | Cell types cluster, sample effects visible |
| Integration metrics | Quantified batch correction quality |
| Sample distance heatmaps | Which samples are similar/different |
| Cell-type-specific distances | How samples differ within each cell type |
| Hierarchical clustering | Automatic grouping of samples per cell type |

### Key Insight

The **same samples** may cluster **differently** depending on which cell type you look at. This is the central finding enabled by MrVI — and it is something pseudobulk and other methods struggle to reveal.

---

## What is Next?

Tomorrow (Day 9), we go deeper: computing cell-level counterfactual distances, performing differential expression between sample groups, and testing metadata associations.

---

[← Day 7](day07_training.md) | [Day 9 →](day09_advanced_analysis.md)
