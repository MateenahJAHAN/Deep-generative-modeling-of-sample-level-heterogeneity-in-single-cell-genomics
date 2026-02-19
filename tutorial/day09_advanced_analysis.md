# Day 9: Advanced Analysis — Sample Distances & Differential Expression

Today we use MrVI's most powerful features: computing cell-specific sample distances, finding differentially expressed genes, and testing associations with metadata.

---

## 9.1 Counterfactual Sample Representations

This is MrVI's killer feature. For **every cell**, we ask: "What would this cell's z look like if it were in each possible sample?"

### The Concept

```
Cell_42 is from Sample_05 (Crohn's patient)

MrVI asks:
  "What if Cell_42 was in Sample_01 (healthy)?"     → z^(1)
  "What if Cell_42 was in Sample_02 (healthy)?"     → z^(2)
  ...
  "What if Cell_42 was in Sample_05 (its real sample)?" → z^(5)
  ...
  "What if Cell_42 was in Sample_16 (Crohn's)?"    → z^(16)

Each z^(s) is a 30-dimensional vector.
We now have a 16 × 30 matrix FOR THIS SINGLE CELL.
```

### The Code

```python
"""
Day 9: Advanced MrVI analysis.

Usage:
    python scripts/day09_analysis.py
"""

import scanpy as sc
import scvi
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from sklearn.metrics import pairwise_distances
import os
import warnings
warnings.filterwarnings('ignore')

os.makedirs('figures', exist_ok=True)

# Load model
print("Loading model...")
model = scvi.external.MRVI.load("models/mrvi_trained")
adata = model.adata
print(f"Loaded: {adata.shape[0]} cells")

# ============================================================
# STEP 1: Compute local sample representations
# ============================================================
print("\n=== Computing counterfactual sample representations ===")
print("For each cell, computing what its z would be in every sample...")
print("This may take a few minutes...")

# This returns: (n_cells, n_samples, n_latent)
# For each cell, we get its z representation under every possible sample
cell_sample_reps = model.get_local_sample_representation(adata, batch_size=256)

print(f"Shape: {cell_sample_reps.shape}")
print(f"  - {cell_sample_reps.shape[0]} cells")
print(f"  - {cell_sample_reps.shape[1]} samples")
print(f"  - {cell_sample_reps.shape[2]} latent dimensions")
```

### Understanding the Output

The output is a 3D array:

```
cell_sample_reps[cell_i, sample_j, :] = 
    "The z representation of cell i IF it were in sample j"

Example:
    cell_sample_reps[42, 5, :]  = z of cell 42 in its real sample (5)
    cell_sample_reps[42, 0, :]  = z of cell 42 in sample 0 (counterfactual!)
    cell_sample_reps[42, 15, :] = z of cell 42 in sample 15 (counterfactual!)
```

---

## 9.2 Computing Cell-Specific Sample Distance Matrices

Now we compute how different each pair of samples looks FROM THE PERSPECTIVE of each cell:

```python
# ============================================================
# STEP 2: Compute sample-sample distances for each cell
# ============================================================
print("\n=== Computing cell-specific sample distances ===")

n_cells = cell_sample_reps.shape[0]
n_samples = cell_sample_reps.shape[1]

# For large datasets, subsample cells
max_cells = 2000
if n_cells > max_cells:
    cell_idx = np.random.choice(n_cells, max_cells, replace=False)
    cell_reps_sub = cell_sample_reps[cell_idx]
    adata_sub = adata[cell_idx]
else:
    cell_reps_sub = cell_sample_reps
    adata_sub = adata
    cell_idx = np.arange(n_cells)

# Compute pairwise distances for each cell
cell_distances = np.zeros((len(cell_idx), n_samples, n_samples))
for i in range(len(cell_idx)):
    cell_distances[i] = pairwise_distances(
        cell_reps_sub[i], metric='euclidean'
    )

print(f"Distance matrices shape: {cell_distances.shape}")
print(f"  - {cell_distances.shape[0]} cells (subsampled)")
print(f"  - {cell_distances.shape[1]} × {cell_distances.shape[2]} sample-sample distance matrix per cell")
```

---

## 9.3 Cell-Type-Specific Distance Matrices

The real power: computing distances separately for each cell type.

```python
# ============================================================
# STEP 3: Average distances by cell type
# ============================================================
print("\n=== Cell-type-specific sample distances ===")

sample_names = sorted(adata.obs['sample'].unique())
cell_types = sorted(adata_sub.obs['cell_type'].unique())

ct_distances = {}
for ct in cell_types:
    mask = adata_sub.obs['cell_type'].values == ct
    if mask.sum() < 10:
        continue
    ct_dist = cell_distances[mask].mean(axis=0)
    ct_distances[ct] = ct_dist
    print(f"  {ct}: averaged over {mask.sum()} cells")

# Plot cell-type-specific distance matrices
n_ct = len(ct_distances)
fig, axes = plt.subplots(1, n_ct, figsize=(6*n_ct, 5))
if n_ct == 1:
    axes = [axes]

for idx, (ct, dist_matrix) in enumerate(ct_distances.items()):
    ax = axes[idx]
    sns.heatmap(
        pd.DataFrame(dist_matrix, index=sample_names, columns=sample_names),
        cmap='YlOrRd', ax=ax, square=True,
        cbar_kws={'label': 'Distance', 'shrink': 0.8}
    )
    ax.set_title(f'{ct}', fontsize=14, fontweight='bold')

plt.suptitle('Cell-Type-Specific Sample Distance Matrices', fontsize=16, y=1.02)
plt.tight_layout()
plt.savefig('figures/celltype_distance_matrices.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: figures/celltype_distance_matrices.png")
```

---

## 9.4 Sample Stratification: Finding Patient Groups

Using the distance matrices, we can cluster samples into groups — separately for each cell type:

```python
# ============================================================
# STEP 4: Hierarchical clustering of samples per cell type
# ============================================================
print("\n=== Sample stratification by cell type ===")

fig, axes = plt.subplots(2, max(1, n_ct), figsize=(6*max(1, n_ct), 10))
if n_ct == 1:
    axes = axes.reshape(2, 1)

for idx, (ct, dist_matrix) in enumerate(ct_distances.items()):
    # Dendrogram
    ax_dendro = axes[0, idx] if n_ct > 1 else axes[0, 0]
    condensed = squareform(dist_matrix, checks=False)
    # Clip negative values from numerical precision
    condensed = np.maximum(condensed, 0)
    Z = linkage(condensed, method='ward')
    dendrogram(Z, labels=sample_names, ax=ax_dendro, leaf_rotation=90)
    ax_dendro.set_title(f'{ct} — Dendrogram', fontweight='bold')
    ax_dendro.set_ylabel('Distance')
    
    # Cluster assignment (cut into 2 groups)
    clusters = fcluster(Z, t=2, criterion='maxclust')
    
    # Ordered heatmap
    ax_heat = axes[1, idx] if n_ct > 1 else axes[1, 0]
    order = np.argsort(clusters)
    ordered_dist = dist_matrix[np.ix_(order, order)]
    ordered_names = [sample_names[i] for i in order]
    sns.heatmap(
        pd.DataFrame(ordered_dist, index=ordered_names, columns=ordered_names),
        cmap='YlOrRd', ax=ax_heat, square=True,
        cbar_kws={'shrink': 0.8}
    )
    ax_heat.set_title(f'{ct} — Ordered by Cluster', fontweight='bold')
    
    print(f"\n  {ct} cluster assignments:")
    for s, c in zip(sample_names, clusters):
        print(f"    {s}: Group {c}")

plt.tight_layout()
plt.savefig('figures/sample_stratification.png', dpi=150, bbox_inches='tight')
plt.show()
print("\nSaved: figures/sample_stratification.png")
```

### Interpreting Sample Stratification

This analysis reveals:
- **Which samples form natural groups** within each cell type
- Whether the groups correspond to **known metadata** (disease status, treatment, etc.)
- **Cell-type-specific patient subtypes** that global methods miss

---

## 9.5 Metadata Association Testing

Now we test whether sample-level metadata (e.g., disease status) is associated with the sample distances:

```python
# ============================================================
# STEP 5: Associate sample clusters with metadata
# ============================================================
print("\n=== Metadata association ===")

# Create sample-level metadata
# In real data, this comes from clinical records
sample_meta = adata.obs.groupby('sample').first()[['batch']].copy()
# Add a hypothetical "condition" column
sample_meta['condition'] = ['Healthy' if int(s.split('_')[1]) < 8 else 'Disease' 
                            for s in sample_meta.index]
print("Sample metadata:")
print(sample_meta)

# Test association between sample clusters and condition
from scipy.stats import fisher_exact, chi2_contingency

for ct, dist_matrix in ct_distances.items():
    condensed = squareform(dist_matrix, checks=False)
    condensed = np.maximum(condensed, 0)
    Z = linkage(condensed, method='ward')
    clusters = fcluster(Z, t=2, criterion='maxclust')
    
    cluster_df = pd.DataFrame({
        'sample': sample_names,
        'cluster': clusters,
        'condition': [sample_meta.loc[s, 'condition'] if s in sample_meta.index else 'Unknown'
                      for s in sample_names]
    })
    
    # Contingency table
    ct_table = pd.crosstab(cluster_df['cluster'], cluster_df['condition'])
    print(f"\n  {ct}:")
    print(f"  Contingency table:")
    print(ct_table.to_string().replace('\n', '\n  '))
    
    if ct_table.shape == (2, 2):
        odds_ratio, p_value = fisher_exact(ct_table)
        print(f"  Fisher's exact test: odds ratio = {odds_ratio:.2f}, p = {p_value:.4f}")
        if p_value < 0.05:
            print(f"  *** SIGNIFICANT association with condition! ***")
    else:
        chi2, p_value, dof, expected = chi2_contingency(ct_table)
        print(f"  Chi-squared test: chi2 = {chi2:.2f}, p = {p_value:.4f}")
```

---

## 9.6 Differential Expression Analysis

MrVI can help identify genes that differ between sample groups for specific cell types:

```python
# ============================================================
# STEP 6: Differential expression between sample groups
# ============================================================
print("\n=== Differential expression analysis ===")

def differential_expression_between_groups(adata, group1_samples, group2_samples, 
                                            cell_type=None, n_top=20):
    """
    Find genes differentially expressed between two groups of samples.
    
    Parameters
    ----------
    adata : AnnData
        The data with raw counts in layers['counts']
    group1_samples : list
        Sample IDs in group 1
    group2_samples : list
        Sample IDs in group 2
    cell_type : str, optional
        If given, restrict to this cell type
    n_top : int
        Number of top DE genes to return
    """
    # Subset to cell type if specified
    if cell_type is not None:
        mask = adata.obs['cell_type'] == cell_type
        sub = adata[mask].copy()
    else:
        sub = adata.copy()
    
    # Create group labels
    sub.obs['de_group'] = 'Other'
    sub.obs.loc[sub.obs['sample'].isin(group1_samples), 'de_group'] = 'Group1'
    sub.obs.loc[sub.obs['sample'].isin(group2_samples), 'de_group'] = 'Group2'
    sub = sub[sub.obs['de_group'] != 'Other'].copy()
    
    if sub.obs['de_group'].value_counts().min() < 10:
        print(f"  Too few cells for DE analysis in {cell_type}")
        return None
    
    # Use normalized data for DE (Wilcoxon rank-sum test)
    sc.tl.rank_genes_groups(sub, groupby='de_group', method='wilcoxon',
                            reference='Group1', key_added='de_results')
    
    # Extract results
    results = sc.get.rank_genes_groups_df(sub, group='Group2', key='de_results')
    results = results.sort_values('pvals_adj')
    
    return results.head(n_top)

# Define sample groups (e.g., based on clustering results)
group1 = [f"Sample_{i:02d}" for i in range(8)]   # Samples 0-7
group2 = [f"Sample_{i:02d}" for i in range(8, 16)]  # Samples 8-15

print(f"Group 1: {group1}")
print(f"Group 2: {group2}")

# Run DE for each cell type
for ct in cell_types:
    print(f"\n--- Top DE genes in {ct} ---")
    de_results = differential_expression_between_groups(
        adata, group1, group2, cell_type=ct, n_top=10
    )
    if de_results is not None:
        print(de_results[['names', 'logfoldchanges', 'pvals_adj']].to_string(index=False))
```

---

## 9.7 Visualizing DE Genes

```python
# ============================================================
# STEP 7: Visualize top DE genes
# ============================================================

# Volcano plot for one cell type
ct_of_interest = cell_types[0]
de_all = differential_expression_between_groups(
    adata, group1, group2, cell_type=ct_of_interest, n_top=1000
)

if de_all is not None:
    fig, ax = plt.subplots(figsize=(10, 7))
    
    de_all['neg_log_pval'] = -np.log10(de_all['pvals_adj'].clip(lower=1e-300))
    
    # Color by significance
    significant = (de_all['pvals_adj'] < 0.05) & (de_all['logfoldchanges'].abs() > 0.5)
    
    ax.scatter(
        de_all.loc[~significant, 'logfoldchanges'],
        de_all.loc[~significant, 'neg_log_pval'],
        c='gray', alpha=0.3, s=5, label='Not significant'
    )
    ax.scatter(
        de_all.loc[significant, 'logfoldchanges'],
        de_all.loc[significant, 'neg_log_pval'],
        c='red', alpha=0.5, s=10, label='Significant'
    )
    
    # Label top genes
    top_genes = de_all.head(5)
    for _, row in top_genes.iterrows():
        ax.annotate(row['names'], (row['logfoldchanges'], row['neg_log_pval']),
                    fontsize=8, ha='center', va='bottom')
    
    ax.set_xlabel('Log2 Fold Change')
    ax.set_ylabel('-log10(adjusted p-value)')
    ax.set_title(f'Differential Expression: {ct_of_interest}\nGroup 1 vs Group 2')
    ax.axhline(y=-np.log10(0.05), color='blue', linestyle='--', alpha=0.5)
    ax.axvline(x=0.5, color='blue', linestyle='--', alpha=0.5)
    ax.axvline(x=-0.5, color='blue', linestyle='--', alpha=0.5)
    ax.legend()
    
    plt.tight_layout()
    plt.savefig('figures/volcano_plot.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved: figures/volcano_plot.png")
```

---

## 9.8 The VENDI Score: Diversity of Sample Representations

The paper uses the **VENDI score** to quantify how diverse the sample representations are. Higher VENDI = more diverse sample effects.

```python
# ============================================================
# STEP 8: Compute diversity metrics
# ============================================================
print("\n=== Diversity of sample representations ===")

for ct in cell_types:
    mask = adata_sub.obs['cell_type'].values == ct
    if mask.sum() < 10:
        continue
    
    # Average distance for this cell type
    avg_dist = cell_distances[mask].mean(axis=0)
    
    # Compute mean pairwise distance as a simple diversity metric
    upper_tri = avg_dist[np.triu_indices_from(avg_dist, k=1)]
    mean_dist = upper_tri.mean()
    std_dist = upper_tri.std()
    
    print(f"  {ct}: mean distance = {mean_dist:.4f} ± {std_dist:.4f}")
```

---

## 9.9 Exporting Results

Save all the analysis results for further use:

```python
# ============================================================
# STEP 9: Save all results
# ============================================================
print("\n=== Saving results ===")

# Save the AnnData with all embeddings
adata.write("data/mrvi_results.h5ad")
print("Saved: data/mrvi_results.h5ad")

# Save distance matrices
np.save("data/cell_sample_distances.npy", cell_distances)
print("Saved: data/cell_sample_distances.npy")

# Save cell-type-specific distances
for ct, dist in ct_distances.items():
    np.save(f"data/distances_{ct}.npy", dist)
    print(f"Saved: data/distances_{ct}.npy")

print("\nAll results saved! Ready for Day 10.")
```

---

## 9.10 Summary of Day 9

| Analysis | What It Reveals | Output |
|---|---|---|
| **Counterfactual representations** | What each cell would look like in every sample | 3D array (cells × samples × dims) |
| **Cell-specific distances** | How different samples look from each cell's perspective | Distance matrices per cell |
| **Cell-type distances** | Sample-level differences for each cell type | Heatmaps per cell type |
| **Sample stratification** | Natural groupings of samples per cell type | Dendrograms, cluster assignments |
| **Metadata association** | Whether clusters align with known covariates | Statistical tests (Fisher/Chi-squared) |
| **Differential expression** | Genes driving sample differences per cell type | Gene lists with p-values |
| **Diversity metrics** | How heterogeneous the sample effects are | VENDI scores |

### The Big Takeaway

MrVI reveals that **the same disease affects different cell types differently**. Two patients might look identical in their T cells but very different in their monocytes. This level of resolution is impossible with bulk methods and difficult with standard single-cell approaches.

---

## What is Next?

Tomorrow (Day 10), we put it all together: reproducing key figures from the paper, comparing MrVI to baselines, and extending the analysis to your own data.

---

[← Day 8](day08_results.md) | [Day 10 →](day10_reproduce_and_next.md)
