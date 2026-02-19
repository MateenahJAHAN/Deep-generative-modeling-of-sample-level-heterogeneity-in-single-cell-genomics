# Day 9: Differential Abundance and Advanced Analysis

## Overview

Today we will:
1. Run differential abundance analysis (which cell types change between conditions?)
2. Compute normalized gene expression
3. Explore outlier cell-sample pairs
4. Understand MrVI's quality metrics (ELBO, etc.)

---

## 1. What Is Differential Abundance?

While differential EXPRESSION asks "which GENES differ?", differential ABUNDANCE asks "which CELL TYPES are more or less common?"

### Example

```
                     Male Donors        Female Donors
Heart Muscle Cells:  30% of cells  vs   25% of cells
Immune Cells:        5% of cells   vs   10% of cells   ← Big difference!
Fibroblasts:         15% of cells  vs   14% of cells

Conclusion: Female donors have MORE immune cells in the heart!
```

### Why MrVI Is Better for This

Traditional approach: Count cells per type in each group.
- Problem: This doesn't account for the fact that we sequence different numbers of cells per sample.
- Problem: Cell type proportions are compositional (if one goes up, others must go down).

MrVI approach: Uses the generative model to estimate abundance changes while accounting for these issues.

---

## 2. Running Differential Abundance (Code)

```python
# ============================================================
# Day 9: Advanced Analysis with MrVI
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

# Assumes model and adata are loaded from previous days

# ─────────────────────────────────────────────────────────
# STEP 1: Differential Abundance Analysis
# ─────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 1: Differential Abundance (Gender)")
print("=" * 60)

# Run differential abundance for gender
da_results = model.differential_abundance(
    adata,
    sample_cov_keys=["gender"],
    batch_size=128,
)

print(f"  DA results type: {type(da_results)}")
print(f"  Variables: {list(da_results.data_vars)}")
print(f"  Dimensions: {dict(da_results.dims)}")
```

### What the Results Tell Us

```python
# ─────────────────────────────────────────────────────────
# STEP 2: Interpret abundance results
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2: Interpreting Abundance Results")
print("=" * 60)

# The DA results show how cell composition changes with each covariate
for var_name in da_results.data_vars:
    print(f"\n  {var_name}:")
    data = da_results[var_name]
    print(f"    Shape: {data.shape}")
    print(f"    Dims: {data.dims}")
    
    if len(data.shape) <= 2:
        print(f"    Values (sample):")
        vals = data.values.flatten()
        for i, v in enumerate(vals[:20]):
            print(f"      [{i}]: {v:.4f}")
```

---

## 3. Visualize Cell Type Abundance Changes

```python
# ─────────────────────────────────────────────────────────
# STEP 3: Plot abundance changes
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3: Visualizing Abundance Changes")
print("=" * 60)

# Alternative approach: compute proportions directly from the data
# and compare between groups

cell_type_props = {}
for gender in ['Male', 'Female']:
    mask = adata.obs['gender'] == gender
    props = adata.obs[mask]['cell_type'].value_counts(normalize=True)
    cell_type_props[gender] = props

# Create comparison DataFrame
prop_df = pd.DataFrame(cell_type_props).fillna(0)
prop_df['difference'] = prop_df['Male'] - prop_df['Female']
prop_df['log2_ratio'] = np.log2((prop_df['Male'] + 0.001) / (prop_df['Female'] + 0.001))
prop_df = prop_df.sort_values('log2_ratio')

print("\nCell Type Proportions:")
print(f"{'Cell Type':30s} {'Male':>8s} {'Female':>8s} {'Log2 Ratio':>10s}")
print("-" * 60)
for ct in prop_df.index:
    print(f"{ct:30s} {prop_df.loc[ct, 'Male']:8.3f} {prop_df.loc[ct, 'Female']:8.3f} {prop_df.loc[ct, 'log2_ratio']:10.3f}")

# Plot
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Bar chart of proportions
x = np.arange(len(prop_df))
width = 0.35

axes[0].barh(x - width/2, prop_df['Male'], width, label='Male', color='steelblue', alpha=0.8)
axes[0].barh(x + width/2, prop_df['Female'], width, label='Female', color='salmon', alpha=0.8)
axes[0].set_yticks(x)
axes[0].set_yticklabels(prop_df.index, fontsize=9)
axes[0].set_xlabel('Proportion of Cells', fontsize=11)
axes[0].set_title('Cell Type Proportions by Gender', fontsize=13)
axes[0].legend(fontsize=11)

# Log2 ratio plot
colors = ['salmon' if v < 0 else 'steelblue' for v in prop_df['log2_ratio']]
axes[1].barh(prop_df.index, prop_df['log2_ratio'], color=colors, alpha=0.8)
axes[1].axvline(x=0, color='black', linestyle='-', linewidth=0.5)
axes[1].set_xlabel('Log2(Male/Female) Ratio', fontsize=11)
axes[1].set_title('Cell Type Enrichment\n← More in Female | More in Male →', fontsize=13)

plt.tight_layout()
plt.savefig('figures/day09_differential_abundance.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n  Saved figures/day09_differential_abundance.png")
```

---

## 4. Normalized Gene Expression

MrVI can give us **normalized** gene expression that accounts for technical effects:

```python
# ─────────────────────────────────────────────────────────
# STEP 4: Get Normalized Expression
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4: Normalized Gene Expression")
print("=" * 60)

# Get denoised/normalized expression from MrVI
# This removes technical noise while preserving biological signal
norm_expr = model.get_normalized_expression(
    adata,
    return_mean=True,  # Average over posterior samples
)

print(f"  Normalized expression shape: {norm_expr.shape}")
print(f"  Original data shape: {adata.X.shape}")

# Store in AnnData
adata.layers['mrvi_normalized'] = norm_expr

# Compare raw vs normalized for a specific gene
gene = 'NPPA'  # Natriuretic peptide - important heart gene
if gene in adata.var_names:
    gene_idx = list(adata.var_names).index(gene)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Raw counts
    raw_vals = adata.X[:, gene_idx]
    if hasattr(raw_vals, 'toarray'):
        raw_vals = raw_vals.toarray().flatten()
    axes[0].hist(raw_vals, bins=50, color='steelblue', alpha=0.7, edgecolor='white')
    axes[0].set_xlabel(f'{gene} Expression', fontsize=11)
    axes[0].set_ylabel('Number of Cells', fontsize=11)
    axes[0].set_title(f'{gene} - Raw Counts', fontsize=13)
    
    # MrVI normalized
    norm_vals = norm_expr[:, gene_idx]
    axes[1].hist(norm_vals, bins=50, color='coral', alpha=0.7, edgecolor='white')
    axes[1].set_xlabel(f'{gene} Expression (Normalized)', fontsize=11)
    axes[1].set_ylabel('Number of Cells', fontsize=11)
    axes[1].set_title(f'{gene} - MrVI Normalized', fontsize=13)
    
    plt.suptitle(f'Raw vs MrVI-Normalized Expression for {gene}', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'figures/day09_raw_vs_normalized_{gene}.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved figures/day09_raw_vs_normalized_{gene}.png")
else:
    print(f"  Gene {gene} not in HVGs. Try another gene.")
    print(f"  Available genes (first 20): {list(adata.var_names[:20])}")
```

### Why Normalized Expression Is Useful

| Aspect | Raw Counts | MrVI Normalized |
|--------|-----------|-----------------|
| Zeros | Many (dropout) | Filled in (denoised) |
| Library size | Variable across cells | Accounted for |
| Batch effects | Present | Removed |
| Biological signal | Mixed with noise | Preserved |
| Use for | Input to models | Visualization, downstream analysis |

---

## 5. Model Quality Assessment

```python
# ─────────────────────────────────────────────────────────
# STEP 5: Model Quality Metrics
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5: Model Quality Assessment")
print("=" * 60)

# Get reconstruction error
print("\nComputing reconstruction error...")
recon_error = model.get_reconstruction_error(adata)
print(f"  Reconstruction error: {recon_error}")

# Get ELBO (Evidence Lower BOund)
print("\nComputing ELBO...")
elbo = model.get_elbo(adata)
print(f"  ELBO: {elbo:.2f}")
print(f"  (Lower = better fit, but too low might mean overfitting)")

# Get marginal log-likelihood
print("\nComputing marginal log-likelihood...")
try:
    mll = model.get_marginal_ll(adata, n_mc_samples=100)
    print(f"  Marginal LL: {mll:.2f}")
except Exception as e:
    print(f"  Could not compute marginal LL: {e}")

# Training summary
print("\n\nTraining Summary:")
print(f"  Epochs trained: {len(model.history['train_loss_epoch'])}")
print(f"  Final training loss: {model.history['train_loss_epoch'].values[-1][0]:.2f}")
if 'validation_loss' in model.history:
    print(f"  Final validation loss: {model.history['validation_loss'].values[-1][0]:.2f}")
```

### Interpreting Quality Metrics

| Metric | What It Means | Good Sign |
|--------|--------------|-----------|
| **Reconstruction Error** | How well model recreates original data | Lower = better |
| **ELBO** | Combined reconstruction + regularization | Lower = better |
| **Marginal LL** | How likely the data is under the model | Higher = better |
| **Train-Val Gap** | Difference between train and validation loss | Small gap = no overfitting |

---

## 6. Per-Donor Analysis

```python
# ─────────────────────────────────────────────────────────
# STEP 6: Donor-Specific Analysis
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 6: Per-Donor Cell Type Composition")
print("=" * 60)

# Create a heatmap of cell type proportions per donor
ct_by_donor = pd.crosstab(
    adata.obs['donor'],
    adata.obs['cell_type'],
    normalize='index'  # Normalize to proportions
)

# Add metadata
donor_meta = adata.obs.groupby('donor').agg({
    'gender': 'first',
    'age_group': 'first'
}).reset_index()

# Sort by age
ct_by_donor = ct_by_donor.loc[donor_meta.sort_values('age_group')['donor']]

fig, ax = plt.subplots(1, 1, figsize=(14, 8))
im = ax.imshow(ct_by_donor.values, cmap='YlOrRd', aspect='auto')

ax.set_xticks(range(len(ct_by_donor.columns)))
ax.set_xticklabels(ct_by_donor.columns, rotation=45, ha='right', fontsize=9)
ax.set_yticks(range(len(ct_by_donor.index)))

# Create y-labels with metadata
ylabels = []
for donor in ct_by_donor.index:
    meta = donor_meta[donor_meta['donor'] == donor].iloc[0]
    ylabels.append(f"{donor} ({meta['gender']}, {meta['age_group']})")
ax.set_yticklabels(ylabels, fontsize=9)

plt.colorbar(im, ax=ax, label='Proportion', shrink=0.8)
ax.set_title('Cell Type Composition per Donor\n(Sorted by Age)', fontsize=14)

# Add text annotations
for i in range(len(ct_by_donor.index)):
    for j in range(len(ct_by_donor.columns)):
        val = ct_by_donor.values[i, j]
        if val > 0.05:
            ax.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=7,
                   color='white' if val > 0.2 else 'black')

plt.tight_layout()
plt.savefig('figures/day09_donor_composition.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved figures/day09_donor_composition.png")
```

---

## 7. Batch Representation Analysis

```python
# ─────────────────────────────────────────────────────────
# STEP 7: Batch Effects Analysis
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 7: Checking Batch Effect Correction")
print("=" * 60)

# Get batch representations
batch_rep = model.get_batch_representation(adata)
print(f"  Batch representation shape: {batch_rep.shape}")

# Compare embeddings before and after batch correction
# The u embedding should mix batches well (batch-corrected)
from sklearn.metrics import silhouette_score

u = model.get_latent_representation(give_z=False)

# Batch silhouette score (lower = better batch mixing)
subsample = np.random.choice(len(adata), min(5000, len(adata)), replace=False)
batch_sil = silhouette_score(u[subsample], adata.obs['donor'].values[subsample])
print(f"\n  Batch (donor) silhouette in u: {batch_sil:.3f}")
print(f"  (Closer to 0 = better batch mixing = good!)")

# Cell type silhouette score (higher = better separation)
ct_sil = silhouette_score(u[subsample], adata.obs['cell_type'].values[subsample])
print(f"  Cell type silhouette in u: {ct_sil:.3f}")
print(f"  (Higher = better cell type separation = good!)")

print(f"\n  Ideal: Low batch silhouette + High cell type silhouette")
print(f"  This means: Cell types separate well, but batches are mixed = correct!")
```

---

## 8. Comparing with Standard Approaches

```python
# ─────────────────────────────────────────────────────────
# STEP 8: Compare MrVI with simple approaches
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 8: MrVI vs Simple Approaches")
print("=" * 60)

# Do simple DE: Wilcoxon test on raw data
# (This is what people did before MrVI)

adata_simple = adata.copy()
sc.pp.normalize_total(adata_simple, target_sum=1e4)
sc.pp.log1p(adata_simple)

# Wilcoxon test for cardiomyocytes
cm_mask = adata_simple.obs['cell_type'] == 'Ventricular_Cardiomyocyte'
adata_cm = adata_simple[cm_mask].copy()

sc.tl.rank_genes_groups(adata_cm, groupby='gender', method='wilcoxon')

print("\n  Simple Wilcoxon Test - Top DE genes (Male vs Female) in Cardiomyocytes:")
print(f"  {'Gene':20s} {'Score':>10s} {'P-value':>12s}")
print(f"  {'-'*45}")

result = adata_cm.uns['rank_genes_groups']
for i in range(10):
    gene = result['names'][i][0]
    score = result['scores'][i][0]
    pval = result['pvals'][i][0]
    print(f"  {gene:20s} {score:10.3f} {pval:12.2e}")

print("\n  Note: The simple approach treats each cell independently.")
print("  MrVI accounts for the sample structure (cells from the same")
print("  sample are not independent). This gives more reliable results.")

del adata_simple, adata_cm
```

---

## Summary of Day 9

Today you learned:
- **Differential abundance**: which cell types are more/less common between conditions
- **Normalized expression**: MrVI's denoised, batch-corrected gene expression
- **Model quality metrics**: ELBO, reconstruction error, marginal log-likelihood
- **Per-donor composition**: visualizing how cell types vary across donors
- **Batch correction quality**: MrVI successfully removes batch effects
- **MrVI vs simple approaches**: MrVI accounts for sample structure, giving more reliable results

Tomorrow is the final day: we'll put everything together and reproduce the paper's key results!

---

**Previous: [Day 8 - Differential Expression](DAY_08_Differential_Expression.md)** | **Next: [Day 10 - Putting It All Together](DAY_10_Putting_It_All_Together.md)**
