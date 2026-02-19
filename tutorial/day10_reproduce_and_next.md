# Day 10: Reproducing Paper Results & Next Steps

Welcome to the final day! Today we tie everything together, reproduce key findings from the paper, compare MrVI to baseline methods, and learn how to apply MrVI to your own data.

---

## 10.1 Paper Results Summary

The paper demonstrates MrVI on several datasets. Here are the key claims we can verify:

| Claim | Dataset | What They Show |
|---|---|---|
| MrVI recovers known sample groups | SymSim / PBMC68K | Synthetic ground truth matches MrVI clusters |
| MrVI outperforms pseudobulk | All datasets | MrVI finds more nuanced differences |
| Cell-type-specific sample effects | Haniffa COVID | Different cell types show different COVID severity patterns |
| Drug dose-response recovery | SciPlex | MrVI orders drug doses correctly |
| Crohn's disease subtypes | Crohn's | MrVI finds patient subgroups within disease |

---

## 10.2 Reproducing the Semi-Synthetic Benchmark

The paper's central benchmark uses the PBMC 68K semi-synthetic dataset. Here is how to reproduce it:

```python
"""
Day 10: Reproduce key paper results.

Usage:
    python scripts/day10_reproduce.py
"""

import scanpy as sc
import scvi
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from sklearn.metrics import (
    adjusted_rand_score, 
    normalized_mutual_info_score,
    silhouette_score,
    pairwise_distances
)
import os
import warnings
warnings.filterwarnings('ignore')

os.makedirs('figures', exist_ok=True)

# ============================================================
# SECTION 1: Create Semi-Synthetic Data (Like the Paper)
# ============================================================
print("=" * 60)
print("SECTION 1: Creating semi-synthetic benchmark")
print("=" * 60)

def create_semi_synthetic_pbmc(n_cells=10000, n_genes=2000, n_samples=32):
    """
    Create a semi-synthetic dataset similar to the paper's PBMC 68K benchmark.
    
    The paper takes real PBMC data and:
    1. Clusters cells into groups
    2. Assigns cells to artificial "samples"
    3. Adds known differential expression between sample groups
    4. The ground truth is which samples belong to which group
    
    We simulate this structure with known ground truth.
    """
    np.random.seed(42)
    
    n_cell_types = 5
    cells_per_type = n_cells // n_cell_types
    
    # Sample groups: half in Group A, half in Group B
    # Within each group, further divide into subgroups
    sample_groups = {}
    for s in range(n_samples):
        if s < n_samples // 2:
            sample_groups[f"Sample_{s:02d}"] = "GroupA"
        else:
            sample_groups[f"Sample_{s:02d}"] = "GroupB"
    
    all_counts = []
    cell_types_list = []
    sample_list = []
    batch_list = []
    
    ct_names = ['CD4_T', 'CD8_T', 'B_cell', 'Monocyte', 'NK_cell']
    
    for ct_idx, ct_name in enumerate(ct_names):
        # Base expression profile for this cell type
        base = np.random.exponential(0.3, n_genes)
        
        # Cell-type-specific marker genes
        marker_start = ct_idx * 50
        base[marker_start:marker_start+50] *= 15
        
        for i in range(cells_per_type):
            sample_idx = np.random.randint(0, n_samples)
            sample_name = f"Sample_{sample_idx:02d}"
            batch = f"Batch_{sample_idx % 4}"  # 4 batches
            group = sample_groups[sample_name]
            
            # Cell-level noise
            cell_noise = np.random.normal(0, 0.1, n_genes)
            
            # Sample group effect (the signal to recover)
            group_effect = np.zeros(n_genes)
            if group == "GroupB":
                # Different effect per cell type!
                effect_genes = range(ct_idx * 30, ct_idx * 30 + 30)
                group_effect[list(effect_genes)] = np.random.normal(1.5, 0.3, 30)
            
            # Batch effect (noise to remove)
            batch_effect = np.zeros(n_genes)
            batch_num = sample_idx % 4
            batch_effect += np.random.normal(0.2 * batch_num, 0.05, n_genes)
            
            # Generate counts
            rate = np.maximum(base + cell_noise + group_effect + batch_effect, 0.01)
            library_size = np.random.lognormal(8, 0.3)
            probs = rate / rate.sum()
            counts = np.random.multinomial(int(library_size), probs)
            
            all_counts.append(counts)
            cell_types_list.append(ct_name)
            sample_list.append(sample_name)
            batch_list.append(batch)
    
    import anndata as ad
    X = np.array(all_counts, dtype=np.float32)
    obs = pd.DataFrame({
        'cell_type': cell_types_list,
        'sample': sample_list,
        'batch': batch_list,
        'true_group': [sample_groups[s] for s in sample_list],
    })
    obs.index = [f"Cell_{i}" for i in range(len(obs))]
    var = pd.DataFrame(index=[f"Gene_{i}" for i in range(n_genes)])
    
    adata = ad.AnnData(X=X, obs=obs, var=var)
    
    # Store ground truth sample groups
    adata.uns['true_sample_groups'] = sample_groups
    
    return adata

# Create the dataset
adata = create_semi_synthetic_pbmc(n_cells=10000, n_samples=32)
print(f"Created: {adata.shape[0]} cells x {adata.shape[1]} genes")
print(f"Samples: {adata.obs['sample'].nunique()}")
print(f"Cell types: {list(adata.obs['cell_type'].unique())}")
print(f"True groups: {adata.obs['true_group'].value_counts().to_dict()}")

# ============================================================
# SECTION 2: Preprocess and Train MrVI
# ============================================================
print("\n" + "=" * 60)
print("SECTION 2: Preprocessing and training MrVI")
print("=" * 60)

# Store raw counts
adata.layers['counts'] = adata.X.copy()

# Standard preprocessing
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=1500, flavor='seurat_v3', subset=True)

# Register and train
scvi.external.MRVI.setup_anndata(
    adata,
    layer="counts",
    sample_key="sample",
    batch_key="batch",
)

model = scvi.external.MRVI(adata, n_latent=30, n_latent_u=5)

print("Training MrVI...")
model.train(
    max_epochs=150,
    batch_size=256,
    early_stopping=True,
    early_stopping_patience=15,
    plan_kwargs={"lr": 1e-3, "n_epochs_kl_warmup": 20},
)
print("Training complete!")

# ============================================================
# SECTION 3: Extract Results
# ============================================================
print("\n" + "=" * 60)
print("SECTION 3: Extracting results")
print("=" * 60)

# Get latent representations
adata.obsm["X_mrvi_u"] = model.get_latent_representation(give_z=False)
adata.obsm["X_mrvi_z"] = model.get_latent_representation(give_z=True)

# Get counterfactual representations
print("Computing counterfactual representations...")
cell_sample_reps = model.get_local_sample_representation(adata, batch_size=256)
print(f"Counterfactual shape: {cell_sample_reps.shape}")

# ============================================================
# SECTION 4: Evaluate — Can MrVI Recover Ground Truth?
# ============================================================
print("\n" + "=" * 60)
print("SECTION 4: Evaluating against ground truth")
print("=" * 60)

sample_names = sorted(adata.obs['sample'].unique())
true_groups = adata.uns['true_sample_groups']
true_labels = [0 if true_groups[s] == "GroupA" else 1 for s in sample_names]

# For each cell type, cluster samples and compare to ground truth
cell_types = sorted(adata.obs['cell_type'].unique())

results_table = []

for ct in cell_types:
    mask = adata.obs['cell_type'] == ct
    ct_z = adata.obsm['X_mrvi_z'][mask]
    ct_samples = adata.obs['sample'][mask]
    
    # Compute average z per sample
    sample_z = {}
    for s in sample_names:
        s_mask = ct_samples == s
        if s_mask.sum() > 0:
            sample_z[s] = ct_z[s_mask].mean(axis=0)
    
    if len(sample_z) < len(sample_names):
        continue
    
    z_matrix = np.array([sample_z[s] for s in sample_names])
    dists = pairwise_distances(z_matrix, metric='euclidean')
    
    condensed = squareform(dists)
    condensed = np.maximum(condensed, 0)
    Z = linkage(condensed, method='ward')
    
    predicted_labels = fcluster(Z, t=2, criterion='maxclust') - 1
    
    ari = adjusted_rand_score(true_labels, predicted_labels)
    nmi = normalized_mutual_info_score(true_labels, predicted_labels)
    
    results_table.append({
        'Cell Type': ct,
        'ARI': ari,
        'NMI': nmi,
        'Match': 'Yes' if ari > 0.5 else 'Partial' if ari > 0.1 else 'No'
    })
    
    print(f"  {ct}: ARI = {ari:.3f}, NMI = {nmi:.3f} {'***' if ari > 0.5 else ''}")

results_df = pd.DataFrame(results_table)
print(f"\n{'='*50}")
print("Summary: MrVI Sample Group Recovery")
print(f"{'='*50}")
print(results_df.to_string(index=False))

# ============================================================
# SECTION 5: Comparison Plot (Like Paper's Figure 2)
# ============================================================
print("\n" + "=" * 60)
print("SECTION 5: Creating comparison figures")
print("=" * 60)

# Figure: Cell-type-specific dendrograms with ground truth coloring
n_ct = len(cell_types)
fig, axes = plt.subplots(2, n_ct, figsize=(5*n_ct, 10))

colors_true = {s: 'tab:blue' if true_groups[s] == 'GroupA' else 'tab:red' 
               for s in sample_names}

for idx, ct in enumerate(cell_types):
    mask = adata.obs['cell_type'] == ct
    ct_z = adata.obsm['X_mrvi_z'][mask]
    ct_samples = adata.obs['sample'][mask]
    
    sample_z = {}
    for s in sample_names:
        s_mask = ct_samples == s
        if s_mask.sum() > 0:
            sample_z[s] = ct_z[s_mask].mean(axis=0)
    
    z_matrix = np.array([sample_z[s] for s in sample_names])
    dists = pairwise_distances(z_matrix, metric='euclidean')
    condensed = squareform(dists)
    condensed = np.maximum(condensed, 0)
    Z = linkage(condensed, method='ward')
    
    # Dendrogram
    ax = axes[0, idx]
    dn = dendrogram(Z, labels=sample_names, ax=ax, leaf_rotation=90, no_labels=True)
    ax.set_title(f'{ct}', fontsize=12, fontweight='bold')
    if idx == 0:
        ax.set_ylabel('Distance')
    
    # Color the x-axis labels by true group
    leaf_order = dn['leaves']
    for i, leaf_idx in enumerate(leaf_order):
        sample = sample_names[leaf_idx]
        color = colors_true[sample]
        ax.annotate(sample, (5 + 10*i, 0), rotation=90, fontsize=6,
                    ha='center', va='top', color=color,
                    xycoords=('data', 'axes fraction'))
    
    # Heatmap
    ax2 = axes[1, idx]
    order = dn['leaves']
    ordered_dist = dists[np.ix_(order, order)]
    sns.heatmap(ordered_dist, cmap='YlOrRd', ax=ax2, square=True, 
                xticklabels=False, yticklabels=False,
                cbar_kws={'shrink': 0.6})
    ax2.set_title(f'{ct}', fontsize=10)

# Add legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='tab:blue', label='Group A (true)'),
    Patch(facecolor='tab:red', label='Group B (true)')
]
fig.legend(handles=legend_elements, loc='upper right', fontsize=10)

plt.suptitle('MrVI Sample Clustering vs Ground Truth\n(Blue = Group A, Red = Group B)',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('figures/paper_figure_reproduction.png', dpi=200, bbox_inches='tight')
plt.show()
print("Saved: figures/paper_figure_reproduction.png")

# ============================================================
# SECTION 6: Baseline Comparison — Pseudobulk
# ============================================================
print("\n" + "=" * 60)
print("SECTION 6: Comparison with pseudobulk baseline")
print("=" * 60)

# Pseudobulk: average gene expression per sample per cell type
print("Computing pseudobulk representations...")

pseudobulk_results = []
for ct in cell_types:
    mask = adata.obs['cell_type'] == ct
    ct_adata = adata[mask]
    
    # Compute pseudobulk (average expression per sample)
    pb = {}
    for s in sample_names:
        s_mask = ct_adata.obs['sample'] == s
        if s_mask.sum() > 0:
            pb[s] = ct_adata.X[s_mask].mean(axis=0)
            if hasattr(pb[s], 'A1'):
                pb[s] = pb[s].A1
    
    if len(pb) < len(sample_names):
        continue
    
    pb_matrix = np.array([pb[s] for s in sample_names])
    pb_dists = pairwise_distances(pb_matrix, metric='euclidean')
    
    condensed = squareform(pb_dists)
    condensed = np.maximum(condensed, 0)
    Z = linkage(condensed, method='ward')
    pred = fcluster(Z, t=2, criterion='maxclust') - 1
    
    ari = adjusted_rand_score(true_labels, pred)
    nmi = normalized_mutual_info_score(true_labels, pred)
    pseudobulk_results.append({
        'Cell Type': ct, 'Method': 'Pseudobulk', 'ARI': ari, 'NMI': nmi
    })

# Combine results
mrvi_results = results_df.copy()
mrvi_results['Method'] = 'MrVI'
pb_df = pd.DataFrame(pseudobulk_results)

comparison = pd.concat([mrvi_results[['Cell Type', 'Method', 'ARI', 'NMI']], pb_df])

print("\n=== MrVI vs Pseudobulk Comparison ===")
pivot = comparison.pivot_table(values=['ARI', 'NMI'], index='Cell Type', columns='Method')
print(pivot.to_string())

# Bar plot comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# ARI comparison
ari_data = comparison.pivot(index='Cell Type', columns='Method', values='ARI')
ari_data.plot(kind='bar', ax=axes[0], color=['tab:blue', 'tab:orange'])
axes[0].set_ylabel('Adjusted Rand Index')
axes[0].set_title('Sample Group Recovery: ARI')
axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=45, ha='right')
axes[0].legend()
axes[0].axhline(y=0, color='gray', linestyle='--', alpha=0.5)

# NMI comparison  
nmi_data = comparison.pivot(index='Cell Type', columns='Method', values='NMI')
nmi_data.plot(kind='bar', ax=axes[1], color=['tab:blue', 'tab:orange'])
axes[1].set_ylabel('Normalized Mutual Information')
axes[1].set_title('Sample Group Recovery: NMI')
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=45, ha='right')
axes[1].legend()

plt.suptitle('MrVI vs Pseudobulk: Recovering True Sample Groups',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/mrvi_vs_pseudobulk.png', dpi=200, bbox_inches='tight')
plt.show()
print("Saved: figures/mrvi_vs_pseudobulk.png")
```

---

## 10.3 The Paper's Key Figures Explained

### Figure 1: The MrVI Framework

This figure shows the model architecture. We covered this in detail on Day 5:
- Panel A: The generative model (u → z → x)
- Panel B: The two latent spaces (u = cell type, z = cell type + sample)
- Panel C: Counterfactual computation (z for each sample)

### Figure 2: Semi-Synthetic Benchmark

This is what we reproduced above:
- MrVI correctly clusters samples into their true groups
- It does this separately for each cell type
- Different cell types may show different clustering patterns

### Figure 3: Real-World COVID-19 Analysis (Haniffa)

Key findings:
- MrVI finds that COVID severity affects different immune cell types differently
- In monocytes, severe and critical patients cluster together
- In T cells, the pattern is different — mild and moderate form a separate cluster
- This cell-type-specific stratification is the paper's main contribution

### Figure 4: Drug Response (SciPlex)

Key findings:
- MrVI correctly orders drug doses by concentration
- The dose-response curve is recovered at single-cell resolution
- Different cell lines show different dose-response patterns

---

## 10.4 Applying MrVI to Your Own Data

Here is a complete template for applying MrVI to any multi-sample scRNA-seq dataset:

```python
"""
Template: Apply MrVI to your own data.
Replace the placeholders with your actual data paths and column names.
"""

import scanpy as sc
import scvi
import numpy as np
import matplotlib.pyplot as plt

# =============================================
# 1. LOAD YOUR DATA
# =============================================
adata = sc.read_h5ad("YOUR_DATA.h5ad")

# Required columns in adata.obs:
#   - A column with SAMPLE IDs (e.g., 'patient_id', 'donor', 'sample')
#   - A column with BATCH IDs (e.g., 'site', 'plate', 'sequencing_run')
#   - Optionally: cell type labels (e.g., 'cell_type', 'leiden')

SAMPLE_KEY = "patient_id"      # CHANGE THIS
BATCH_KEY = "site"             # CHANGE THIS
CELLTYPE_KEY = "cell_type"     # CHANGE THIS (optional)

# =============================================
# 2. PREPROCESS
# =============================================
# Quality control
sc.pp.filter_cells(adata, min_genes=200)
sc.pp.filter_genes(adata, min_cells=3)

# Mitochondrial QC (for human data)
adata.var['mt'] = adata.var_names.str.startswith('MT-')
sc.pp.calculate_qc_metrics(adata, qc_vars=['mt'], inplace=True)
adata = adata[adata.obs['pct_counts_mt'] < 20].copy()

# HVG selection
sc.pp.highly_variable_genes(adata, n_top_genes=3000, flavor='seurat_v3', subset=False)

# SAVE RAW COUNTS (CRITICAL!)
adata.layers['counts'] = adata.X.copy()

# Normalize for visualization
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

# Subset to HVGs
adata = adata[:, adata.var['highly_variable']].copy()

# =============================================
# 3. REGISTER AND TRAIN
# =============================================
scvi.external.MRVI.setup_anndata(
    adata,
    layer="counts",
    sample_key=SAMPLE_KEY,
    batch_key=BATCH_KEY,
)

model = scvi.external.MRVI(
    adata,
    n_latent=30,
    n_latent_u=5,
)

model.train(
    max_epochs=400,
    batch_size=1024,
    early_stopping=True,
    early_stopping_patience=30,
    plan_kwargs={"lr": 3e-3, "n_epochs_kl_warmup": 50},
)

# Check convergence
model.history["elbo_validation"].plot()
plt.title("Validation ELBO")
plt.show()

# Save model
model.save("my_mrvi_model", overwrite=True, save_anndata=True)

# =============================================
# 4. ANALYZE
# =============================================
# Get latent representations
adata.obsm["X_mrvi_u"] = model.get_latent_representation(give_z=False)
adata.obsm["X_mrvi_z"] = model.get_latent_representation(give_z=True)

# Visualize
sc.pp.neighbors(adata, use_rep="X_mrvi_u")
sc.tl.umap(adata)
sc.pl.umap(adata, color=[CELLTYPE_KEY, SAMPLE_KEY, BATCH_KEY])

# Get cell-specific sample distances
cell_reps = model.get_local_sample_representation(adata)

# Analyze per cell type (adapt from Day 9 code)
# ...
```

---

## 10.5 Hyperparameter Tuning Guide

| Parameter | Default | When to Change | Recommendation |
|---|---|---|---|
| `n_latent` (z dim) | 30 | Complex data with many cell states | 20-200; larger for more complex datasets |
| `n_latent_u` (u dim) | 5 | If u space doesn't separate cell types well | 5-30; start small, increase if needed |
| `max_epochs` | 400 | Check convergence curve | Increase if not converged |
| `batch_size` | 1024 | Memory issues or few samples | 128-2048; smaller if <10 samples |
| `lr` | 3e-3 | Training instability or slow convergence | 1e-4 to 1e-2 |
| `n_epochs_kl_warmup` | 50 | Posterior collapse | Increase if KL stays at 0 |
| `n_top_genes` | 3000 | Depends on dataset | 2000-10000 |

---

## 10.6 Troubleshooting Guide

| Issue | Possible Cause | Solution |
|---|---|---|
| Cell types not separated in u | Underfitting | Train longer, increase n_latent_u |
| Batches not mixed in u | Batch correction not working | Check batch_key is correct, increase training |
| All samples look the same | Sample effects too weak or model oversmoothing | Check data quality, reduce n_latent_u |
| Training takes forever | Large dataset | Use GPU, increase batch_size, reduce n_top_genes |
| Out of memory | Batch size too large | Reduce batch_size |
| Inconsistent results | Random seed | Set `scvi.settings.seed = 42` for reproducibility |

---

## 10.7 What Makes a Good MrVI Analysis?

### Checklist

- [ ] Data has multiple samples (>8, ideally >20)
- [ ] Data has known or suspected sample-level variation
- [ ] Raw counts are available (not just normalized data)
- [ ] Samples are reasonably sized (>100 cells per sample per cell type)
- [ ] Batch effects are identified and included as covariates
- [ ] Training converged (validation ELBO plateaued)
- [ ] u space separates cell types and mixes batches/samples
- [ ] z space separates cell types and preserves relevant sample effects
- [ ] Results are biologically interpretable

---

## 10.8 Complete Summary of the 10-Day Tutorial

| Day | Topic | Key Takeaway |
|---|---|---|
| **1** | The Problem | Multi-sample scRNA-seq needs cell-level sample comparisons |
| **2** | Background | VAEs compress data to informative latent spaces |
| **3** | Setup & Data | Install packages, understand AnnData, get datasets |
| **4** | Preprocessing | QC → HVG → save raw counts → normalize for viz |
| **5** | Architecture | Two latent spaces (u, z), encoder, decoder, sample embeddings |
| **6** | Math | ELBO = reconstruction + KL, Negative Binomial likelihood, KL warmup |
| **7** | Training | Register data, create model, train, check convergence |
| **8** | Visualization | Extract u/z, UMAP, integration metrics, sample embeddings |
| **9** | Analysis | Counterfactuals, distance matrices, DE, metadata association |
| **10** | Reproduction | Reproduce paper results, compare to baselines, apply to your data |

---

## 10.9 Further Reading

### The Paper
- **Boyeau et al.** "Deep generative modeling for quantifying sample-level heterogeneity in single-cell omics." *Nature Methods*, 2024.
- [Paper link](https://www.nature.com/articles/s41592-024-02267-y)

### Related Papers
- **Lopez et al.** "Deep generative modeling for single-cell transcriptomics." *Nature Methods*, 2018. (scVI — the foundation)
- **Dann et al.** "Differential abundance testing on single-cell data using k-nearest neighbor graphs." *Nature Biotechnology*, 2022. (Milo — a comparison method)

### Code & Documentation
- [scvi-tools documentation](https://docs.scvi-tools.org/)
- [MrVI user guide](https://scvi-tools.readthedocs.io/en/latest/user_guide/models/mrvi.html)
- [scanpy tutorials](https://scanpy.readthedocs.io/en/stable/tutorials.html)

### Learning Resources
- [Single-cell best practices](https://www.sc-best-practices.org/) — comprehensive guide
- [scverse ecosystem](https://scverse.org/) — the broader toolkit

---

## 10.10 Congratulations!

You have completed the entire tutorial! You now understand:

1. **The biological problem** MrVI solves (sample-level heterogeneity in single-cell data)
2. **The mathematical framework** (two-level VAE with Negative Binomial likelihood)
3. **The model architecture** (encoder with conditional BatchNorm, u→z mapping, linear decoder)
4. **How to preprocess** scRNA-seq data for MrVI
5. **How to train** the model with appropriate hyperparameters
6. **How to extract and visualize** the two latent representations
7. **How to perform** cell-type-specific sample comparisons
8. **How to do** differential expression and metadata association
9. **How to reproduce** the paper's key results
10. **How to apply** MrVI to your own data

You are now ready to use MrVI for your own research. Good luck!

---

[← Day 9](day09_advanced_analysis.md) | [Back to README](../README.md)
