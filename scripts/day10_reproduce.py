"""
Day 10: Reproduce Paper Results
================================
Creates a semi-synthetic benchmark and evaluates MrVI against pseudobulk.

Usage:
    python scripts/day10_reproduce.py
"""

import scanpy as sc
import scvi
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
    pairwise_distances,
)
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
import anndata as ad
import os
import warnings
warnings.filterwarnings('ignore')

os.makedirs('figures', exist_ok=True)
os.makedirs('data', exist_ok=True)
os.makedirs('models', exist_ok=True)

print("=" * 60)
print("MrVI Tutorial — Day 10: Reproducing Paper Results")
print("=" * 60)


# ============================================================
# SECTION 1: Create Semi-Synthetic Benchmark
# ============================================================
print("\n" + "=" * 60)
print("SECTION 1: Creating semi-synthetic benchmark")
print("=" * 60)


def create_semi_synthetic_pbmc(n_cells=8000, n_genes=2000, n_samples=32):
    """Create semi-synthetic multi-sample data with known ground truth."""
    np.random.seed(42)

    n_cell_types = 5
    cells_per_type = n_cells // n_cell_types
    ct_names = ['CD4_T', 'CD8_T', 'B_cell', 'Monocyte', 'NK_cell']

    sample_groups = {}
    for s in range(n_samples):
        sample_groups[f"Sample_{s:02d}"] = "GroupA" if s < n_samples // 2 else "GroupB"

    all_counts, cell_types_list, sample_list, batch_list = [], [], [], []

    for ct_idx, ct_name in enumerate(ct_names):
        base = np.random.exponential(0.3, n_genes)
        base[ct_idx * 50:(ct_idx + 1) * 50] *= 15

        for i in range(cells_per_type):
            sample_idx = np.random.randint(0, n_samples)
            sample_name = f"Sample_{sample_idx:02d}"
            batch = f"Batch_{sample_idx % 4}"
            group = sample_groups[sample_name]

            cell_noise = np.random.normal(0, 0.1, n_genes)
            group_effect = np.zeros(n_genes)
            if group == "GroupB":
                effect_genes = list(range(ct_idx * 30, ct_idx * 30 + 30))
                group_effect[effect_genes] = np.random.normal(1.5, 0.3, 30)

            batch_effect = np.random.normal(0.2 * (sample_idx % 4), 0.05, n_genes)
            rate = np.maximum(base + cell_noise + group_effect + batch_effect, 0.01)
            library_size = np.random.lognormal(8, 0.3)
            probs = rate / rate.sum()
            counts = np.random.multinomial(int(library_size), probs)

            all_counts.append(counts)
            cell_types_list.append(ct_name)
            sample_list.append(sample_name)
            batch_list.append(batch)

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
    adata.uns['true_sample_groups'] = sample_groups
    return adata


adata = create_semi_synthetic_pbmc()
print(f"  Created: {adata.shape[0]} cells x {adata.shape[1]} genes")
print(f"  Samples: {adata.obs['sample'].nunique()}, Cell types: {list(adata.obs['cell_type'].unique())}")


# ============================================================
# SECTION 2: Preprocess and Train
# ============================================================
print("\n" + "=" * 60)
print("SECTION 2: Preprocessing and training MrVI")
print("=" * 60)

adata.layers['counts'] = adata.X.copy()
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
try:
    sc.pp.highly_variable_genes(adata, n_top_genes=1500, flavor='seurat_v3', subset=True)
except Exception:
    sc.pp.highly_variable_genes(adata, n_top_genes=1500, subset=True)

scvi.external.MRVI.setup_anndata(adata, layer="counts", sample_key="sample", batch_key="batch")

model = scvi.external.MRVI(adata, n_latent=30, n_latent_u=5)
print("  Training...")
model.train(
    max_epochs=100,
    batch_size=256,
    early_stopping=True,
    early_stopping_patience=10,
    plan_kwargs={"lr": 1e-3, "n_epochs_kl_warmup": 15},
)
print(f"  Done! Epochs: {len(model.history['elbo_train'])}")


# ============================================================
# SECTION 3: Extract Results
# ============================================================
print("\n" + "=" * 60)
print("SECTION 3: Extracting results")
print("=" * 60)

adata.obsm["X_mrvi_u"] = model.get_latent_representation(give_z=False)
adata.obsm["X_mrvi_z"] = model.get_latent_representation(give_z=True)
print(f"  u: {adata.obsm['X_mrvi_u'].shape}, z: {adata.obsm['X_mrvi_z'].shape}")


# ============================================================
# SECTION 4: Evaluate Against Ground Truth
# ============================================================
print("\n" + "=" * 60)
print("SECTION 4: Ground truth evaluation")
print("=" * 60)

sample_names = sorted(adata.obs['sample'].unique())
true_groups = adata.uns['true_sample_groups']
true_labels = [0 if true_groups[s] == "GroupA" else 1 for s in sample_names]
cell_types = sorted(adata.obs['cell_type'].unique())

mrvi_results = []
pseudobulk_results = []

for ct in cell_types:
    mask = adata.obs['cell_type'] == ct
    ct_z = adata.obsm['X_mrvi_z'][mask]
    ct_samples = adata.obs['sample'][mask]
    ct_X = adata.X[mask]

    # MrVI-based clustering
    s_z = {}
    for s in sample_names:
        s_mask = ct_samples == s
        if s_mask.sum() > 0:
            s_z[s] = ct_z[s_mask].mean(axis=0)

    present = [s for s in sample_names if s in s_z]
    if len(present) < len(sample_names):
        continue

    z_mat = np.array([s_z[s] for s in sample_names])
    d = pairwise_distances(z_mat, metric='euclidean')
    condensed = np.maximum(squareform(d), 0)
    Z = linkage(condensed, method='ward')
    pred = fcluster(Z, t=2, criterion='maxclust') - 1

    ari = adjusted_rand_score(true_labels, pred)
    nmi = normalized_mutual_info_score(true_labels, pred)
    mrvi_results.append({'Cell Type': ct, 'Method': 'MrVI', 'ARI': ari, 'NMI': nmi})
    print(f"  MrVI  | {ct:<12} ARI={ari:.3f}  NMI={nmi:.3f}")

    # Pseudobulk baseline
    pb = {}
    for s in sample_names:
        s_mask = ct_samples == s
        if s_mask.sum() > 0:
            val = ct_X[s_mask].mean(axis=0)
            pb[s] = np.asarray(val).flatten()

    pb_mat = np.array([pb[s] for s in sample_names])
    pb_d = pairwise_distances(pb_mat, metric='euclidean')
    pb_condensed = np.maximum(squareform(pb_d), 0)
    pb_Z = linkage(pb_condensed, method='ward')
    pb_pred = fcluster(pb_Z, t=2, criterion='maxclust') - 1

    pb_ari = adjusted_rand_score(true_labels, pb_pred)
    pb_nmi = normalized_mutual_info_score(true_labels, pb_pred)
    pseudobulk_results.append({'Cell Type': ct, 'Method': 'Pseudobulk', 'ARI': pb_ari, 'NMI': pb_nmi})
    print(f"  PBulk | {ct:<12} ARI={pb_ari:.3f}  NMI={pb_nmi:.3f}")


# ============================================================
# SECTION 5: Comparison Plot
# ============================================================
print("\n" + "=" * 60)
print("SECTION 5: Comparison figures")
print("=" * 60)

all_results = pd.DataFrame(mrvi_results + pseudobulk_results)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

ari_data = all_results.pivot(index='Cell Type', columns='Method', values='ARI')
ari_data.plot(kind='bar', ax=axes[0], color=['tab:blue', 'tab:orange'])
axes[0].set_ylabel('Adjusted Rand Index')
axes[0].set_title('Sample Group Recovery: ARI')
axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=45, ha='right')
axes[0].axhline(y=0, color='gray', linestyle='--', alpha=0.5)

nmi_data = all_results.pivot(index='Cell Type', columns='Method', values='NMI')
nmi_data.plot(kind='bar', ax=axes[1], color=['tab:blue', 'tab:orange'])
axes[1].set_ylabel('Normalized Mutual Information')
axes[1].set_title('Sample Group Recovery: NMI')
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=45, ha='right')

plt.suptitle('MrVI vs Pseudobulk: Recovering Known Sample Groups',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/mrvi_vs_pseudobulk.png', dpi=200, bbox_inches='tight')
print("  Saved: figures/mrvi_vs_pseudobulk.png")


# ============================================================
# SECTION 6: Paper-Style Dendrogram Figure
# ============================================================
print("\nCreating paper-style dendrogram figure...")

n_ct = len(cell_types)
fig, axes = plt.subplots(2, n_ct, figsize=(4 * n_ct, 8))

colors_true = {s: 'tab:blue' if true_groups[s] == 'GroupA' else 'tab:red'
               for s in sample_names}

for idx, ct in enumerate(cell_types):
    mask = adata.obs['cell_type'] == ct
    ct_z = adata.obsm['X_mrvi_z'][mask]
    ct_samples = adata.obs['sample'][mask]

    s_z = {s: ct_z[ct_samples == s].mean(axis=0) for s in sample_names if (ct_samples == s).sum() > 0}
    z_mat = np.array([s_z[s] for s in sample_names])
    d = pairwise_distances(z_mat, metric='euclidean')
    condensed = np.maximum(squareform(d), 0)
    Z = linkage(condensed, method='ward')

    ax_top = axes[0, idx]
    dn = dendrogram(Z, labels=sample_names, ax=ax_top, leaf_rotation=90, leaf_font_size=6)
    ax_top.set_title(f'{ct}', fontsize=11, fontweight='bold')
    if idx == 0:
        ax_top.set_ylabel('Distance')

    for tick_label in ax_top.get_xticklabels():
        s = tick_label.get_text()
        tick_label.set_color(colors_true.get(s, 'black'))

    ax_bot = axes[1, idx]
    order = dn['leaves']
    ordered_d = d[np.ix_(order, order)]
    sns.heatmap(ordered_d, cmap='YlOrRd', ax=ax_bot, square=True,
                xticklabels=False, yticklabels=False, cbar_kws={'shrink': 0.6})

from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='tab:blue', label='Group A (true)'),
                   Patch(facecolor='tab:red', label='Group B (true)')]
fig.legend(handles=legend_elements, loc='upper right', fontsize=9)

plt.suptitle('MrVI: Cell-Type-Specific Sample Clustering\n(Blue=GroupA, Red=GroupB)',
             fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('figures/paper_figure_reproduction.png', dpi=200, bbox_inches='tight')
print("  Saved: figures/paper_figure_reproduction.png")

# --- Summary ---
print(f"\n{'=' * 60}")
print("FINAL RESULTS SUMMARY")
print(f"{'=' * 60}")
print(f"\n{'Cell Type':<12} {'MrVI ARI':<12} {'PBulk ARI':<12} {'Winner':<10}")
print("-" * 46)
for ct in cell_types:
    m = [r for r in mrvi_results if r['Cell Type'] == ct]
    p = [r for r in pseudobulk_results if r['Cell Type'] == ct]
    if m and p:
        m_ari = m[0]['ARI']
        p_ari = p[0]['ARI']
        winner = "MrVI" if m_ari > p_ari else "Pseudobulk" if p_ari > m_ari else "Tie"
        print(f"{ct:<12} {m_ari:<12.3f} {p_ari:<12.3f} {winner}")

print(f"\n{'=' * 60}")
print("Tutorial complete! All figures saved in figures/")
print(f"{'=' * 60}")
