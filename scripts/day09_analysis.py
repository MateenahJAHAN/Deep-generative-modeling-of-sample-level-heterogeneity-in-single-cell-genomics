"""
Day 9: Advanced Analysis — Sample Distances & DE
==================================================
Computes counterfactual representations, distance matrices,
and differential expression.

Usage:
    python scripts/day09_analysis.py
"""

import scanpy as sc
import scvi
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import pairwise_distances
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.stats import fisher_exact
import os
import warnings
warnings.filterwarnings('ignore')

MODEL_DIR = "models/mrvi_trained"
os.makedirs('figures', exist_ok=True)

print("=" * 60)
print("MrVI Tutorial — Day 9: Advanced Analysis")
print("=" * 60)

# --- Load ---
print("\nLoading model...")
model = scvi.external.MRVI.load(MODEL_DIR)
adata = model.adata

# Ensure embeddings exist
if "X_mrvi_z" not in adata.obsm:
    adata.obsm["X_mrvi_u"] = model.get_latent_representation(give_z=False)
    adata.obsm["X_mrvi_z"] = model.get_latent_representation(give_z=True)

sample_names = sorted(adata.obs['sample'].unique())
cell_types = sorted(adata.obs['cell_type'].unique())
n_samples = len(sample_names)

print(f"  {adata.shape[0]} cells, {n_samples} samples, {len(cell_types)} cell types")

# --- Counterfactual Representations ---
print("\n" + "=" * 60)
print("Step 1: Computing counterfactual representations")
print("=" * 60)
print("This may take a few minutes...")

try:
    cell_sample_reps = model.get_local_sample_representation(adata, batch_size=256)
    print(f"  Shape: {cell_sample_reps.shape}")
    has_counterfactuals = True
except Exception as e:
    print(f"  Counterfactual computation not available: {e}")
    print("  Using average z per sample per cell type instead.")
    has_counterfactuals = False

# --- Cell-Type-Specific Distance Matrices ---
print("\n" + "=" * 60)
print("Step 2: Cell-type-specific distance matrices")
print("=" * 60)

ct_distances = {}
for ct in cell_types:
    mask = adata.obs['cell_type'] == ct
    ct_z = adata.obsm['X_mrvi_z'][mask]
    ct_samples = adata.obs['sample'][mask]

    s_z = {}
    for s in sample_names:
        s_mask = ct_samples == s
        if s_mask.sum() > 0:
            s_z[s] = ct_z[s_mask].mean(axis=0)

    present = [s for s in sample_names if s in s_z]
    if len(present) < 3:
        continue

    z_mat = np.array([s_z[s] for s in present])
    d = pairwise_distances(z_mat, metric='euclidean')
    ct_distances[ct] = (d, present)
    print(f"  {ct}: {mask.sum()} cells, {len(present)} samples")

# --- Sample Stratification ---
print("\n" + "=" * 60)
print("Step 3: Sample stratification (clustering)")
print("=" * 60)

n_ct = len(ct_distances)
fig, axes = plt.subplots(2, max(1, n_ct), figsize=(6 * max(1, n_ct), 10))
if n_ct == 1:
    axes = axes.reshape(2, 1)

cluster_assignments = {}
for idx, (ct, (dist_matrix, present)) in enumerate(ct_distances.items()):
    condensed = squareform(dist_matrix, checks=False)
    condensed = np.maximum(condensed, 0)
    Z = linkage(condensed, method='ward')
    clusters = fcluster(Z, t=2, criterion='maxclust')
    cluster_assignments[ct] = dict(zip(present, clusters))

    ax_d = axes[0, idx] if n_ct > 1 else axes[0, 0]
    dendrogram(Z, labels=present, ax=ax_d, leaf_rotation=90)
    ax_d.set_title(f'{ct} — Dendrogram', fontweight='bold')
    ax_d.set_ylabel('Distance')

    ax_h = axes[1, idx] if n_ct > 1 else axes[1, 0]
    order = np.argsort(clusters)
    ordered_names = [present[i] for i in order]
    ordered_dist = dist_matrix[np.ix_(order, order)]
    sns.heatmap(pd.DataFrame(ordered_dist, index=ordered_names, columns=ordered_names),
                cmap='YlOrRd', ax=ax_h, square=True, cbar_kws={'shrink': 0.8})
    ax_h.set_title(f'{ct} — Ordered', fontweight='bold')

    print(f"\n  {ct} clusters:")
    for s, c in sorted(cluster_assignments[ct].items()):
        print(f"    {s}: Group {c}")

plt.tight_layout()
plt.savefig('figures/sample_stratification.png', dpi=150, bbox_inches='tight')
print("\n  Saved: figures/sample_stratification.png")

# --- Metadata Association ---
print("\n" + "=" * 60)
print("Step 4: Metadata association")
print("=" * 60)

sample_meta = adata.obs.groupby('sample').first()[['batch']].copy()
sample_meta['condition'] = ['Healthy' if int(s.split('_')[1]) < 8 else 'Disease'
                            for s in sample_meta.index]
print("  Sample metadata:")
print(sample_meta.to_string().replace('\n', '\n  '))

for ct, assignments in cluster_assignments.items():
    df = pd.DataFrame([
        {'sample': s, 'cluster': c,
         'condition': sample_meta.loc[s, 'condition'] if s in sample_meta.index else 'Unknown'}
        for s, c in assignments.items()
    ])
    ct_table = pd.crosstab(df['cluster'], df['condition'])
    print(f"\n  {ct}:")
    print(f"  {ct_table.to_string().replace(chr(10), chr(10) + '  ')}")
    if ct_table.shape == (2, 2):
        odds, p = fisher_exact(ct_table)
        print(f"  Fisher test: odds={odds:.2f}, p={p:.4f}")
        if p < 0.05:
            print(f"  *** SIGNIFICANT ***")

# --- Differential Expression ---
print("\n" + "=" * 60)
print("Step 5: Differential expression")
print("=" * 60)

group1 = [f"Sample_{i:02d}" for i in range(8)]
group2 = [f"Sample_{i:02d}" for i in range(8, 16)]

for ct in cell_types:
    print(f"\n  --- {ct} ---")
    mask = adata.obs['cell_type'] == ct
    sub = adata[mask].copy()
    sub.obs['de_group'] = 'Other'
    sub.obs.loc[sub.obs['sample'].isin(group1), 'de_group'] = 'Group1'
    sub.obs.loc[sub.obs['sample'].isin(group2), 'de_group'] = 'Group2'
    sub = sub[sub.obs['de_group'] != 'Other'].copy()

    if sub.obs['de_group'].value_counts().min() < 10:
        print(f"    Too few cells, skipping.")
        continue

    try:
        sc.tl.rank_genes_groups(sub, groupby='de_group', method='wilcoxon',
                                reference='Group1', key_added='de')
        results = sc.get.rank_genes_groups_df(sub, group='Group2', key='de')
        results = results.sort_values('pvals_adj').head(10)
        for _, row in results.iterrows():
            sig = "***" if row['pvals_adj'] < 0.05 else ""
            print(f"    {row['names']:<15} logFC={row['logfoldchanges']:>7.3f}  "
                  f"padj={row['pvals_adj']:.2e} {sig}")
    except Exception as e:
        print(f"    DE failed: {e}")

# --- Save Results ---
print("\n" + "=" * 60)
print("Step 6: Saving results")
print("=" * 60)

adata.write("data/mrvi_results.h5ad")
print("  Saved: data/mrvi_results.h5ad")

for ct, (d, p) in ct_distances.items():
    fname = f"data/distances_{ct}.npy"
    np.save(fname, d)
    print(f"  Saved: {fname}")

print(f"\n{'=' * 60}")
print("Analysis complete! Ready for Day 10.")
print(f"{'=' * 60}")
