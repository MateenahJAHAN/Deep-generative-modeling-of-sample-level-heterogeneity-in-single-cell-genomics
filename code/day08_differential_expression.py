"""
Day 8: Differential Expression Analysis
========================================
Paper: Deep Generative Modeling of Sample-Level Heterogeneity 
       in Single-Cell Genomics (Nature Methods, 2024)
"""

import scvi
import scanpy as sc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import anndata
import os
import warnings
warnings.filterwarnings('ignore')

scvi.settings.seed = 42
os.makedirs('figures', exist_ok=True)

print("=" * 60)
print("Day 8: Differential Expression with MrVI")
print("=" * 60)

# Load data and model
from scvi.external import MRVI

print("\nLoading data and model...")
adata = anndata.read_h5ad('data/heart_atlas_preprocessed.h5ad')
MRVI.setup_anndata(adata, sample_key='sample', batch_key='donor',
                   labels_key='cell_type', backend='torch')
model = MRVI.load('models/mrvi_heart_atlas', adata=adata)

# Run DE for gender
print("\nRunning differential expression (gender)...")
print("  This may take several minutes...")
de_results = model.differential_expression(
    adata,
    sample_cov_keys=["gender"],
    batch_size=128,
    store_lfc=True,
    delta=0.3,
    mc_samples=50,
)

print(f"\nDE results: {list(de_results.data_vars)}")
print(f"Dimensions: {dict(de_results.dims)}")

# Explore results
genes = adata.var_names
for var_name in de_results.data_vars:
    data = de_results[var_name]
    print(f"\n  {var_name}: shape={data.shape}, dims={data.dims}")

# Try to create volcano plots
try:
    lfc_key = [k for k in de_results.data_vars if 'lfc' in k.lower()][0] if any('lfc' in k.lower() for k in de_results.data_vars) else None
    pde_key = [k for k in de_results.data_vars if 'de' in k.lower() or 'prob' in k.lower()][0] if any('de' in k.lower() or 'prob' in k.lower() for k in de_results.data_vars) else None
    
    if lfc_key and pde_key:
        lfc_data = de_results[lfc_key]
        pde_data = de_results[pde_key]
        
        cell_types = ['Ventricular_Cardiomyocyte', 'Endothelial', 'Fibroblast', 'Myeloid']
        fig, axes = plt.subplots(2, 2, figsize=(16, 14))
        
        for idx, ct in enumerate(cell_types):
            ax = axes[idx // 2, idx % 2]
            try:
                ct_dim = 'cell_type_name' if 'cell_type_name' in lfc_data.dims else 'cell_type'
                if ct_dim in lfc_data.dims:
                    lfc = lfc_data.sel({ct_dim: ct}).values.flatten()
                    pde = pde_data.sel({ct_dim: ct}).values.flatten()
                else:
                    lfc = lfc_data.values.flatten()[:len(genes)]
                    pde = pde_data.values.flatten()[:len(genes)]
                
                colors = np.where(
                    (np.abs(lfc) > 0.3) & (pde > 0.9), 'red',
                    np.where(np.abs(lfc) > 0.3, 'orange', 'grey')
                )
                ax.scatter(lfc, pde, c=colors, alpha=0.4, s=8)
                ax.axvline(x=0.3, color='grey', linestyle='--', alpha=0.5)
                ax.axvline(x=-0.3, color='grey', linestyle='--', alpha=0.5)
                ax.axhline(y=0.9, color='grey', linestyle='--', alpha=0.5)
                
                if len(lfc) == len(genes):
                    top = np.argsort(np.abs(lfc) * pde)[-8:]
                    for i in top:
                        if pde[i] > 0.5:
                            ax.annotate(genes[i], (lfc[i], pde[i]), fontsize=7)
                
                n_de = np.sum((np.abs(lfc) > 0.3) & (pde > 0.9))
                ax.text(0.02, 0.98, f'DE genes: {n_de}', transform=ax.transAxes,
                       fontsize=10, va='top',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            except Exception as e:
                ax.text(0.5, 0.5, str(e)[:50], transform=ax.transAxes, ha='center')
            
            ax.set_xlabel('Log Fold Change')
            ax.set_ylabel('P(DE)')
            ax.set_title(ct, fontweight='bold')
        
        plt.suptitle('MrVI Differential Expression: Male vs Female', fontsize=15)
        plt.tight_layout()
        plt.savefig('figures/day08_volcano_plots.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("Saved figures/day08_volcano_plots.png")
except Exception as e:
    print(f"  Volcano plot error: {e}")
    print("  DE results are in de_results xarray - explore structure manually")

# Simple Wilcoxon comparison
print("\n--- Simple Wilcoxon Test (for comparison) ---")
adata_simple = adata.copy()
sc.pp.normalize_total(adata_simple, target_sum=1e4)
sc.pp.log1p(adata_simple)
cm_mask = adata_simple.obs['cell_type'] == 'Ventricular_Cardiomyocyte'
adata_cm = adata_simple[cm_mask].copy()
sc.tl.rank_genes_groups(adata_cm, groupby='gender', method='wilcoxon')
result = adata_cm.uns['rank_genes_groups']
print(f"\n  Top 10 Wilcoxon DE genes (Cardiomyocytes, Male vs Female):")
for i in range(10):
    gene = result['names'][i][0]
    score = result['scores'][i][0]
    pval = result['pvals'][i][0]
    print(f"    {gene:20s}  score={score:8.3f}  pval={pval:.2e}")

print("\nDay 8 complete!")
