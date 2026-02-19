# Day 8: Differential Expression (Which Genes Are Different?)

## Overview

Today we will:
1. Understand what differential expression means in the MrVI context
2. Run MrVI's built-in differential expression analysis
3. Find genes that differ between male and female donors
4. Visualize the results with volcano plots
5. Interpret the biological meaning

---

## 1. What Is Differential Expression?

Differential expression (DE) asks: **"Which genes are more or less active in one condition compared to another?"**

### Traditional vs MrVI Approach

**Traditional DE (e.g., DESeq2, Wilcoxon test):**
- Compares two groups of cells (e.g., all cells from males vs all cells from females)
- Problem: Mixes different cell types
- Problem: Treats each cell as independent (ignores that cells from the same person are correlated)

**MrVI DE:**
- Compares conditions **within each cell type** separately
- Accounts for the fact that cells from the same sample are NOT independent
- Uses the generative model to predict what gene expression WOULD look like under each condition
- Provides uncertainty estimates (confidence intervals)

### The Key Idea

Instead of comparing raw gene expression, MrVI asks:

```
"If I take this heart muscle cell and imagine it in a Male donor vs a Female donor,
 what would its gene expression look like in each case?"

Then: "Which genes show the biggest difference between these two imagined scenarios?"
```

This is called a **counterfactual** approach - we're imagining "what if?" scenarios.

---

## 2. Setting Up Differential Expression (Code)

```python
# ============================================================
# Day 8: Differential Expression Analysis with MrVI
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
# If not:
# from scvi.external import MRVI
# adata = anndata.read_h5ad('data/heart_atlas_preprocessed.h5ad')
# MRVI.setup_anndata(adata, sample_key='sample', batch_key='donor',
#                    labels_key='cell_type', backend='torch')
# model = MRVI.load('models/mrvi_heart_atlas', adata=adata)

# ─────────────────────────────────────────────────────────
# STEP 1: Add sample-level covariates to adata.obs
# ─────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 1: Preparing for Differential Expression")
print("=" * 60)

# MrVI's DE needs sample-level covariates (things that vary per sample)
# We have: gender, age_group, region
# These must be in adata.obs and be the SAME for all cells in a sample

# Verify that gender is consistent within each sample
sample_gender = adata.obs.groupby('sample')['gender'].nunique()
assert (sample_gender == 1).all(), "Gender should be same for all cells in a sample!"
print("  Gender is consistent within samples: OK")

# Verify age_group
sample_age = adata.obs.groupby('sample')['age_group'].nunique()
assert (sample_age == 1).all(), "Age should be same for all cells in a sample!"
print("  Age is consistent within samples: OK")

print(f"\n  We can test for effects of:")
print(f"    - Gender (Male vs Female)")
print(f"    - Age group")
print(f"    - Heart region")
```

---

## 3. Run Differential Expression: Male vs Female

```python
# ─────────────────────────────────────────────────────────
# STEP 2: Run MrVI Differential Expression
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2: Running Differential Expression (Gender)")
print("=" * 60)
print("  This may take several minutes...")

# Run DE with gender as the covariate
# sample_cov_keys: which sample-level covariates to test
de_results = model.differential_expression(
    adata,
    sample_cov_keys=["gender"],  # Test for gender effect
    batch_size=128,
    store_lfc=True,              # Store log fold changes
    delta=0.3,                   # Effect size threshold (log2 fold change)
    mc_samples=50,               # Monte Carlo samples for uncertainty
)

print(f"\n  DE results type: {type(de_results)}")
print(f"  Variables in results: {list(de_results.data_vars)}")
print(f"  Dimensions: {dict(de_results.dims)}")
```

### Understanding the Parameters

| Parameter | Value | Meaning |
|-----------|-------|---------|
| `sample_cov_keys=["gender"]` | Test gender effect | Find genes associated with gender |
| `store_lfc=True` | Store log fold changes | We want to know effect sizes |
| `delta=0.3` | Effect size threshold | Only report genes with log2FC > 0.3 |
| `mc_samples=50` | 50 Monte Carlo samples | More = more accurate uncertainty |

### What MrVI Does Internally

1. For each cell type, fits a linear model: `gene_expression ~ gender + ...`
2. Estimates the coefficient for "gender" using the generative model
3. Tests if this coefficient is significantly different from zero
4. Returns p-values and effect sizes for each gene × cell type combination

---

## 4. Extract and Visualize Results

```python
# ─────────────────────────────────────────────────────────
# STEP 3: Extract results for a specific cell type
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3: Extracting Results")
print("=" * 60)

# Let's look at the structure
print("Data variables:", list(de_results.data_vars))
print("Dimensions:", dict(de_results.dims))
print("Coordinates:", list(de_results.coords))

# The results contain effect sizes and significance measures
# Let's extract for cardiomyocytes

# Check what variables are available
for var_name in de_results.data_vars:
    print(f"\n  {var_name}:")
    print(f"    Shape: {de_results[var_name].shape}")
    print(f"    Dims: {de_results[var_name].dims}")
```

```python
# ─────────────────────────────────────────────────────────
# STEP 4: Create Volcano Plots
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4: Creating Volcano Plots")
print("=" * 60)

# A volcano plot shows:
# X-axis: Effect size (log fold change) - how MUCH a gene changes
# Y-axis: Significance (-log10 p-value) - how CONFIDENT we are

# Extract the relevant data from de_results
# The exact structure depends on scvi-tools version
# Common variables: 'lfc_mean', 'lfc_std', 'proba_de', 'effect_size'

try:
    # Try to extract LFC and significance
    if 'lfc' in de_results.data_vars:
        lfc_data = de_results['lfc']
    elif 'lfc_mean' in de_results.data_vars:
        lfc_data = de_results['lfc_mean']
    
    if 'proba_de' in de_results.data_vars:
        pde_data = de_results['proba_de']
    elif 'is_de' in de_results.data_vars:
        pde_data = de_results['is_de']
    
    print(f"  LFC shape: {lfc_data.shape}")
    print(f"  P(DE) shape: {pde_data.shape}")
    
    genes = adata.var_names
    
    # For cardiomyocytes (if cell_type dimension exists)
    cell_types_to_plot = ['Ventricular_Cardiomyocyte', 'Endothelial', 'Fibroblast', 'Myeloid']
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    
    for idx, ct in enumerate(cell_types_to_plot):
        ax = axes[idx // 2, idx % 2]
        
        try:
            ct_dim = 'cell_type_name' if 'cell_type_name' in lfc_data.dims else 'cell_type'
            if ct_dim in lfc_data.dims:
                lfc_vals = lfc_data.sel({ct_dim: ct}).values.flatten()
                pde_vals = pde_data.sel({ct_dim: ct}).values.flatten()
            else:
                lfc_vals = lfc_data.values.flatten()[:len(genes)]
                pde_vals = pde_data.values.flatten()[:len(genes)]
            
            # Volcano plot
            colors = np.where(
                (np.abs(lfc_vals) > 0.3) & (pde_vals > 0.9),
                'red',
                np.where(np.abs(lfc_vals) > 0.3, 'orange', 'grey')
            )
            
            ax.scatter(lfc_vals, pde_vals, c=colors, alpha=0.5, s=10)
            
            # Label top genes
            if len(lfc_vals) == len(genes):
                top_idx = np.argsort(np.abs(lfc_vals) * pde_vals)[-10:]
                for i in top_idx:
                    if pde_vals[i] > 0.5 and np.abs(lfc_vals[i]) > 0.2:
                        ax.annotate(genes[i], (lfc_vals[i], pde_vals[i]),
                                   fontsize=7, alpha=0.8)
            
            ax.axvline(x=0.3, color='grey', linestyle='--', alpha=0.5)
            ax.axvline(x=-0.3, color='grey', linestyle='--', alpha=0.5)
            ax.axhline(y=0.9, color='grey', linestyle='--', alpha=0.5)
            ax.set_xlabel('Log Fold Change (Male vs Female)', fontsize=11)
            ax.set_ylabel('Probability of DE', fontsize=11)
            ax.set_title(f'{ct}', fontsize=13, fontweight='bold')
            
            n_de = np.sum((np.abs(lfc_vals) > 0.3) & (pde_vals > 0.9))
            ax.text(0.02, 0.98, f'DE genes: {n_de}', transform=ax.transAxes,
                   fontsize=10, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        except Exception as e:
            ax.text(0.5, 0.5, f'Error: {str(e)[:60]}', transform=ax.transAxes, ha='center')
    
    plt.suptitle('MrVI Differential Expression: Male vs Female\n(Red = Significant & Large Effect)',
                 fontsize=15)
    plt.tight_layout()
    plt.savefig('figures/day08_volcano_plots.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved figures/day08_volcano_plots.png")

except Exception as e:
    print(f"  Note: DE visualization structure may vary. Error: {e}")
    print("  The DE results are stored in de_results - explore the xarray structure")
```

---

## 5. Reading a Volcano Plot

```
         ●  Gene X (high up, far right)
         │  = Very confident it's UPREGULATED in Males
    P(DE)│
     1.0─│     ● ●        ●
         │    ●   ●      ●
     0.5─│   ● ●●  ●● ● ●  ●
         │  ●●●●●●●●●●●●●●
     0.0─│●●●●●●●●●●●●●●●●●
         └────────────────────
         -2   -1   0   1   2
          ← Female    Male →
          Log Fold Change
```

| Position | Interpretation |
|----------|---------------|
| **Top-right** (red) | Significantly upregulated in Males |
| **Top-left** (red) | Significantly upregulated in Females |
| **Bottom-center** (grey) | Not significant / small effect |
| **Top-center** | Significant but small effect (might not be biologically meaningful) |

---

## 6. Top DE Genes Per Cell Type

```python
# ─────────────────────────────────────────────────────────
# STEP 5: Extract top DE genes per cell type
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5: Top Differentially Expressed Genes")
print("=" * 60)

for ct in ['Ventricular_Cardiomyocyte', 'Endothelial', 'Fibroblast', 'Myeloid']:
    try:
        ct_dim = 'cell_type_name' if 'cell_type_name' in lfc_data.dims else 'cell_type'
        if ct_dim in lfc_data.dims:
            lfc_vals = lfc_data.sel({ct_dim: ct}).values.flatten()
            pde_vals = pde_data.sel({ct_dim: ct}).values.flatten()
        else:
            lfc_vals = lfc_data.values.flatten()[:len(genes)]
            pde_vals = pde_data.values.flatten()[:len(genes)]
        
        # Create a DataFrame
        de_df = pd.DataFrame({
            'gene': genes[:len(lfc_vals)],
            'lfc': lfc_vals,
            'prob_de': pde_vals,
            'abs_lfc': np.abs(lfc_vals)
        })
        
        # Filter significant genes
        sig = de_df[(de_df['prob_de'] > 0.9) & (de_df['abs_lfc'] > 0.3)]
        sig = sig.sort_values('abs_lfc', ascending=False)
        
        print(f"\n  {ct}:")
        print(f"  {'Gene':20s} {'LFC':>8s} {'P(DE)':>8s} {'Direction':>12s}")
        print(f"  {'-'*50}")
        
        for _, row in sig.head(10).iterrows():
            direction = "↑ Male" if row['lfc'] > 0 else "↑ Female"
            print(f"  {row['gene']:20s} {row['lfc']:8.3f} {row['prob_de']:8.3f} {direction:>12s}")
        
        if len(sig) == 0:
            print(f"  No significantly DE genes found (try adjusting thresholds)")
    
    except Exception as e:
        print(f"  {ct}: Error - {e}")
```

---

## 7. Understanding the Results Biologically

### What Do Gender-Specific Genes Mean?

If we find genes differentially expressed between males and females in cardiomyocytes:

**Possible biological explanations:**
1. **X-chromosome genes**: Genes on the X chromosome (XIST, etc.) will naturally differ
2. **Y-chromosome genes**: Only present in males (RPS4Y1, DDX3Y, etc.)
3. **Hormonal effects**: Estrogen/testosterone-responsive genes
4. **Disease susceptibility**: Some heart diseases affect genders differently

### Known Gender Differences in Heart Cells

| Gene | Expected Pattern | Biological Role |
|------|-----------------|----------------|
| XIST | Higher in Female | X-inactivation (expected) |
| RPS4Y1 | Only in Male | Y-chromosome ribosomal protein |
| DDX3Y | Only in Male | Y-chromosome RNA helicase |
| NPPA | May differ | Natriuretic peptide (heart stress) |
| MYH7 | May differ | Heart muscle protein |

---

## 8. Alternative: Region-Based DE

```python
# ─────────────────────────────────────────────────────────
# STEP 6: Differential Expression by Heart Region
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 6: Region-Based Differential Expression")
print("=" * 60)

# Test which genes differ by heart region
# region is NOT a sample-level covariate (different samples from same donor 
# can be different regions), so this needs a different approach.

# For region analysis, we can compare using sample_subset
# Let's compare Left Ventricle (LV) vs Right Ventricle (RV) samples

lv_samples = adata.obs[adata.obs['region'] == 'LV']['sample'].unique().tolist()
rv_samples = adata.obs[adata.obs['region'] == 'RV']['sample'].unique().tolist()

print(f"  LV samples: {len(lv_samples)}")
print(f"  RV samples: {len(rv_samples)}")

# Note: For region-based DE, you might want to run separate analyses
# or use the sample_subset parameter
print("\n  For detailed region analysis, you can:")
print("  1. Subset adata to only LV or RV samples")
print("  2. Run DE with sample_cov_keys=['region']")
print("  3. Or use get_local_sample_distances grouped by region")
```

---

## Summary of Day 8

Today you learned:
- **Differential expression** finds genes that differ between conditions
- MrVI's DE is **cell-type specific** and **accounts for sample structure**
- It uses a **counterfactual** approach: "what if this cell were in condition A vs B?"
- **Volcano plots** show effect size (x) vs significance (y)
- We found genes that differ between male and female hearts
- **Sex chromosome genes** (XIST, RPS4Y1) are expected positive controls

Tomorrow we'll explore differential abundance and advanced analyses!

---

**Previous: [Day 7 - Sample Distances](DAY_07_Sample_Distances.md)** | **Next: [Day 9 - Differential Abundance and Advanced Analysis](DAY_09_Advanced_Analysis.md)**
