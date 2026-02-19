# Day 5: Setting Up and Training MrVI (Let's Go!)

## Overview

Today we will:
1. Set up MrVI on our preprocessed data
2. Understand every parameter
3. Train the model
4. Monitor training progress
5. Save the trained model

---

## 1. The Complete Training Pipeline

```python
# ============================================================
# Day 5: Training MrVI on the Heart Cell Atlas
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

# ─────────────────────────────────────────────────────────
# STEP 1: Load and preprocess (same as Day 3)
# ─────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 1: Loading and Preprocessing Data")
print("=" * 60)

adata = scvi.data.heart_cell_atlas_subsampled()
print(f"  Raw: {adata.n_obs} cells × {adata.n_vars} genes")

# Filter genes
sc.pp.filter_genes(adata, min_cells=10)

# Save raw counts
adata.layers["counts"] = adata.X.copy()

# Normalize and find HVGs
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000, batch_key='donor')

# Subset and restore counts
adata = adata[:, adata.var['highly_variable']].copy()
adata.X = adata.layers["counts"].copy()
del adata.layers["counts"]

print(f"  Preprocessed: {adata.n_obs} cells × {adata.n_vars} genes")
print(f"  Samples: {adata.obs['sample'].nunique()}")
```

---

## 2. Setting Up MrVI (The Critical Step)

```python
# ─────────────────────────────────────────────────────────
# STEP 2: Register Data with MrVI
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2: Setting Up MrVI")
print("=" * 60)

# This tells MrVI:
# - Where the data is (adata.X = raw counts)
# - Which column identifies samples (sample_key)
# - Which column identifies batches for correction (batch_key)
# - Which column has cell type labels (labels_key)

from scvi.external import MRVI

MRVI.setup_anndata(
    adata,
    sample_key="sample",     # REQUIRED: Which samples to compare
    batch_key="donor",       # OPTIONAL: Batch correction across donors
    labels_key="cell_type",  # OPTIONAL: Cell type labels (helps training)
    backend="torch",         # Use PyTorch backend
)

print("  Data registered with MrVI!")
print(f"  Sample key: 'sample' ({adata.obs['sample'].nunique()} unique)")
print(f"  Batch key: 'donor' ({adata.obs['donor'].nunique()} unique)")
print(f"  Labels key: 'cell_type' ({adata.obs['cell_type'].nunique()} unique)")
```

### What Does `setup_anndata` Do?

It does NOT modify your data. It just tells MrVI how to READ your data:

| Parameter | What It Does | Why We Need It |
|-----------|-------------|---------------|
| `sample_key="sample"` | Tells MrVI which column has sample IDs | MrVI's core feature: comparing samples |
| `batch_key="donor"` | Tells MrVI about technical batches | Removes unwanted batch effects |
| `labels_key="cell_type"` | Tells MrVI about cell type labels | Helps the model learn better embeddings |
| `backend="torch"` | Use PyTorch (GPU-accelerated) | Faster training |

---

## 3. Create the Model

```python
# ─────────────────────────────────────────────────────────
# STEP 3: Create the MrVI Model
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3: Creating MrVI Model")
print("=" * 60)

model = MRVI(adata)

print(f"\n  Model created!")
print(f"  Model summary:")
print(model.summary_string)
```

### What's Inside the Model?

When you create `MRVI(adata)`, it builds:

```
MrVI Model Architecture:
├── Encoder (u): Gene expression → Cell embedding
│   └── Neural network: 2000 → 128 → 128 → 10 (default latent dim)
│
├── Encoder (z): Cell embedding + Sample → Sample-aware embedding
│   └── Neural network with sample-specific parameters
│
├── Decoder: Sample-aware embedding → Gene expression
│   └── Neural network: 10 → 128 → 128 → 2000
│
└── Gene-specific dispersion parameters (θ)
```

---

## 4. Train the Model!

```python
# ─────────────────────────────────────────────────────────
# STEP 4: Train MrVI
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4: Training MrVI")
print("=" * 60)
print("  This will take a few minutes...")
print("  (On CPU: ~10-30 min, On GPU: ~2-5 min)")

model.train(
    max_epochs=100,        # Maximum training rounds
    batch_size=256,        # Cells per training step
    early_stopping=True,   # Stop if not improving
    train_size=0.9,        # 90% train, 10% validation
)

print("\n  Training complete!")
print(f"  Epochs trained: {len(model.history['train_loss_epoch'])}")
```

### What Happens During Training?

Each epoch (one pass through all data):

1. **Split data**: 90% training, 10% validation
2. **For each mini-batch** (256 cells):
   a. Encode cells → get u (cell embedding)
   b. Combine u with sample info → get z (sample-aware embedding)
   c. Decode z → predict gene expression
   d. Compare prediction with original → compute loss
   e. Update neural network weights
3. **Check validation loss**: Is the model improving on unseen data?
4. **Early stopping**: If no improvement for 15 epochs, stop training

---

## 5. Monitor Training (Did It Work?)

```python
# ─────────────────────────────────────────────────────────
# STEP 5: Check Training Results
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5: Training Diagnostics")
print("=" * 60)

# Plot training curves
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Training loss over epochs
train_loss = model.history['train_loss_epoch']['train_loss_epoch'].values
val_loss = model.history['validation_loss']['validation_loss'].values

# Align lengths (validation may have fewer entries)
epochs_train = range(1, len(train_loss) + 1)
epochs_val = range(1, len(val_loss) + 1)

axes[0].plot(epochs_train, train_loss, 'b-', label='Training Loss', linewidth=2)
axes[0].plot(epochs_val, val_loss, 'r-', label='Validation Loss', linewidth=2)
axes[0].set_xlabel('Epoch', fontsize=12)
axes[0].set_ylabel('Loss (ELBO)', fontsize=12)
axes[0].set_title('Training Progress', fontsize=14)
axes[0].legend(fontsize=11)
axes[0].grid(True, alpha=0.3)

# Plot 2: Check for overfitting
if len(val_loss) > 5:
    gap = train_loss[:len(val_loss)] - val_loss
    axes[1].plot(range(1, len(gap) + 1), gap, 'g-', linewidth=2)
    axes[1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Train - Validation Loss', fontsize=12)
    axes[1].set_title('Overfitting Check\n(Large negative = overfitting)', fontsize=14)
    axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('figures/day05_training_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved figures/day05_training_curves.png")
```

### How to Read Training Curves

| What You See | What It Means | Is It Good? |
|-------------|--------------|-------------|
| Both losses going down | Model is learning | Yes! |
| Both losses flat | Model converged | Good (training done) |
| Training loss down, validation up | Overfitting | Bad (reduce epochs) |
| Both losses very noisy | Learning rate too high | Reduce learning rate |
| Training stopped early | Early stopping triggered | Usually good! |

---

## 6. Save the Model

```python
# ─────────────────────────────────────────────────────────
# STEP 6: Save the Trained Model
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 6: Saving Model")
print("=" * 60)

model.save("models/mrvi_heart_atlas", overwrite=True)
print("  Model saved to models/mrvi_heart_atlas/")
print("  You can reload it later with:")
print("    model = MRVI.load('models/mrvi_heart_atlas', adata=adata)")
```

---

## 7. Verify the Model Works

```python
# ─────────────────────────────────────────────────────────
# STEP 7: Quick Sanity Check
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 7: Quick Sanity Check")
print("=" * 60)

# Get cell-level latent representations
u = model.get_latent_representation(give_z=False)  # Cell embedding (u)
z = model.get_latent_representation(give_z=True)    # Sample-aware embedding (z)

print(f"\n  Cell embedding (u) shape: {u.shape}")
print(f"  Sample-aware embedding (z) shape: {z.shape}")
print(f"\n  u captures: WHAT type of cell (shared across samples)")
print(f"  z captures: HOW this cell type looks in each specific sample")

# Check that u is different from z
correlation = np.corrcoef(u[:, 0], z[:, 0])[0, 1]
print(f"\n  Correlation between u and z (first dim): {correlation:.3f}")
print(f"  (They should be related but NOT identical)")
```

---

## 8. Understanding Training Parameters (Deep Dive)

### Parameters You Might Want to Change

```python
# For reference - these are the defaults inside MrVI:
# model.train(
#     max_epochs=100,           # Usually enough. Increase for complex data.
#     batch_size=256,           # Increase for large datasets (512, 1024)
#     early_stopping=True,      # Almost always keep True
#     train_size=0.9,           # Standard 90/10 split
#     plan_kwargs={
#         "lr": 2e-3,            # Learning rate. Lower = slower but more stable
#         "n_epochs_kl_warmup": 20,  # KL warmup period
#         "weight_decay": 1e-8,  # L2 regularization (very small)
#     }
# )
```

### When to Change Parameters

| Situation | Parameter | Change |
|-----------|-----------|--------|
| Training too slow | `batch_size` | Increase (512, 1024) |
| Loss still decreasing at epoch 100 | `max_epochs` | Increase (200, 400) |
| Loss very noisy | `lr` (in plan_kwargs) | Decrease (1e-3, 5e-4) |
| Loss plateaus early | `lr` (in plan_kwargs) | Increase (5e-3) |
| Large dataset (>100k cells) | `batch_size` | Increase (512+) |
| Small dataset (<5k cells) | `max_epochs` | Increase (200+) |

---

## 9. Common Errors and Fixes

| Error | Cause | Fix |
|-------|-------|-----|
| "setup_anndata must be called first" | Forgot to register data | Call `MRVI.setup_anndata(adata, ...)` |
| CUDA out of memory | GPU doesn't have enough memory | Reduce `batch_size` or use CPU |
| "categories mismatch" | Data changed after setup | Re-run `setup_anndata` |
| Loss is NaN | Learning rate too high or bad data | Check for NaN/Inf in data, reduce lr |
| Training takes forever | Dataset too large / no GPU | Use GPU or subsample data |

---

## Complete Day 5 Script (Copy-Paste Ready)

The complete script is available at: `code/day05_train_mrvi.py`

---

## Summary of Day 5

Today you:
- **Set up MrVI** with `setup_anndata()` - told the model about samples, batches, and labels
- **Created the model** with `MRVI(adata)`
- **Trained the model** with `model.train()` - default settings work well
- **Monitored training** with loss curves - both losses should decrease
- **Saved the model** for future use
- **Got first results**: cell embeddings (u) and sample-aware embeddings (z)

Tomorrow we'll extract and visualize the latent representations!

---

**Previous: [Day 4 - How MrVI Works](DAY_04_How_MrVI_Works.md)** | **Next: [Day 6 - Exploring Latent Representations](DAY_06_Latent_Representations.md)**
