# Day 7: Training MrVI on Real Data

Today is the big day — we actually run MrVI! We will set up the model, train it, and understand every line of output.

---

## 7.1 Recap: What We Need

Before training MrVI, make sure you have:

| Requirement | Check |
|---|---|
| Preprocessed AnnData file | `data/preprocessed_dataset.h5ad` |
| Raw counts stored | `adata.layers['counts']` |
| Sample labels | `adata.obs['sample']` |
| Batch labels | `adata.obs['batch']` |
| Python environment | All packages installed |

---

## 7.2 The Training Script (Complete, Annotated)

Here is the complete training script with every line explained:

```python
"""
Day 7: Train MrVI on our dataset.
This script trains the MrVI model and saves it for analysis in Days 8-10.

Usage:
    python scripts/day07_train.py
"""

import scanpy as sc
import scvi
import torch
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# STEP 1: Load the preprocessed data
# ============================================================
print("=" * 60)
print("STEP 1: Loading preprocessed data")
print("=" * 60)

adata = sc.read_h5ad("data/preprocessed_dataset.h5ad")

print(f"Loaded: {adata.shape[0]} cells x {adata.shape[1]} genes")
print(f"Samples: {adata.obs['sample'].nunique()}")
print(f"Batches: {adata.obs['batch'].nunique()}")
print(f"Layers available: {list(adata.layers.keys())}")

# Verify raw counts exist
assert 'counts' in adata.layers, "Raw counts not found! Re-run preprocessing."
print(f"Raw counts range: [{adata.layers['counts'].min()}, {adata.layers['counts'].max()}]")

# ============================================================
# STEP 2: Register the data with scvi-tools
# ============================================================
print("\n" + "=" * 60)
print("STEP 2: Registering data with scvi-tools")
print("=" * 60)

# This tells scvi-tools:
# - Where the count data is (layer='counts')
# - Which column is the sample ID (sample_key)
# - Which column is the batch (categorical_nuisance_keys)
# - Which column has cell type labels (labels_key) — optional but helps

scvi.external.MRVI.setup_anndata(
    adata,
    layer="counts",                              # Use raw counts
    sample_key="sample",                         # Column with sample/patient IDs
    batch_key="batch",                           # Column with batch/site IDs
)

print("Data registered successfully!")
print(f"  - Count layer: 'counts'")
print(f"  - Sample key: 'sample' ({adata.obs['sample'].nunique()} samples)")
print(f"  - Batch key: 'batch' ({adata.obs['batch'].nunique()} batches)")

# ============================================================
# STEP 3: Create the MrVI model
# ============================================================
print("\n" + "=" * 60)
print("STEP 3: Creating MrVI model")
print("=" * 60)

# Model hyperparameters — these match the paper
model = scvi.external.MRVI(
    adata,
    n_latent=30,           # Dimension of z (sample-aware latent space)
    n_latent_u=5,          # Dimension of u (sample-unaware latent space)
)

print(f"Model created!")
print(f"  - n_latent (z dimension): 30")
print(f"  - n_latent_u (u dimension): 5")
print(f"  - Total parameters: {sum(p.numel() for p in model.module.parameters()):,}")

# ============================================================
# STEP 4: Train the model
# ============================================================
print("\n" + "=" * 60)
print("STEP 4: Training MrVI")
print("=" * 60)
print("This may take 5-30 minutes depending on your hardware...")
print(f"  - GPU available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  - GPU: {torch.cuda.get_device_name(0)}")

# Training parameters — matching the paper
model.train(
    max_epochs=200,                     # Maximum epochs (paper uses up to 400)
    batch_size=256,                     # Cells per mini-batch
    early_stopping=True,               # Stop if no improvement
    early_stopping_patience=20,        # Wait 20 epochs before stopping
    check_val_every_n_epoch=1,         # Check validation every epoch
    plan_kwargs={
        "lr": 1e-3,                    # Learning rate
        "n_epochs_kl_warmup": 25,      # KL warmup period
    },
)

print("\nTraining complete!")

# ============================================================
# STEP 5: Check training history
# ============================================================
print("\n" + "=" * 60)
print("STEP 5: Checking training results")
print("=" * 60)

# Plot training curves
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Training loss
train_loss = model.history["elbo_train"]
val_loss = model.history["elbo_validation"]

axes[0].plot(train_loss.index, train_loss.values, label='Training ELBO', alpha=0.8)
axes[0].plot(val_loss.index, val_loss.values, label='Validation ELBO', alpha=0.8)
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('ELBO')
axes[0].set_title('Training Progress')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Plot 2: Training loss (zoomed in, skipping first few epochs)
skip = 5
axes[1].plot(train_loss.index[skip:], train_loss.values[skip:], label='Training', alpha=0.8)
axes[1].plot(val_loss.index[skip:], val_loss.values[skip:], label='Validation', alpha=0.8)
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('ELBO')
axes[1].set_title(f'Training Progress (from epoch {skip})')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
os.makedirs('figures', exist_ok=True)
plt.savefig('figures/training_curves.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: figures/training_curves.png")

# Print final metrics
print(f"\nFinal training ELBO: {train_loss.values[-1][0]:.2f}")
print(f"Final validation ELBO: {val_loss.values[-1][0]:.2f}")
print(f"Total epochs trained: {len(train_loss)}")

# ============================================================
# STEP 6: Save the trained model
# ============================================================
print("\n" + "=" * 60)
print("STEP 6: Saving trained model")
print("=" * 60)

os.makedirs('models', exist_ok=True)
model.save("models/mrvi_trained", overwrite=True, save_anndata=True)
print("Model saved to: models/mrvi_trained/")
print("You can reload it later with:")
print('  model = scvi.external.MRVI.load("models/mrvi_trained")')
```

---

## 7.3 Understanding the Training Output

When you run the training, you will see output like this:

```
Epoch 1/200:  100%|████████| 39/39 [00:02<00:00]
Train ELBO: -12500.3, Val ELBO: -12450.1
Epoch 2/200:  100%|████████| 39/39 [00:02<00:00]
Train ELBO: -11200.5, Val ELBO: -11180.2
...
Epoch 50/200:
Train ELBO: -8500.1, Val ELBO: -8520.3
...
Epoch 150/200:
Train ELBO: -7800.2, Val ELBO: -7850.1
Early stopping at epoch 162
```

### What Each Number Means

| Output | Meaning | Good Sign |
|---|---|---|
| **Epoch** | Training iteration over entire dataset | Progressing |
| **Train ELBO** | Loss on training data (90%) | Decreasing (getting less negative) |
| **Val ELBO** | Loss on held-out validation data (10%) | Decreasing, close to train |
| **Early stopping** | Training stopped because validation wasn't improving | The model converged |

### How to Read Training Curves

```
Good training:                    Bad training (overfitting):
                                  
ELBO ↑    ___________             ELBO ↑    ___________
         /                                 /
        /   Train ≈ Val                   / Train keeps improving
       /                                 /      Val gets WORSE
      /                                 /  ←--- Val starts going up
     /                                 /______
    /                                 
```

If validation ELBO starts going UP while training ELBO continues going DOWN, you are overfitting. Early stopping prevents this.

---

## 7.4 What If Training Fails?

### Common Issues and Fixes

**Issue 1: Out of Memory (OOM)**
```
RuntimeError: CUDA out of memory
```
Fix: Reduce `batch_size` (try 128 or 64) or use CPU.

**Issue 2: NaN Loss**
```
Training loss: nan
```
Fix: Reduce learning rate (try 1e-4), check data for NaN/Inf values.

**Issue 3: Loss Not Decreasing**
```
ELBO stays around -15000 for 50+ epochs
```
Fix: Increase learning rate, extend KL warmup, check data preprocessing.

**Issue 4: Posterior Collapse**
```
KL divergence = 0 or very close to 0
```
Fix: Increase KL warmup epochs, reduce learning rate.

---

## 7.5 Training on Different Datasets

### For the PBMC 68K Semi-Synthetic Dataset (Paper's Benchmark)

```python
# These are the exact settings from the paper
model = scvi.external.MRVI(adata, n_latent=30, n_latent_u=5)
model.train(
    max_epochs=400,
    batch_size=1024,
    early_stopping=True,
    early_stopping_patience=30,
    check_val_every_n_epoch=1,
    plan_kwargs={"lr": 3e-3, "n_epochs_kl_warmup": 50},
)
```

### For the Haniffa COVID-19 Dataset

```python
# Larger dataset, similar settings
model = scvi.external.MRVI(adata, n_latent=30, n_latent_u=5)
model.train(
    max_epochs=400,
    batch_size=1024,
    early_stopping=True,
    early_stopping_patience=30,
    plan_kwargs={"lr": 3e-3, "n_epochs_kl_warmup": 50},
)
```

### For the Crohn's Disease Dataset

```python
# From the reproducibility notebook
model = scvi.external.MRVI(
    adata,
    n_latent=200,       # Larger latent space for complex data
    n_latent_u=10,      # More u dimensions
)
model.train(
    max_epochs=150,
    early_stopping=True,
    plan_kwargs={"lr": 1e-3, "n_epochs_kl_warmup": 25},
)
```

---

## 7.6 How Long Does Training Take?

Approximate training times on different hardware:

| Dataset Size | GPU (V100/A100) | GPU (RTX 3090) | CPU |
|---|---|---|---|
| 10,000 cells | 2-5 min | 3-8 min | 15-30 min |
| 50,000 cells | 5-15 min | 10-20 min | 1-2 hours |
| 100,000 cells | 10-30 min | 15-40 min | 2-4 hours |
| 500,000 cells | 30-60 min | 45-90 min | 8-12 hours |

GPU is strongly recommended for datasets larger than 50,000 cells.

---

## 7.7 Verifying the Model (Quick Sanity Checks)

After training, run these checks to make sure the model is reasonable:

```python
# Check 1: Training converged
final_val = model.history["elbo_validation"].values[-1][0]
print(f"Final validation ELBO: {final_val:.2f}")

# Check 2: Get latent representations
u = model.get_latent_representation(adata, give_z=False)  # Sample-unaware
z = model.get_latent_representation(adata, give_z=True)   # Sample-aware

print(f"u shape: {u.shape}")  # Should be (n_cells, n_latent_u)
print(f"z shape: {z.shape}")  # Should be (n_cells, n_latent)
print(f"u range: [{u.min():.2f}, {u.max():.2f}]")
print(f"z range: [{z.min():.2f}, {z.max():.2f}]")

# Check 3: u should separate cell types
from sklearn.metrics import silhouette_score
sil_u = silhouette_score(
    u[:2000], adata.obs['cell_type'][:2000], sample_size=2000
)
print(f"Silhouette score (u, by cell type): {sil_u:.3f}")
# Should be positive (> 0.1 is decent, > 0.3 is good)

# Check 4: z should show some sample variation
sil_z_sample = silhouette_score(
    z[:2000], adata.obs['sample'][:2000], sample_size=2000
)
print(f"Silhouette score (z, by sample): {sil_z_sample:.3f}")
```

---

## 7.8 Loading a Previously Trained Model

You do not need to retrain every time:

```python
# Save (already done during training)
model.save("models/mrvi_trained", overwrite=True, save_anndata=True)

# Load later
model = scvi.external.MRVI.load("models/mrvi_trained")
print("Model loaded successfully!")

# Or load with new data
model = scvi.external.MRVI.load("models/mrvi_trained", adata=new_adata)
```

---

## 7.9 Summary of Day 7

| Step | What We Did | Why |
|---|---|---|
| Loaded preprocessed data | Need clean data with raw counts | Model requires counts |
| Registered with scvi-tools | Tell the framework where sample/batch info is | Required API step |
| Created MrVI model | Initialized the neural network | Set architecture |
| Trained the model | Optimized parameters on our data | Learn representations |
| Checked training curves | Verify convergence | Ensure quality |
| Saved the model | Store for later use | Don't retrain every time |

### Key Numbers to Remember

| Parameter | Paper's Value | Our Tutorial Value |
|---|---|---|
| n_latent (z dim) | 30 | 30 |
| n_latent_u (u dim) | 5-10 | 5 |
| Learning rate | 3e-3 | 1e-3 |
| Batch size | 1024 | 256 |
| KL warmup | 50 | 25 |
| Max epochs | 400 | 200 |

---

## What is Next?

Tomorrow (Day 8), we extract the latent representations, visualize them, and start understanding what MrVI learned about our data!

---

[← Day 6](day06_math.md) | [Day 8 →](day08_results.md)
