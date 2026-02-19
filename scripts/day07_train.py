"""
Day 7: Train MrVI Model
========================
Trains MrVI on the preprocessed dataset and saves the model.

Usage:
    python scripts/day07_train.py
"""

import scanpy as sc
import scvi
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings('ignore')

DATA_IN = "data/preprocessed_dataset.h5ad"
MODEL_DIR = "models/mrvi_trained"

print("=" * 60)
print("MrVI Tutorial — Day 7: Training")
print("=" * 60)

# --- Step 1: Load Data ---
print("\nStep 1: Loading preprocessed data...")
adata = sc.read_h5ad(DATA_IN)
print(f"  Shape: {adata.shape[0]} cells x {adata.shape[1]} genes")
print(f"  Samples: {adata.obs['sample'].nunique()}")
print(f"  Batches: {adata.obs['batch'].nunique()}")

assert 'counts' in adata.layers, "Raw counts not found! Re-run day04_preprocess.py"

# --- Step 2: Register Data ---
print("\nStep 2: Registering data with scvi-tools...")
scvi.external.MRVI.setup_anndata(
    adata,
    layer="counts",
    sample_key="sample",
    batch_key="batch",
)
print("  Data registered.")

# --- Step 3: Create Model ---
print("\nStep 3: Creating MrVI model...")
model = scvi.external.MRVI(
    adata,
    n_latent=30,
    n_latent_u=5,
)
n_params = sum(p.numel() for p in model.module.parameters())
print(f"  n_latent (z): 30")
print(f"  n_latent_u (u): 5")
print(f"  Total parameters: {n_params:,}")

# --- Step 4: Train ---
print("\nStep 4: Training...")
print(f"  GPU available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  GPU: {torch.cuda.get_device_name(0)}")

model.train(
    max_epochs=150,
    batch_size=256,
    early_stopping=True,
    early_stopping_patience=15,
    check_val_every_n_epoch=1,
    plan_kwargs={
        "lr": 1e-3,
        "n_epochs_kl_warmup": 20,
    },
)
print("  Training complete!")

# --- Step 5: Plot Training Curves ---
print("\nStep 5: Plotting training curves...")
os.makedirs('figures', exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

train_loss = model.history["elbo_train"]
val_loss = model.history["elbo_validation"]

axes[0].plot(train_loss.index, train_loss.values, label='Training', alpha=0.8)
axes[0].plot(val_loss.index, val_loss.values, label='Validation', alpha=0.8)
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('ELBO')
axes[0].set_title('Training Progress (Full)')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

skip = min(5, len(train_loss) - 1)
axes[1].plot(train_loss.index[skip:], train_loss.values[skip:], label='Training', alpha=0.8)
axes[1].plot(val_loss.index[skip:], val_loss.values[skip:], label='Validation', alpha=0.8)
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('ELBO')
axes[1].set_title(f'Training Progress (from epoch {skip})')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('figures/training_curves.png', dpi=150, bbox_inches='tight')
print("  Saved: figures/training_curves.png")

print(f"\n  Final training ELBO: {train_loss.values[-1][0]:.2f}")
print(f"  Final validation ELBO: {val_loss.values[-1][0]:.2f}")
print(f"  Total epochs: {len(train_loss)}")

# --- Step 6: Save Model ---
print("\nStep 6: Saving model...")
os.makedirs(os.path.dirname(MODEL_DIR), exist_ok=True)
model.save(MODEL_DIR, overwrite=True, save_anndata=True)
print(f"  Saved to: {MODEL_DIR}/")

print(f"\n{'=' * 60}")
print("Training complete! Ready for Day 8 (visualization).")
print(f"{'=' * 60}")
