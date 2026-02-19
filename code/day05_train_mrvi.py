"""
Day 5: Training MrVI on the Heart Cell Atlas
=============================================
Paper: Deep Generative Modeling of Sample-Level Heterogeneity 
       in Single-Cell Genomics (Nature Methods, 2024)
"""

import scvi
import scanpy as sc
import matplotlib.pyplot as plt
import numpy as np
import anndata
import os
import warnings
warnings.filterwarnings('ignore')

scvi.settings.seed = 42
os.makedirs('figures', exist_ok=True)
os.makedirs('models', exist_ok=True)

print("=" * 60)
print("Day 5: Training MrVI")
print("=" * 60)

# Load preprocessed data
print("\nLoading preprocessed data...")
if os.path.exists('data/heart_atlas_preprocessed.h5ad'):
    adata = anndata.read_h5ad('data/heart_atlas_preprocessed.h5ad')
    print(f"  Loaded from file: {adata.n_obs} cells × {adata.n_vars} genes")
else:
    print("  Preprocessed file not found, running preprocessing...")
    adata = scvi.data.heart_cell_atlas_subsampled()
    sc.pp.filter_genes(adata, min_cells=10)
    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=2000, batch_key='donor')
    adata = adata[:, adata.var['highly_variable']].copy()
    adata.X = adata.layers["counts"].copy()
    del adata.layers["counts"]
    print(f"  Preprocessed: {adata.n_obs} cells × {adata.n_vars} genes")

# Setup MrVI
print("\nSetting up MrVI...")
from scvi.external import MRVI

MRVI.setup_anndata(
    adata,
    sample_key="sample",
    batch_key="donor",
    labels_key="cell_type",
    backend="torch",
)
print("  sample_key='sample' ({} unique)".format(adata.obs['sample'].nunique()))
print("  batch_key='donor' ({} unique)".format(adata.obs['donor'].nunique()))
print("  labels_key='cell_type' ({} unique)".format(adata.obs['cell_type'].nunique()))

# Create model
model = MRVI(adata)
print(f"\nModel created!")

# Train
print("\nTraining MrVI (this may take a few minutes)...")
model.train(
    max_epochs=100,
    batch_size=256,
    early_stopping=True,
    train_size=0.9,
)
epochs = len(model.history['train_loss_epoch'])
print(f"Training complete! Epochs: {epochs}")

# Plot training curves
fig, ax = plt.subplots(1, 1, figsize=(10, 6))
train_loss = model.history['train_loss_epoch']['train_loss_epoch'].values
val_loss = model.history['validation_loss']['validation_loss'].values
ax.plot(range(1, len(train_loss)+1), train_loss, 'b-', label='Training', linewidth=2)
ax.plot(range(1, len(val_loss)+1), val_loss, 'r-', label='Validation', linewidth=2)
ax.set_xlabel('Epoch', fontsize=12)
ax.set_ylabel('Loss (ELBO)', fontsize=12)
ax.set_title('MrVI Training Progress', fontsize=14)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figures/day05_training_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved figures/day05_training_curves.png")

# Sanity check
u = model.get_latent_representation(give_z=False)
z = model.get_latent_representation(give_z=True)
print(f"\nCell embedding (u): {u.shape}")
print(f"Sample-aware embedding (z): {z.shape}")

# Save model
model.save("models/mrvi_heart_atlas", overwrite=True)
print("\nModel saved to models/mrvi_heart_atlas/")
print("Day 5 complete!")
