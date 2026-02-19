# Day 3: Setting Up Your Environment & Getting the Data

Today is hands-on! We will install everything we need and download the datasets used in the paper.

---

## 3.1 What Software Do We Need?

Here is every package and why we need it:

| Package | Why We Need It |
|---|---|
| **Python 3.10+** | Programming language for everything |
| **scvi-tools** | Contains the MrVI model implementation |
| **scanpy** | The standard toolkit for single-cell analysis |
| **anndata** | Data structure for single-cell data |
| **torch** (PyTorch) | Deep learning framework (powers scvi-tools) |
| **jax** (optional) | Alternative deep learning framework (MrVI also has a JAX version) |
| **matplotlib** | Making plots |
| **seaborn** | Making prettier plots |
| **pandas** | Working with tables |
| **numpy** | Working with numbers/arrays |
| **scipy** | Scientific computing (distances, clustering) |
| **scikit-learn** | Machine learning utilities |
| **pymde** | Minimum-distortion embedding (alternative to UMAP) |

---

## 3.2 Installation (Step by Step)

### Option A: Using Conda (Recommended)

```bash
# Step 1: Create a fresh environment
conda create -n mrvi python=3.10 -y

# Step 2: Activate it
conda activate mrvi

# Step 3: Install PyTorch (with GPU support if you have one)
# For GPU (NVIDIA):
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# For CPU only:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Step 4: Install scvi-tools with all dependencies
pip install scvi-tools

# Step 5: Install additional packages we need
pip install scanpy pymde scikit-learn seaborn leidenalg
```

### Option B: Using pip only

```bash
# Create a virtual environment
python -m venv mrvi_env
source mrvi_env/bin/activate  # On Windows: mrvi_env\Scripts\activate

# Install everything
pip install scvi-tools scanpy pymde scikit-learn seaborn leidenalg torch
```

### Option C: Google Colab (No Installation Needed!)

If you do not have a powerful computer, use Google Colab (free GPU!):

```python
# Run this in the first cell of your Colab notebook:
!pip install scvi-tools scanpy pymde leidenalg
```

---

## 3.3 Verify Your Installation

Run this script to make sure everything works:

```python
# scripts/day03_setup.py — Run this to verify your setup

import sys
print(f"Python version: {sys.version}")

import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

import scvi
print(f"scvi-tools version: {scvi.__version__}")

import scanpy as sc
print(f"scanpy version: {sc.__version__}")

import anndata
print(f"anndata version: {anndata.__version__}")

import numpy as np
print(f"numpy version: {np.__version__}")

import pandas as pd
print(f"pandas version: {pd.__version__}")

import matplotlib
print(f"matplotlib version: {matplotlib.__version__}")

print("\n All packages installed successfully!")
```

Expected output (versions may differ):

```
Python version: 3.10.x
PyTorch version: 2.x.x
CUDA available: True (or False if no GPU)
scvi-tools version: 1.x.x
scanpy version: 1.x.x
...
All packages installed successfully!
```

---

## 3.4 Understanding the Datasets

The paper uses several datasets. Here is a detailed breakdown:

### Dataset 1: PBMC 68K (Semi-Synthetic) — OUR PRIMARY DATASET

**What are PBMCs?** Peripheral Blood Mononuclear Cells — immune cells from blood. They include:
- **T cells** (fight infections)
- **B cells** (make antibodies)
- **Monocytes** (eat foreign particles)
- **NK cells** (natural killer cells — kill infected cells)
- **Dendritic cells** (alert other immune cells)

**Why "semi-synthetic"?** The cells are real, but the authors artificially divided them into "samples" and added known sample-level differences. This way, we know the ground truth and can check if MrVI finds it correctly.

**Structure:**
- ~68,000 cells
- 32 artificial samples
- Known differences between sample groups
- 3,000 highly variable genes

### Dataset 2: Haniffa COVID-19 (Real)

**What is it?** Immune cells from the blood of COVID-19 patients at different severities, plus healthy controls.

**Key features:**
- ~600,000 cells
- 130+ patient samples
- Samples from multiple processing sites (batch effects!)
- Multiple disease severities (healthy, mild, severe, critical)

### Dataset 3: SciPlex (Drug Perturbation)

**What is it?** Cancer cell lines treated with different drugs at different doses.

**Key features:**
- ~200,000 cells
- 100+ drug-dose combinations (each is a "sample")
- Known dose-response curves to validate against
- Multiple cell lines (A549, K562, MCF7)

---

## 3.5 Downloading the Data

### Method 1: Using scvi-tools Built-in Datasets (Easiest)

scvi-tools provides easy access to common datasets:

```python
import scanpy as sc
import scvi

# Download a PBMC dataset
adata = sc.datasets.pbmc3k()
print(f"Downloaded: {adata.shape[0]} cells, {adata.shape[1]} genes")
print(adata)
```

### Method 2: Downloading the Paper's Exact Datasets

For reproducing the paper, we need the exact datasets they used. The easiest publicly accessible datasets are:

```python
import scanpy as sc
import numpy as np
import os

data_dir = "data"
os.makedirs(data_dir, exist_ok=True)

# Option A: Use a PBMC dataset and create semi-synthetic samples
# This is what the paper does — takes real cells and creates artificial samples

# Download 10x Genomics PBMC dataset
adata = sc.read_10x_mtx(
    "data/filtered_gene_bc_matrices/hg19/",  # if you have downloaded it
    var_names='gene_symbols',
    cache=True
)

# Option B: A simpler approach — use scanpy's built-in datasets
# and create our own multi-sample structure (we will do this!)
adata = sc.datasets.pbmc68k_reduced()
print(f"Shape: {adata.shape}")  # cells x genes
print(f"Observations (metadata columns): {list(adata.obs.columns)}")
```

### Method 3: Creating a Multi-Sample Dataset from Scratch

Since we want to demonstrate MrVI's core functionality, we will create a suitable dataset. This mirrors what the paper does for the semi-synthetic benchmarks:

```python
import scanpy as sc
import numpy as np
import anndata as ad

def create_multisample_dataset(n_cells=10000, n_genes=2000, n_samples=16, n_batches=2):
    """
    Create a simulated multi-sample scRNA-seq dataset.
    
    This mimics the paper's semi-synthetic setup:
    - Multiple cell types
    - Multiple samples (donors)
    - Batch effects
    - Sample-specific gene expression differences
    """
    np.random.seed(42)
    
    n_cell_types = 4
    cells_per_type = n_cells // n_cell_types
    
    cell_types = []
    sample_ids = []
    batch_ids = []
    
    all_counts = []
    
    for ct in range(n_cell_types):
        # Base expression for this cell type
        base_rate = np.random.exponential(0.5, n_genes)
        # Some genes are cell-type markers (highly expressed)
        marker_start = ct * (n_genes // n_cell_types)
        marker_end = marker_start + 50
        base_rate[marker_start:marker_end] *= 10
        
        for cell_i in range(cells_per_type):
            sample = np.random.randint(0, n_samples)
            batch = sample % n_batches
            
            # Add sample-specific effect (the signal MrVI should find)
            sample_effect = np.random.normal(0, 0.1, n_genes)
            if sample < n_samples // 2:
                # Group A samples: upregulate genes 0-20 in cell type 0
                if ct == 0:
                    sample_effect[:20] += 1.0
            
            # Add batch effect (noise MrVI should remove)
            batch_effect = np.zeros(n_genes)
            if batch == 1:
                batch_effect = np.random.normal(0.3, 0.1, n_genes)
            
            # Generate counts
            rate = np.maximum(base_rate + sample_effect + batch_effect, 0.01)
            library_size = np.random.lognormal(8, 0.5)
            probs = rate / rate.sum()
            counts = np.random.multinomial(int(library_size), probs)
            
            all_counts.append(counts)
            cell_types.append(f"CellType_{ct}")
            sample_ids.append(f"Sample_{sample:02d}")
            batch_ids.append(f"Batch_{batch}")
    
    import pandas as pd
    X = np.array(all_counts)
    obs = pd.DataFrame({
        'cell_type': cell_types,
        'sample': sample_ids,
        'batch': batch_ids,
    })
    obs.index = [f"Cell_{i}" for i in range(len(obs))]
    
    var = pd.DataFrame(index=[f"Gene_{i}" for i in range(n_genes)])
    
    adata = ad.AnnData(X=X.astype(np.float32), obs=obs, var=var)
    return adata

# Create the dataset
adata = create_multisample_dataset()
print(f"Created dataset: {adata.shape[0]} cells x {adata.shape[1]} genes")
print(f"Samples: {adata.obs['sample'].nunique()}")
print(f"Batches: {adata.obs['batch'].nunique()}")
print(f"Cell types: {adata.obs['cell_type'].nunique()}")
print(f"\nSample distribution:")
print(adata.obs['sample'].value_counts().head(10))
```

---

## 3.6 First Look at the Data

Let us explore what the data looks like:

```python
import scanpy as sc
import matplotlib.pyplot as plt

# Basic statistics
print("=== Data Overview ===")
print(f"Number of cells: {adata.shape[0]}")
print(f"Number of genes: {adata.shape[1]}")
print(f"Sparsity: {(adata.X == 0).mean():.1%} of values are zero")
print(f"Mean counts per cell: {adata.X.sum(axis=1).mean():.0f}")
print(f"Mean counts per gene: {adata.X.sum(axis=0).mean():.1f}")

# Cell type distribution
print("\n=== Cell Types ===")
print(adata.obs['cell_type'].value_counts())

# Sample distribution
print("\n=== Samples ===")
print(f"Number of unique samples: {adata.obs['sample'].nunique()}")

# Batch distribution
print("\n=== Batches ===")
print(adata.obs['batch'].value_counts())
```

---

## 3.7 Saving and Loading Data

```python
# Save the dataset for later use
adata.write("data/tutorial_dataset.h5ad")
print("Dataset saved to data/tutorial_dataset.h5ad")

# To load it later:
# adata = sc.read_h5ad("data/tutorial_dataset.h5ad")
```

---

## 3.8 Summary of Day 3

| What We Did | Why |
|---|---|
| Installed Python packages | Need the tools to run MrVI |
| Verified the installation | Make sure nothing is broken |
| Learned about the datasets | Know what we are working with |
| Downloaded/created data | Have something to analyze |
| Explored the data | Understand its structure before modeling |

---

## What is Next?

Tomorrow (Day 4), we will preprocess the data — quality control, normalization, highly variable gene selection — all the standard steps before running any model.

---

[← Day 2](day02_background.md) | [Day 4 →](day04_preprocessing.md)
