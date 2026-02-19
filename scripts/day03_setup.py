"""
Day 3: Environment Setup & Data Download
=========================================
This script verifies your installation and creates a tutorial dataset.

Usage:
    python scripts/day03_setup.py
"""

import sys
import os

print("=" * 60)
print("MrVI Tutorial — Day 3: Environment Setup")
print("=" * 60)

# --- Check Python Version ---
print(f"\nPython version: {sys.version}")
assert sys.version_info >= (3, 9), "Python 3.9+ is required!"

# --- Check Packages ---
print("\nChecking packages...")

packages = {}
try:
    import torch
    packages['torch'] = torch.__version__
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
except ImportError:
    print("  PyTorch: NOT INSTALLED — run: pip install torch")

try:
    import scvi
    packages['scvi'] = scvi.__version__
    print(f"  scvi-tools: {scvi.__version__}")
except ImportError:
    print("  scvi-tools: NOT INSTALLED — run: pip install scvi-tools")

try:
    import scanpy as sc
    packages['scanpy'] = sc.__version__
    print(f"  scanpy: {sc.__version__}")
except ImportError:
    print("  scanpy: NOT INSTALLED — run: pip install scanpy")

try:
    import anndata
    packages['anndata'] = anndata.__version__
    print(f"  anndata: {anndata.__version__}")
except ImportError:
    print("  anndata: NOT INSTALLED — run: pip install anndata")

try:
    import numpy as np
    packages['numpy'] = np.__version__
    print(f"  numpy: {np.__version__}")
except ImportError:
    print("  numpy: NOT INSTALLED — run: pip install numpy")

try:
    import pandas as pd
    packages['pandas'] = pd.__version__
    print(f"  pandas: {pd.__version__}")
except ImportError:
    print("  pandas: NOT INSTALLED — run: pip install pandas")

try:
    import matplotlib
    packages['matplotlib'] = matplotlib.__version__
    print(f"  matplotlib: {matplotlib.__version__}")
except ImportError:
    print("  matplotlib: NOT INSTALLED — run: pip install matplotlib")

try:
    import seaborn
    packages['seaborn'] = seaborn.__version__
    print(f"  seaborn: {seaborn.__version__}")
except ImportError:
    print("  seaborn: NOT INSTALLED — run: pip install seaborn")

try:
    import scipy
    packages['scipy'] = scipy.__version__
    print(f"  scipy: {scipy.__version__}")
except ImportError:
    print("  scipy: NOT INSTALLED — run: pip install scipy")

try:
    import sklearn
    packages['sklearn'] = sklearn.__version__
    print(f"  scikit-learn: {sklearn.__version__}")
except ImportError:
    print("  scikit-learn: NOT INSTALLED — run: pip install scikit-learn")

required = ['torch', 'scvi', 'scanpy', 'anndata', 'numpy', 'pandas', 'matplotlib']
missing = [p for p in required if p not in packages]

if missing:
    print(f"\nMISSING REQUIRED PACKAGES: {missing}")
    print("Install them with:")
    print("  pip install scvi-tools scanpy matplotlib seaborn")
    sys.exit(1)

print("\nAll required packages installed!")

# --- Create Dataset ---
print("\n" + "=" * 60)
print("Creating tutorial dataset...")
print("=" * 60)

import numpy as np
import pandas as pd
import anndata as ad

def create_multisample_dataset(n_cells=10000, n_genes=2000, n_samples=16, n_batches=2):
    """Create a simulated multi-sample scRNA-seq dataset."""
    np.random.seed(42)

    n_cell_types = 4
    cells_per_type = n_cells // n_cell_types

    cell_types = []
    sample_ids = []
    batch_ids = []
    all_counts = []

    ct_names = ['T_cell', 'B_cell', 'Monocyte', 'NK_cell']

    for ct_idx, ct_name in enumerate(ct_names):
        base_rate = np.random.exponential(0.5, n_genes)
        marker_start = ct_idx * (n_genes // n_cell_types)
        marker_end = marker_start + 50
        base_rate[marker_start:marker_end] *= 10

        for cell_i in range(cells_per_type):
            sample = np.random.randint(0, n_samples)
            batch = sample % n_batches

            sample_effect = np.random.normal(0, 0.1, n_genes)
            if sample < n_samples // 2:
                if ct_idx == 0:
                    sample_effect[:20] += 1.0

            batch_effect = np.zeros(n_genes)
            if batch == 1:
                batch_effect = np.random.normal(0.3, 0.1, n_genes)

            rate = np.maximum(base_rate + sample_effect + batch_effect, 0.01)
            library_size = np.random.lognormal(8, 0.5)
            probs = rate / rate.sum()
            counts = np.random.multinomial(int(library_size), probs)

            all_counts.append(counts)
            cell_types.append(ct_name)
            sample_ids.append(f"Sample_{sample:02d}")
            batch_ids.append(f"Batch_{batch}")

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


os.makedirs("data", exist_ok=True)
adata = create_multisample_dataset()
adata.write("data/tutorial_dataset.h5ad")

print(f"\nDataset created: {adata.shape[0]} cells x {adata.shape[1]} genes")
print(f"Samples: {adata.obs['sample'].nunique()}")
print(f"Batches: {adata.obs['batch'].nunique()}")
print(f"Cell types: {adata.obs['cell_type'].nunique()}")
print(f"Saved to: data/tutorial_dataset.h5ad")

print("\n" + "=" * 60)
print("Setup complete! You're ready for Day 4.")
print("=" * 60)
