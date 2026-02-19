# Deep Generative Modeling of Sample-Level Heterogeneity in Single-Cell Genomics

## A Beginner-Friendly 10-Day Tutorial

**Paper:** Boyeau, P., Hong, J., Gayoso, A., Jordan, M., Azizi, E., & Yosef, N. (2024). "Deep generative modeling of sample-level heterogeneity in single-cell genomics." *Nature Methods*.

**Tool:** MrVI (Multi-resolution Variational Inference) - available in [scvi-tools](https://scvi-tools.org/)

---

## What Is This?

This is a complete, beginner-friendly tutorial that walks you through the MrVI paper **step by step, from Day 1 to Day 10**. By the end, you will:

- Understand the paper's theory and motivation
- Load and preprocess real single-cell RNA-seq data (Human Cell Atlas Heart dataset)
- Train a deep generative model (MrVI)
- Reproduce key results: embeddings, sample distances, differential expression, and differential abundance
- Create publication-quality figures

**No prior deep learning experience needed!** Everything is explained in simple language.

---

## Tutorial Structure

| Day | Topic | What You Learn |
|-----|-------|---------------|
| [Day 1](tutorial/DAY_01_What_Is_This_Paper_About.md) | The Big Picture | What problem does the paper solve? Why should you care? |
| [Day 2](tutorial/DAY_02_Understanding_The_Data.md) | Understanding the Data | AnnData format, Heart Cell Atlas, exploring metadata |
| [Day 3](tutorial/DAY_03_Preprocessing_The_Data.md) | Preprocessing | Gene filtering, HVG selection, preparing raw counts for MrVI |
| [Day 4](tutorial/DAY_04_How_MrVI_Works.md) | Theory (Made Simple) | VAEs, two-level architecture, Negative Binomial, ELBO |
| [Day 5](tutorial/DAY_05_Training_MrVI.md) | Training MrVI | Setup, training, monitoring, saving the model |
| [Day 6](tutorial/DAY_06_Latent_Representations.md) | Latent Representations | Cell embedding (u) vs sample-aware embedding (z), UMAP |
| [Day 7](tutorial/DAY_07_Sample_Distances.md) | Sample Distances | Cell-type-specific distances, heatmaps, dendrograms |
| [Day 8](tutorial/DAY_08_Differential_Expression.md) | Differential Expression | Finding gender-specific genes, volcano plots |
| [Day 9](tutorial/DAY_09_Advanced_Analysis.md) | Advanced Analysis | Differential abundance, normalized expression, quality |
| [Day 10](tutorial/DAY_10_Putting_It_All_Together.md) | Full Pipeline | Complete reproduction, all figures, summary |

---

## Runnable Code Scripts

Each day has a corresponding Python script in the `code/` folder:

| Script | Description |
|--------|-------------|
| [`code/day02_explore_data.py`](code/day02_explore_data.py) | Explore the Heart Cell Atlas dataset |
| [`code/day03_preprocess.py`](code/day03_preprocess.py) | Preprocess data for MrVI |
| [`code/day05_train_mrvi.py`](code/day05_train_mrvi.py) | Train the MrVI model |
| [`code/day06_embeddings.py`](code/day06_embeddings.py) | Extract and visualize embeddings |
| [`code/day07_sample_distances.py`](code/day07_sample_distances.py) | Compute sample distances |
| [`code/day08_differential_expression.py`](code/day08_differential_expression.py) | Differential expression analysis |
| [`code/day10_full_pipeline.py`](code/day10_full_pipeline.py) | **Complete pipeline in one script** |

---

## Quick Start

```bash
# 1. Install dependencies
pip install scvi-tools scanpy anndata matplotlib numpy pandas scipy scikit-learn leidenalg

# 2. Run the complete pipeline (reproduces all results)
cd code
python3 day10_full_pipeline.py

# Or follow day-by-day:
python3 day02_explore_data.py
python3 day03_preprocess.py
python3 day05_train_mrvi.py
python3 day06_embeddings.py
python3 day07_sample_distances.py
python3 day08_differential_expression.py
```

---

## Dataset

The tutorial uses the **Human Cell Atlas Heart dataset** (subsampled), which downloads automatically:

- **18,641 cells** from **14 donors**
- **26,662 genes** (reduced to 2,000 HVGs)
- **145 unique samples** (donor x heart region)
- **11 cell types** including cardiomyocytes, endothelial, fibroblast, immune cells
- Metadata: age, gender, heart region (LV, RV, LA, RA, apex, septum)

---

## Key Concepts Explained

### What Is MrVI?

MrVI (Multi-resolution Variational Inference) is a deep generative model that analyzes **how cells differ across biological samples** (patients, conditions, time points). Unlike traditional methods, it:

1. **Separates cell identity from sample effects** using two latent variables (u and z)
2. **Provides cell-type-specific sample comparisons** (different cell types can show different patterns)
3. **Works at multiple resolutions**: cell-level, sample-level, and gene-level
4. **Quantifies uncertainty** in all results

### The Two-Level Architecture

```
Gene Expression → [Encoder] → Cell Embedding (u): "What type of cell?"
                                    ↓
                  + Sample Info → Sample Embedding (z): "How does it look in this sample?"
                                    ↓
                  [Decoder] → Predicted Gene Expression
```

---

## Requirements

- Python 3.9+
- 8GB+ RAM
- ~500MB disk space
- GPU optional (CPU works for this dataset size)

---

## References

1. Boyeau et al. (2024). "Deep generative modeling of sample-level heterogeneity in single-cell genomics." *Nature Methods*.
2. Lopez et al. (2018). "Deep generative modeling for single-cell transcriptomics." *Nature Methods*. (scVI)
3. Litvinukova et al. (2020). "Cells of the adult human heart." *Nature*. (Heart Cell Atlas)
4. scvi-tools: https://scvi-tools.org/
