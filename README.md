# Deep Generative Modeling of Sample-Level Heterogeneity in Single-Cell Genomics

## A Beginner-Friendly 10-Day Tutorial for the MrVI Paper

**Paper**: *Deep generative modeling for quantifying sample-level heterogeneity in single-cell omics*
**Authors**: Pierre Boyeau, Justin Hong, Adam Gayoso, Michael Jordan, Elham Azizi, Nir Yosef
**Published**: Nature Methods, 2024
**Code**: [scvi-tools](https://github.com/scverse/scvi-tools) | [MrVI archive](https://github.com/YosefLab/mrvi_archive) | [Reproducibility](https://github.com/YosefLab/mrvi-reproducibility)

---

## What Is This Tutorial?

This is a **complete, beginner-friendly, 10-day tutorial** that walks you through the MrVI paper from scratch. No prior deep learning or single-cell biology experience is needed. Every concept is explained in plain English with real code you can run.

## Tutorial Structure

| Day | Topic | What You Learn |
|-----|-------|----------------|
| **Day 1** | [What Problem Does This Paper Solve?](tutorial/day01_the_problem.md) | The biological problem, why it matters, what existing tools miss |
| **Day 2** | [Background: Single-Cell RNA-seq & Deep Learning Basics](tutorial/day02_background.md) | scRNA-seq data, gene expression, VAEs, latent spaces |
| **Day 3** | [Setting Up Your Environment & Getting the Data](tutorial/day03_setup_and_data.md) | Install everything, download datasets, first look at the data |
| **Day 4** | [Data Preprocessing & Exploration](tutorial/day04_preprocessing.md) | Quality control, HVG selection, normalization, visualization |
| **Day 5** | [Understanding the MrVI Architecture](tutorial/day05_architecture.md) | The two-level VAE, encoder, decoder, sample embeddings |
| **Day 6** | [The Math Behind MrVI (Made Simple)](tutorial/day06_math.md) | Loss function, KL divergence, ELBO, negative binomial distribution |
| **Day 7** | [Training MrVI on Real Data](tutorial/day07_training.md) | Setting up the model, training, monitoring convergence |
| **Day 8** | [Extracting & Visualizing Results](tutorial/day08_results.md) | Latent spaces (u and z), UMAP, sample embeddings |
| **Day 9** | [Advanced Analysis: Sample Distances & Differential Expression](tutorial/day09_advanced_analysis.md) | Cell-specific sample distances, DE analysis, metadata association |
| **Day 10** | [Reproducing Paper Results & Next Steps](tutorial/day10_reproduce_and_next.md) | Reproduce key figures, compare with baselines, extend to your data |

## Runnable Scripts

All runnable Python scripts are in the `scripts/` folder:

| Script | Description |
|--------|-------------|
| `scripts/day03_setup.py` | Environment check and data download |
| `scripts/day04_preprocess.py` | Full preprocessing pipeline |
| `scripts/day07_train.py` | Train MrVI model |
| `scripts/day08_visualize.py` | Extract latent spaces and visualize |
| `scripts/day09_analysis.py` | Sample distance matrices and DE analysis |
| `scripts/day10_reproduce.py` | Reproduce paper figures |

## Quick Start

```bash
# 1. Create a conda environment
conda create -n mrvi python=3.10 -y
conda activate mrvi

# 2. Install dependencies
pip install scvi-tools[tutorials] scanpy matplotlib seaborn pandas numpy

# 3. Run the first script
python scripts/day03_setup.py
```

## Requirements

- Python 3.9+
- GPU recommended (but CPU works for small datasets)
- ~8GB RAM minimum
- ~5GB disk space for datasets

## Citation

```bibtex
@article{boyeau2024deep,
  title={Deep generative modeling for quantifying sample-level heterogeneity in single-cell omics},
  author={Boyeau, Pierre and Hong, Justin and Gayoso, Adam and Jordan, Michael and Azizi, Elham and Yosef, Nir},
  journal={Nature Methods},
  year={2024},
  publisher={Nature Publishing Group}
}
```
