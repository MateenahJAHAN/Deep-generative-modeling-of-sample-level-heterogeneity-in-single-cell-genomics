# Beginner Tutorial Repository  
# Deep Generative Modeling of Sample-Level Heterogeneity in Single-Cell Genomics

## Author/Lab highlight (as requested)
- **Elham Azizi** and **Columbia University labs** are highlighted in this tutorial context.
- Note: the original paper has multiple co-authors and institutions; this repository is a **beginner tutorial** to help learning.

## Objective of this repository
This repository explains the paper in very simple language so a beginner can understand:
- what we are doing
- why we are doing it
- how to run the code
- what results/figures to expect

Main tutorial file:
- `docs/day1_to_day10_mrvi_beginner_tutorial.md`

## Method we are applying (what and why)
We apply **MrVI** (Multi-resolution Variational Inference), a deep generative model.

### What it does
- Learns a cell representation that captures biology.
- Estimates **sample-to-sample distances** inside cell states.
- Supports guided analysis (differential expression and differential abundance) for metadata like Covid status.

### Why we use it
- Single-cell data has both biological signal and technical noise.
- MrVI is designed to separate these and measure **sample-level heterogeneity** at high resolution.
- This is the core idea of the paper.

## Directories created by the tutorial
When you run `python scripts/day01_environment_check.py`, these folders are created:

- `data/raw`
- `data/processed`
- `results/model`
- `results/figures`
- `results/de`
- `results/da`
- `results/distances`
- `results/report`

## What is included in this repository
- Day 1 to Day 10 beginner tutorial
- Runnable day-wise scripts (`scripts/day01_...` to `scripts/day10_...`)
- Runnable day-wise notebooks (`notebooks/day01_...` to `notebooks/day10_...`)
- Dataset download script using paper-linked data sources
- Final report script to check whether all outputs were generated

## Jupyter / VS Code notebooks (Day 1 to Day 10)
Open these in VS Code or Jupyter and run cell-by-cell:

- `notebooks/day01_environment_check.ipynb`
- `notebooks/day02_download_data.ipynb`
- `notebooks/day03_preprocess_data.ipynb`
- `notebooks/day04_inspect_design.ipynb`
- `notebooks/day05_train_mrvi.ipynb`
- `notebooks/day06_latent_and_embedding.ipynb`
- `notebooks/day07_sample_distances.ipynb`
- `notebooks/day08_differential_expression.ipynb`
- `notebooks/day09_differential_abundance.ipynb`
- `notebooks/day10_final_report.ipynb`

## Quick start
```bash
./scripts/install_dependencies.sh
source .venv/bin/activate
python scripts/day01_environment_check.py
python scripts/day02_download_data.py
```

Then continue with all day-wise commands from:
- `docs/day1_to_day10_mrvi_beginner_tutorial.md`