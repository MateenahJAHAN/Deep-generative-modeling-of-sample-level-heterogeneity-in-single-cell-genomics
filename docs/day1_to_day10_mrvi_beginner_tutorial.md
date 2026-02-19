# Deep Generative Modeling of Sample-Level Heterogeneity in Single-Cell Genomics  
## Beginner Tutorial (Day 1 to Day 10)

This tutorial is written in **very simple language**.

You asked for:
- what
- why
- how
- when
- result
- code
- real paper data

So this guide does exactly that.

> Want to reproduce more of the full paper claims (COVID + IBD + sciplex)?
> See: `docs/full_paper_reproduction_tutorial.md`

---

## 0) Which paper are we reproducing?

**Paper title**:  
**Deep generative modeling of sample-level heterogeneity in single-cell genomics**

**Main model**: MrVI (Multi-resolution Variational Inference)

**Official code/data links found from the paper and official ecosystem**
- Paper code package: https://github.com/YosefLab/mrvi
- Reproducibility repo (paper analyses): https://github.com/YosefLab/mrvi-reproducibility/tree/v0.1.0
- Official scvi-tools MrVI tutorial data (Haniffa subset):  
  https://ndownloader.figshare.com/files/46017615
- Full Haniffa COVID dataset (paper data availability):  
  https://covid19.cog.sanger.ac.uk/submissions/release1/haniffa21.processed.h5ad
- SCIPLEX dataset (paper data availability):  
  https://ndownloader.figshare.com/files/33979517
- 10x PBMC source used in semi-synthetic experiment:
  https://support.10xgenomics.com/single-cell-gene-expression/datasets/1.1.0/fresh_68k_pbmc_donor_a?
- IBD dataset page:
  https://singlecell.broadinstitute.org/single_cell/study/SCP1884/human-cd-atlas-study-between-colon-and-terminal-ileum

---

## 1) What result are we trying to get?

In simple words, we want to reproduce the same **type of result** as the paper/tutorial:

1. Learn a cell representation (`u`) that keeps biology and removes nuisance effects.
2. Compute **sample-to-sample distances** inside a cell population (example: CD16).
3. Detect which cell states are associated with a sample covariate (example: Covid status) using:
   - differential expression
   - differential abundance

Important:
- You may not get pixel-perfect identical figures (different hardware/seed/version).
- But you should get the same **scientific story** and similar patterns.

---

## 2) Folder structure used in this repo

```
notebooks/
  day01_environment_check.ipynb
  day02_download_data.ipynb
  day03_preprocess_data.ipynb
  day04_inspect_design.ipynb
  day05_train_mrvi.ipynb
  day06_latent_and_embedding.ipynb
  day07_sample_distances.ipynb
  day08_differential_expression.ipynb
  day09_differential_abundance.ipynb
  day10_final_report.ipynb

scripts/
  install_dependencies.sh
  day01_environment_check.py
  day02_download_data.py
  day03_preprocess_data.py
  day04_inspect_design.py
  day05_train_mrvi.py
  day06_latent_and_embedding.py
  day07_sample_distances.py
  day08_differential_expression.py
  day09_differential_abundance.py
  day10_make_final_report.py

docs/
  day1_to_day10_mrvi_beginner_tutorial.md
```

You can run either:
- **scripts** from terminal, or
- **notebooks** from VS Code/Jupyter.

---

## 3) Quick 10-day roadmap

| Day | Theme | Output |
|---|---|---|
| 1 | Environment setup | Folders + environment report |
| 2 | Download paper dataset | Haniffa subset `.h5ad` |
| 3 | Preprocess data | HVG-filtered AnnData |
| 4 | Understand study design keys | sample/batch/label summary CSVs |
| 5 | Train MrVI | Trained model + training history |
| 6 | Visualize latent space | U/MDE embedding figures |
| 7 | Local sample distance analysis | CD16 sample-distance heatmap |
| 8 | Differential expression | DE netcdf + DE plots |
| 9 | Differential abundance | DA netcdf + DA plot |
| 10 | Final reproducibility check | Final markdown report |

---

# Day 1 - Setup and sanity check

## What?
Prepare environment and project folders.

## Why?
Without correct setup, every later day can fail.

## How?

```bash
./scripts/install_dependencies.sh
source .venv/bin/activate
python scripts/day01_environment_check.py
```

## When?
Always first.

## Expected result
- `data/` and `results/` folders are created.
- `results/report/day1_environment_report.txt` exists.

## Beginner note
If package versions are missing in the report, install dependencies again.

---

# Day 2 - Download real paper data

## What?
Download dataset used by official MrVI tutorial (Haniffa subset, from paper ecosystem).

## Why?
You asked to use real available data from this paper family.

## How?

```bash
source .venv/bin/activate
python scripts/day02_download_data.py
```

Optional large downloads:

```bash
python scripts/day02_download_data.py --also-download-full-covid
python scripts/day02_download_data.py --also-download-sciplex
```

## When?
After setup, before preprocessing.

## Expected result
- `data/raw/haniffa_tutorial_subset.h5ad` exists.

## Beginner note
If network fails, run the same command again (download resumes by re-running from scratch file-level).

---

# Day 3 - Preprocess and keep highly variable genes

## What?
Load AnnData and keep top variable genes (default 10,000).

## Why?
Single-cell data is very high-dimensional.  
HVG filtering removes noisy/less-informative genes and speeds up training.

## How?

```bash
source .venv/bin/activate
python scripts/day03_preprocess_data.py
```

Custom gene count:

```bash
python scripts/day03_preprocess_data.py --n-top-genes 8000
```

## When?
Before model training.

## Expected result
- `data/processed/haniffa_hvg_10k.h5ad`
- shape should still have many cells, but fewer genes.

## Beginner note
Script tries `seurat_v3` first (paper-like). If unavailable, it falls back automatically.

---

# Day 4 - Understand sample key, batch key, label key

## What?
Check and summarize important metadata columns:
- sample key (biological donor/sample)
- batch key (technical nuisance, site)
- label key (cell cluster/type labels)

## Why?
MrVI needs these keys to separate biology from technical effects.

## How?

```bash
source .venv/bin/activate
python scripts/day04_inspect_design.py
```

## When?
Before `MRVI.setup_anndata(...)` and training.

## Expected result
CSV summaries in `results/report/`:
- day4_design_summary.csv
- day4_sample_cell_counts.csv
- day4_batch_cell_counts.csv
- day4_label_cell_counts.csv

## Beginner note
If script says a key is missing, inspect `adata.obs.columns` and pass custom key names.

---

# Day 5 - Train MrVI

## What?
Train model that learns:
- `u`: sample-unaware latent representation
- `z`: sample-aware latent representation

## Why?
This is the core step of the paper.

## How?

```bash
source .venv/bin/activate
python scripts/day05_train_mrvi.py
```

Quick smoke test first:

```bash
python scripts/day05_train_mrvi.py --max-epochs 5
```

Then full run:

```bash
python scripts/day05_train_mrvi.py --max-epochs 400 --batch-size 1024
```

## When?
After preprocessing and key inspection.

## Expected result
- model directory: `results/model/mrvi_model`
- training metadata + history files

## Beginner note
Full training can take time. GPU helps a lot, but CPU also works with patience.

---

# Day 6 - Latent space visualization

## What?
Extract latent `u` and create a 2D embedding plot.

## Why?
To check whether cell biology is captured in a clean way.

## How?

```bash
source .venv/bin/activate
python scripts/day06_latent_and_embedding.py
```

## When?
Right after model training.

## Expected result
Figures:
- `results/figures/day6_u_mde_initial_clustering.png`
- `results/figures/day6_u_mde_Status.png`

Data:
- `data/processed/haniffa_hvg_10k_with_u.h5ad`

## Beginner note
If MDE is unavailable, script automatically falls back to UMAP.

---

# Day 7 - Local sample-to-sample distances (core MrVI idea)

## What?
Compute sample distance matrices for each cluster and visualize one cluster (default `CD16`).

## Why?
This is the signature output of MrVI: **sample heterogeneity at cell-state resolution**.

## How?

```bash
source .venv/bin/activate
python scripts/day07_sample_distances.py
```

Try another cluster:

```bash
python scripts/day07_sample_distances.py --cluster-name CD14
```

## When?
After a trained model and latent checks.

## Expected result
- NetCDF distances: `results/distances/day7_local_sample_distances.nc`
- Heatmap: `results/figures/day7_cd16_sample_distance_heatmap.png`

## Beginner note
If your chosen cluster name is wrong, use valid names from `adata.obs["initial_clustering"]`.

---

# Day 8 - Differential expression (guided analysis)

## What?
Ask: which genes are shifted with sample-level covariate (`Status`, e.g., Covid)?

## Why?
Paper goal is not only unsupervised distances, but also metadata-aware interpretation.

## How?

```bash
source .venv/bin/activate
python scripts/day08_differential_expression.py
```

## When?
After distances are computed and basic representation looks good.

## Expected result
- DE result file: `results/de/day8_de_results.nc`
- Effect embedding: `results/figures/day8_de_effect_embedding.png`
- Top genes heatmap: `results/figures/day8_de_top_genes_heatmap.png`

## Beginner note
Noisy DE can happen if training is too short. Increase epochs and retry.

---

# Day 9 - Differential abundance (guided analysis)

## What?
Ask: which cell states are enriched/depleted by covariate (`Status`: Covid vs Healthy)?

## Why?
This complements DE. DE answers *gene changes*; DA answers *state proportion/occupancy changes*.

## How?

```bash
source .venv/bin/activate
python scripts/day09_differential_abundance.py
```

## When?
After DE (or in parallel after model training).

## Expected result
- DA result file: `results/da/day9_da_results.nc`
- DA embedding: `results/figures/day9_da_effect_embedding.png`

## Beginner note
If levels mismatch, verify your covariate has categories exactly like `Healthy` and `Covid`.

---

# Day 10 - Final report and reproducibility checklist

## What?
Create one final summary file that checks all outputs.

## Why?
To confirm end-to-end workflow is complete.

## How?

```bash
source .venv/bin/activate
python scripts/day10_make_final_report.py
```

## When?
At the end.

## Expected result
- `results/report/day10_final_summary.md`

This file marks what is complete and what is missing.

---

## Full run (all days in order)

```bash
source .venv/bin/activate
python scripts/day01_environment_check.py
python scripts/day02_download_data.py
python scripts/day03_preprocess_data.py
python scripts/day04_inspect_design.py
python scripts/day05_train_mrvi.py --max-epochs 400 --batch-size 1024
python scripts/day06_latent_and_embedding.py
python scripts/day07_sample_distances.py --cluster-name CD16
python scripts/day08_differential_expression.py
python scripts/day09_differential_abundance.py
python scripts/day10_make_final_report.py
```

---

## How to judge if you got "same result"

You should see these qualitative outcomes:

1. **Embedding quality**
   - Cell states look biologically organized in `u_mde`.

2. **Distance signal**
   - CD16 sample-distance heatmap is structured (not random).

3. **Guided signal**
   - DE and DA effects are not uniform across all cell states.
   - Some cell populations show stronger Covid-associated effects.

If all three are present, you are reproducing the same *scientific behavior* as the paper workflow.

---

## Most common beginner mistakes

1. Wrong metadata keys (sample/batch/label).
2. Training too short (very low epochs).
3. Running with partially downloaded data.
4. Comparing exact pixels instead of biological pattern.

---

## Final simple summary

MrVI helps answer:
- "How different are samples from each other?"
- "In which cell states are they different?"
- "Are those differences linked to metadata like disease status?"

This day-by-day pipeline gives you a beginner-friendly path from raw data to those answers.

