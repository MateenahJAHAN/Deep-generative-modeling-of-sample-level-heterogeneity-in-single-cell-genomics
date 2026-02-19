# Day 2: Background — Single-Cell RNA-seq & Deep Learning Basics

Today we build the foundation. We will learn what the data looks like, what deep learning tools MrVI uses, and what "latent space" means. Everything is explained from scratch.

---

## 2.1 What Does scRNA-seq Data Look Like?

### The Gene Expression Matrix

At the end of an scRNA-seq experiment, you get a **matrix** (a table of numbers):

```
              Gene1   Gene2   Gene3   Gene4   Gene5  ...  Gene20000
Cell 1:       0       3       0       12      0      ...  0
Cell 2:       5       0       0       0       1      ...  2
Cell 3:       0       0       8       0       0      ...  0
Cell 4:       2       1       0       15      0      ...  0
...
Cell 50000:   0       0       0       0       7      ...  1
```

- **Rows** = individual cells (thousands to millions)
- **Columns** = genes (typically ~20,000 in human)
- **Values** = how many RNA molecules (counts) were detected for that gene in that cell

### Key Properties of This Data

1. **It is very sparse**: Most values are 0. A typical cell only expresses ~2,000-5,000 genes out of ~20,000. This is normal — not every gene is needed in every cell.

2. **It is high-dimensional**: Each cell is described by ~20,000 numbers. That is way too many dimensions for us to visualize or reason about directly.

3. **It is noisy**: The technology does not capture every RNA molecule. Some zeros are real (the gene is truly off), and some are **dropouts** (the gene was on but we missed it).

4. **It has counts, not continuous values**: The numbers are non-negative integers (0, 1, 2, 3, ...) representing discrete molecule counts.

### The AnnData Format

In Python, this data is stored in an **AnnData** object (short for "Annotated Data"). Think of it as a smart spreadsheet:

```python
adata.X         # The main matrix (cells x genes) - the counts
adata.obs       # Cell-level metadata (which patient, which cell type, etc.)
adata.var       # Gene-level metadata (gene names, which chromosome, etc.)
adata.obsm      # Extra cell-level matrices (like UMAP coordinates, latent spaces)
adata.uns       # Unstructured data (colors, settings, etc.)
```

Here is a concrete example:

```python
# adata.obs might look like:
#              patient_id   cell_type    disease    site
# Cell_1       Patient_01   T_cell       Healthy    Boston
# Cell_2       Patient_01   B_cell       Healthy    Boston
# Cell_3       Patient_02   T_cell       Crohn      London
# Cell_4       Patient_02   Monocyte     Crohn      London
```

---

## 2.2 What is a Neural Network? (The 2-Minute Version)

A neural network is a **function that learns from data**. Instead of a programmer writing rules, the network **discovers its own rules** by looking at examples.

### The Simplest Neural Network

```
Input → [Multiply by weights] → [Add bias] → [Apply activation] → Output
```

A single "neuron" does: `output = activation(weight × input + bias)`

### Multiple Layers

Stack neurons in layers and you get a deeper network:

```
Input (20000 genes)
    ↓
Layer 1 (128 neurons) — learns basic patterns
    ↓
Layer 2 (64 neurons)  — learns combinations of patterns
    ↓
Layer 3 (10 neurons)  — learns high-level concepts
    ↓
Output
```

**Key Idea**: Each layer transforms the data, extracting increasingly abstract features. The first layer might learn "this gene is on/off," while the last layer might learn "this is an activated T cell."

---

## 2.3 What is an Autoencoder?

An autoencoder is a neural network that learns to **compress** data and then **reconstruct** it.

### The Idea

```
Input (20000 dims) → ENCODER → Bottleneck (10 dims) → DECODER → Output (20000 dims)
                                    ↑
                           This is the "latent space"
```

- **Encoder**: Compresses the input from high-dimensional (20,000 genes) to low-dimensional (e.g., 10 numbers)
- **Latent space (bottleneck)**: The compressed representation
- **Decoder**: Reconstructs the original input from the compressed representation

### Why is This Useful?

The bottleneck forces the network to learn **only the most important features**. If you can reconstruct 20,000 gene values from just 10 numbers, those 10 numbers must capture the essential biology.

### Analogy

Think of it like describing a person:
- **Full description** (high-dimensional): color of each hair strand, exact position of each freckle, precise arm length in millimeters...
- **Compressed description** (latent space): tall, brown hair, fair skin, athletic build

The compressed description loses some details but captures what matters.

---

## 2.4 What is a Variational Autoencoder (VAE)?

MrVI uses a **Variational Autoencoder (VAE)**, which is a special type of autoencoder. The key difference:

### Regular Autoencoder
```
Cell → Encoder → [a single point in latent space] → Decoder → Reconstructed Cell
```

### Variational Autoencoder (VAE)
```
Cell → Encoder → [a DISTRIBUTION (cloud) in latent space] → Sample a point → Decoder → Reconstructed Cell
```

Instead of mapping each cell to a single point, the VAE maps it to a **probability distribution** (a "cloud" of possible locations). Then it samples from that cloud.

### Why Distributions Instead of Points?

1. **Uncertainty**: The VAE acknowledges that we are not 100% sure where a cell belongs. The size of the cloud represents our uncertainty.

2. **Smoothness**: Nearby points in the latent space correspond to similar cells. This makes the space nicely organized.

3. **Generation**: You can sample new points from the latent space to generate realistic-looking cells that never existed.

### The Math (Simplified)

For each cell, the encoder outputs two things:
- **mu (μ)**: The center of the cloud → "this is where I think the cell is"
- **sigma (σ)**: The size of the cloud → "this is how uncertain I am"

Then we sample: `z = μ + σ × random_noise`

---

## 2.5 The VAE Loss Function (ELBO)

A VAE is trained by optimizing a loss function called the **ELBO** (Evidence Lower BOund). It has two parts:

### Part 1: Reconstruction Loss
"How well can the decoder reconstruct the original cell from the latent space?"

```
Reconstruction Loss = -log P(x | z)
```
Translation: "If I encode this cell to z, and then decode z, how different is the result from the original cell?" Lower is better.

### Part 2: KL Divergence (Regularization)
"How close is the learned distribution to a standard normal distribution?"

```
KL Loss = KL(q(z|x) || p(z))
```
Translation: "Don't let the clouds spread too far or clump too tightly. Keep them organized." This prevents the model from cheating by making each cloud tiny and far apart.

### Total Loss

```
Loss = Reconstruction Loss + KL Loss
```

Or equivalently:
```
ELBO = E[log P(x|z)] - KL(q(z|x) || p(z))
```

We **maximize** the ELBO (or equivalently, minimize the negative ELBO).

### Analogy for ELBO

Imagine you are writing a summary (latent code) of a book (cell):
- **Reconstruction loss**: "Can someone reconstruct the book from your summary?" (accuracy)
- **KL divergence**: "Is your summary written in standard, organized language?" (regularization)

You want a summary that is both **accurate** and **well-organized**.

---

## 2.6 What is "Latent Space"?

The **latent space** is the compressed representation learned by the model. In MrVI, it is typically a 10-30 dimensional space where:

- Each cell is represented by a point (or a small cloud)
- **Similar cells are nearby** in this space
- **Different cells are far apart**
- The dimensions do not correspond to specific genes — they are abstract features the model discovered

### Visualizing Latent Space

Since we cannot visualize 10-30 dimensions, we use dimensionality reduction techniques like **UMAP** to project the latent space into 2D:

```
Latent space (10D) → UMAP → 2D plot you can see
```

In these 2D plots, you typically see clusters corresponding to different cell types.

---

## 2.7 The Negative Binomial Distribution

scRNA-seq counts are not normally distributed. They are **counts** (0, 1, 2, 3, ...) that are:
- Non-negative
- Often zero
- Overdispersed (more variable than a simple Poisson model would predict)

The **Negative Binomial distribution** is the standard choice for modeling this type of data. It has two parameters:

- **mu (μ)**: The expected count (mean)
- **theta (θ)** or **r**: The dispersion (how spread out the counts are)

MrVI's decoder outputs the parameters of a Negative Binomial distribution for each gene, rather than directly predicting counts. This is much more appropriate for count data than assuming a normal distribution.

```
Decoder output for Gene X:
    μ = 5.2  (we expect about 5 counts)
    θ = 2.1  (with this much variability)

Actual count drawn from NegBinomial(μ=5.2, θ=2.1) could be: 0, 1, 2, 3, 4, 5, 6, 7, 8, ...
```

---

## 2.8 Batch Correction

**Batch effects** are systematic differences between groups of cells that are caused by technical factors, not biology. For example:

```
Lab A processes samples on Monday → all cells look slightly different
Lab B processes samples on Friday → all cells look slightly different
```

These differences can be **larger** than the biological differences we care about!

### How VAE-Based Models Handle Batches

The model takes the batch label as an **additional input** and learns to factor it out:

```
Cell + Batch Label → Encoder → Latent space (batch-free) → Decoder + Batch Label → Reconstructed cell
```

By conditioning on the batch label, the encoder learns to put cells in the latent space based on biology, not batch. The decoder uses the batch label to account for technical differences when reconstructing.

---

## 2.9 Key Terms Summary

| Term | Plain English |
|---|---|
| **Gene expression matrix** | A table where rows are cells, columns are genes, and values are RNA counts |
| **AnnData** | Python object that stores the gene expression matrix plus metadata |
| **Neural network** | A function that learns patterns from data |
| **Autoencoder** | A network that compresses data and reconstructs it |
| **VAE** | An autoencoder that uses probability distributions instead of fixed points |
| **Latent space** | The compressed representation the model learns |
| **ELBO** | The loss function for VAEs (reconstruction + regularization) |
| **Reconstruction loss** | How well the model recreates the original data |
| **KL divergence** | How well-organized the latent space is |
| **Negative Binomial** | A probability distribution suitable for count data |
| **Batch effects** | Technical noise from processing differences |
| **UMAP** | A method to visualize high-dimensional data in 2D |

---

## 2.10 How MrVI Builds on These Concepts

MrVI is essentially a **specialized VAE** designed for multi-sample single-cell data. It takes the standard VAE framework and adds:

1. **Two latent spaces** (u and z) instead of one
2. **Sample embeddings** that capture how samples differ
3. **Counterfactual inference** to compare samples at cell level
4. **Batch correction** built into the architecture
5. **Negative Binomial likelihood** appropriate for count data

Tomorrow, we will set up our computing environment and get our hands on real data!

---

[← Day 1](day01_the_problem.md) | [Day 3 →](day03_setup_and_data.md)
