# Day 4: How MrVI Works (The Theory, Made Simple)

## Overview

Today we will:
1. Understand Variational Autoencoders (VAEs) from scratch
2. Learn what makes MrVI special compared to other models
3. Understand the multi-resolution architecture
4. See how MrVI separates cell-level and sample-level variation

**No coding today** - just building intuition. Understanding the theory will make everything else click!

---

## 1. Starting Simple: What Is a Generative Model?

### The Cookie Analogy

Imagine you visit 14 bakeries (= donors) and buy cookies (= cells). Each cookie has different amounts of ingredients (= genes).

**A generative model** learns the RECIPE that each bakery uses. Once it knows the recipes, it can:
1. **Understand** why cookies from Bakery A taste different from Bakery B
2. **Generate** new cookies that look like they came from any bakery
3. **Identify** which ingredient differences matter most

MrVI is a generative model for single-cell data. It learns the "recipe" that generates each cell's gene expression.

---

## 2. What Is a Variational Autoencoder (VAE)?

A VAE has two parts:

### Part 1: The Encoder (Compressor)

```
Input: Gene expression of one cell (2,000 numbers)
          ↓
    [Neural Network]
          ↓
Output: Compressed representation (10 numbers)
        Called "latent space" or "embedding"
```

Think of it like summarizing a 2,000-word essay into a 10-word tweet. You lose details but keep the essence.

### Part 2: The Decoder (Decompressor)

```
Input: Compressed representation (10 numbers)
          ↓
    [Neural Network]
          ↓
Output: Reconstructed gene expression (2,000 numbers)
```

This tries to recreate the original data from the summary.

### The Training Process

```
Original cell ──→ [Encoder] ──→ Compressed ──→ [Decoder] ──→ Reconstructed cell
     │                                                              │
     └──────────── Should be as similar as possible! ──────────────┘
```

The model learns by trying to make the reconstruction match the original. The better it gets, the more meaningful the compressed representation becomes.

### Why "Variational"?

Instead of encoding each cell to a SINGLE point, a VAE encodes it to a DISTRIBUTION (a cloud of possible points). This:
- Prevents overfitting (memorizing noise)
- Creates smooth, continuous latent spaces
- Allows uncertainty quantification ("I'm 90% sure this is a heart cell")

```
Regular Autoencoder:  Cell → [Encoder] → one point (z = [0.5, -0.3, 1.2])
Variational AE:       Cell → [Encoder] → distribution (z ~ Normal(μ=[0.5, -0.3, 1.2], σ=[0.1, 0.2, 0.05]))
```

---

## 3. What Makes MrVI Special? (The Key Innovation)

Previous single-cell models (like scVI) learn ONE latent representation per cell that mixes together:
- Cell type identity
- Sample-level effects
- Technical noise

**MrVI separates these into different components:**

### The Two-Level Architecture

```
┌──────────────────────────────────────────────────────────┐
│                     MrVI Architecture                     │
│                                                          │
│  LEVEL 1: Cell-Level (u)                                │
│  ┌──────────────────────────────────────┐               │
│  │ Input: Gene expression of cell i      │               │
│  │ Output: Cell embedding (u_i)          │               │
│  │                                        │               │
│  │ This captures: WHAT TYPE of cell it is │               │
│  │ (shared across all samples)            │               │
│  └──────────────────────────────────────┘               │
│                    │                                     │
│                    ▼                                     │
│  LEVEL 2: Sample-Level (z)                              │
│  ┌──────────────────────────────────────┐               │
│  │ Input: Cell embedding (u_i) +         │               │
│  │        Sample identity (s)            │               │
│  │ Output: Sample-aware embedding (z_is) │               │
│  │                                        │               │
│  │ This captures: HOW this cell type      │               │
│  │ looks in THIS specific sample          │               │
│  └──────────────────────────────────────┘               │
│                    │                                     │
│                    ▼                                     │
│  DECODER                                                │
│  ┌──────────────────────────────────────┐               │
│  │ Input: z_is                            │               │
│  │ Output: Predicted gene expression      │               │
│  └──────────────────────────────────────┘               │
│                                                          │
└──────────────────────────────────────────────────────────┘
```

### The Key Idea in Plain English

1. **First**, MrVI figures out "what kind of cell is this?" (regardless of which sample it came from)
2. **Then**, it asks "ok, this is a heart muscle cell - but how does it look specifically in Patient D6's left ventricle?"

This separation is crucial! It lets us:
- Compare the SAME cell type across different samples
- Ask "how do heart muscle cells differ between a 40-year-old and a 70-year-old?"
- Without being confused by the fact that different cell types exist

---

## 4. The Math (Simplified)

Don't worry if math isn't your thing - I'll explain each part!

### The Generative Process

MrVI assumes each cell's gene expression was generated like this:

```
For each cell i in sample s:
  1. Draw cell-level latent variable:     u_i ~ Normal(0, I)
  2. Draw sample-level latent variable:   z_is ~ Normal(f(u_i, s), g(u_i, s))
  3. Compute library size:                l_is = neural_network(z_is)
  4. For each gene j:
     Draw expression:                     x_ij ~ NegBinomial(mean=h(z_is, j), dispersion=θ_j)
```

### What Each Part Means

| Symbol | What It Is | Analogy |
|--------|-----------|---------|
| `u_i` | Cell embedding | "What kind of cell am I?" |
| `z_is` | Sample-aware embedding | "How does my kind look in sample s?" |
| `f(u_i, s)` | Mean of z given u and sample | The "expected" look for this cell type in this sample |
| `l_is` | Library size | How many total RNA molecules were captured |
| `NegBinomial` | Distribution for counts | Statistical model for count data (handles zeros well) |
| `θ_j` | Gene-specific dispersion | How "noisy" each gene is |

### Why Negative Binomial?

Gene expression counts are:
- **Non-negative** (you can't have -3 RNA molecules)
- **Integer-valued** (0, 1, 2, 3, ...)
- **Overdispersed** (more variable than a Poisson distribution)

The Negative Binomial distribution handles all of these properties perfectly. This is much better than assuming gene expression is normally distributed (which many older methods did).

---

## 5. Multi-Resolution Analysis (The Cool Part)

The "Mr" in MrVI stands for "Multi-resolution." Here's what that means:

### Resolution Level 1: Cell Distances

Using the cell embedding `u`, we can compute distances between cells:
```
d(cell_A, cell_B) = ||u_A - u_B||

This tells us: "How different are these two cells in terms of their basic identity?"
```

### Resolution Level 2: Sample Distances (Per Cell Type)

Using the sample-aware embedding `z`, we can compute distances between samples FOR EACH CELL TYPE:
```
For heart muscle cells:
  d(Sample_1, Sample_2) = average over heart cells of ||z_is1 - z_is2||

This tells us: "How different do heart muscle cells look in Sample 1 vs Sample 2?"
```

### Resolution Level 3: Gene-Level Differences

Using the decoder, we can find which specific genes drive the differences:
```
For heart muscle cells, comparing Sample 1 vs Sample 2:
  gene_importance_j = |predicted_expression_j(Sample_1) - predicted_expression_j(Sample_2)|

This tells us: "Gene X is 3× more active in older patients' heart cells"
```

---

## 6. How Training Works

### The Loss Function (What MrVI Optimizes)

MrVI minimizes a loss called the **ELBO (Evidence Lower BOund)**:

```
Loss = Reconstruction Loss + KL Divergence

Reconstruction Loss: "How well can I recreate the original gene expression?"
KL Divergence:       "How close are my latent representations to the prior?"
```

Think of it like training a painter:
- **Reconstruction loss**: "Does the painting look like the original?" (lower = more accurate)
- **KL divergence**: "Is the painter using a standard style?" (prevents wild, overfitted art)

### Training Schedule

```
Epoch 1-20:   KL warmup (gradually increase KL weight from 0 to 1)
              WHY? Let the model first learn to reconstruct, then regularize
Epoch 21-100: Full training with both losses
              Early stopping if validation loss doesn't improve for 15 epochs
```

### Default Training Parameters (from the code)

| Parameter | Default Value | What It Controls |
|-----------|--------------|-----------------|
| `max_epochs` | 100 | Maximum training rounds |
| `batch_size` | 256 | Cells processed at once |
| `learning_rate` | 0.002 | How fast the model learns |
| `early_stopping` | True | Stop if not improving |
| `early_stopping_patience` | 15 | Epochs to wait before stopping |
| `n_epochs_kl_warmup` | 20 | Epochs to gradually add KL loss |
| `train_size` | 0.9 | 90% train, 10% validation |

---

## 7. Comparison with Other Methods

| Feature | PCA | scVI | MrVI |
|---------|-----|------|------|
| **Type** | Linear | Deep generative | Deep generative |
| **Handles count data** | No | Yes | Yes |
| **Batch correction** | No | Yes | Yes |
| **Sample-level analysis** | No | No | **Yes** |
| **Multi-resolution** | No | No | **Yes** |
| **Cell-type specific comparisons** | No | No | **Yes** |
| **Gene-level attribution** | Limited | Limited | **Yes** |
| **Uncertainty quantification** | No | Limited | **Yes** |
| **Differential expression** | External tool | External tool | **Built-in** |

### Why Not Just Use scVI?

scVI (the predecessor) learns a single embedding that mixes cell type and sample effects. To compare samples, you'd need extra steps. MrVI does this natively and more accurately because it explicitly models the sample-level variation.

---

## 8. Intuitive Summary

Think of MrVI as answering a hierarchy of questions:

```
Level 1 (u): "What kind of cell is this?"
             → "It's a heart muscle cell"

Level 2 (z): "How does this heart muscle cell look in Patient D6's left ventricle?"
             → "It has higher expression of stress genes compared to younger patients"

Level 3 (genes): "Which genes specifically are different?"
                 → "NPPA and NPPB are 3× higher (heart failure markers)"
```

---

## Quick Quiz (Test Your Understanding!)

1. **Q: Why does MrVI use two latent variables (u and z)?**
   A: To separate cell-level identity from sample-level effects

2. **Q: Why use Negative Binomial instead of Normal distribution?**
   A: Because gene expression is count data (non-negative integers with overdispersion)

3. **Q: What does "multi-resolution" mean in MrVI?**
   A: It analyzes data at cell, sample, and gene levels simultaneously

4. **Q: Why is KL warmup used in training?**
   A: To let the model first learn to reconstruct data before regularizing

5. **Q: What's the key advantage over scVI?**
   A: Explicit modeling of sample-level heterogeneity, enabling direct sample comparisons per cell type

---

## Summary of Day 4

Today you learned:
- **VAEs** compress data and learn to reconstruct it
- **MrVI** has two levels: cell-level (u) and sample-level (z)
- This separation allows **cell-type-specific** sample comparisons
- The model uses **Negative Binomial** distribution for count data
- Training uses **ELBO** loss with **KL warmup**
- MrVI enables analysis at **cell, sample, and gene** resolutions

Tomorrow we finally start coding - we'll set up MrVI and train it!

---

**Previous: [Day 3 - Preprocessing the Data](DAY_03_Preprocessing_The_Data.md)** | **Next: [Day 5 - Setting Up and Training MrVI](DAY_05_Training_MrVI.md)**
