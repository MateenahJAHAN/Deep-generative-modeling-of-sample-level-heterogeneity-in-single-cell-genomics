# Day 1: What Is This Paper About? (The Big Picture)

## Paper: "Deep Generative Modeling of Sample-Level Heterogeneity in Single-Cell Genomics"

**Authors:** Pierre Boyeau, Justin Hong, Adam Gayoso, Michael Jordan, Elham Azizi, Nir Yosef

**Published in:** Nature Methods, 2024

---

## 1. The Problem (In Very Simple Words)

Imagine you go to a hospital and collect blood samples from **14 different people**. Some are young, some are old. Some are male, some are female. Some are healthy, some are sick.

Now, you take each blood sample and measure **every single cell** individually. This is called **single-cell RNA sequencing (scRNA-seq)**. You end up with data from **thousands of cells** from **many different people** (called "samples" or "donors").

### The Big Question

> "How are cells different across these people? And WHY are they different?"

For example:
- Does a heart cell from a 40-year-old look different from a heart cell in a 70-year-old?
- Do immune cells behave differently in males vs females?
- Which specific genes are responsible for these differences?

### Why Is This Hard?

Here is the tricky part. When you look at single-cell data, you see **many sources of variation**:

1. **Cell type differences** - A heart muscle cell is obviously different from an immune cell
2. **Sample differences** - Cells from Person A might differ from Person B
3. **Technical noise** - The machine that reads the data adds random errors
4. **Batch effects** - Samples processed on different days might look artificially different

**The challenge**: How do you separate these effects? How do you say "THIS difference is because of the patient's age" vs "THIS difference is just noise"?

---

## 2. What Did They Build? (The Solution)

They built a tool called **MrVI** (pronounced "Mister V-I"), which stands for:

> **M**ulti-**r**esolution **V**ariational **I**nference

Think of it as a **smart microscope for data**. Just like a real microscope can zoom in and out, MrVI can analyze your data at different "zoom levels":

| Zoom Level | What It Shows | Example Question |
|-----------|---------------|-----------------|
| **Cell level** | What type is each cell? | "Is this cell a heart muscle cell or an immune cell?" |
| **Sample level** | How do samples differ for each cell type? | "How do heart cells in Patient A differ from Patient B?" |
| **Gene level** | Which genes drive the differences? | "Which genes are more active in older patients' heart cells?" |

### In Technical Terms

MrVI is a **deep generative model** built with:
- **Variational Autoencoders (VAEs)** - A type of neural network that learns compressed representations
- **Multi-resolution design** - It captures variation at cell AND sample levels simultaneously
- **Bayesian statistics** - It quantifies uncertainty (how confident we are about results)

---

## 3. What Data Does the Paper Use?

The paper uses several datasets. We will use the **Human Cell Atlas Heart dataset**, which is built into the scvi-tools library:

| Property | Value |
|----------|-------|
| **Cells** | ~18,600 cells |
| **Genes** | ~26,600 genes |
| **Donors** | 14 people |
| **Samples** | 145 unique samples (multiple regions per donor) |
| **Cell types** | 11 types (heart muscle, endothelial, fibroblast, etc.) |
| **Metadata** | Age, gender, heart region (left ventricle, right ventricle, etc.) |

---

## 4. What Results Do We Want to Reproduce?

By the end of Day 10, we will have:

1. **A trained MrVI model** on the heart cell atlas
2. **Cell embeddings** - A 2D map showing all cells colored by type
3. **Sample distance maps** - Showing which donors are similar/different for each cell type
4. **Differential expression results** - Which genes differ between conditions (e.g., male vs female)
5. **Differential abundance results** - Which cell types are more/less common in different conditions

---

## 5. Key Vocabulary (Your Cheat Sheet)

| Term | Simple Meaning |
|------|---------------|
| **Single-cell RNA-seq** | Measuring gene activity in individual cells |
| **Gene expression** | How "active" or "turned on" a gene is |
| **Sample** | A biological specimen (e.g., tissue from one patient) |
| **Donor** | The person the sample came from |
| **Batch** | A group of samples processed together (can introduce artifacts) |
| **Latent space** | A compressed representation of the data (like a summary) |
| **Variational Autoencoder (VAE)** | A neural network that learns to compress and reconstruct data |
| **Generative model** | A model that learns the process that generated the data |
| **Heterogeneity** | Variation/differences between things |
| **AnnData** | The data format used (Annotated Data - a table with metadata) |
| **Embedding** | A low-dimensional representation (e.g., 2D from 26,000 genes) |

---

## 6. Why Should You Care?

Understanding sample-level heterogeneity is critical for:

- **Personalized medicine**: Understanding why patients respond differently to treatment
- **Disease research**: Finding which cell types and genes are affected in disease
- **Drug discovery**: Identifying drug targets specific to certain patient groups
- **Clinical trials**: Understanding patient variability in treatment outcomes

---

## 7. What You Need (Prerequisites)

### Knowledge
- Basic Python programming
- Basic understanding of biology (what genes and cells are)
- No deep learning experience needed (we explain everything!)

### Software
```bash
pip install scvi-tools scanpy anndata matplotlib numpy pandas scipy leidenalg
```

### Hardware
- A computer with at least 8GB RAM
- GPU is helpful but not required (CPU works fine for this dataset)
- About 500MB of free disk space

---

## Summary of Day 1

- The paper addresses: **How do cells differ across patients/samples?**
- The tool (MrVI) analyzes single-cell data at **multiple zoom levels**
- We will use the **Heart Cell Atlas** dataset with 14 donors and ~18,600 cells
- By Day 10, we will reproduce the paper's key results
- Tomorrow: We install everything and look at our data for the first time!

---

**Next: [Day 2 - Understanding the Data](DAY_02_Understanding_The_Data.md)**
