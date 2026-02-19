# Day 1: What Problem Does This Paper Solve?

Welcome to Day 1! Today we are going to understand **why** this paper exists. Before we touch any code or math, we need to understand the real-world problem the authors are trying to solve.

---

## 1.1 The Big Picture: You Have Cells from Many Patients

Imagine you are a doctor or a researcher studying a disease like **Crohn's disease** (a painful gut condition) or **COVID-19**. You want to understand:

- How does the disease change cells in the body?
- Do different patients respond differently?
- Are there subtypes of the disease we are missing?

To answer these questions, scientists use a technology called **single-cell RNA sequencing** (scRNA-seq). Here is what it does in plain English:

> **scRNA-seq** reads the "instruction manual" (RNA) inside **each individual cell**. By reading these instructions, we can figure out what each cell is doing — is it fighting infection? Is it dividing? Is it dying?

### A Simple Analogy

Think of your body as a city with millions of buildings (cells). Each building has a control room with instructions (genes) that tell the building what to do. scRNA-seq is like sending a tiny robot into **every single building** to read what instructions are currently active.

---

## 1.2 The Multi-Sample Problem

Here is where it gets interesting (and complicated). Modern experiments don't just look at one person. They look at **hundreds of patients** (called **samples** or **donors**).

For example:
- 50 healthy people + 50 Crohn's disease patients
- Each person has 10,000+ cells measured
- Total: **1,000,000+ cells** across 100 people

Now you want to ask questions like:
- "In immune cells, do Crohn's patients look different from healthy people?"
- "Are there subgroups among the Crohn's patients?"
- "Which genes change in which cell types?"

### The Real Challenge

The problem is that when you combine data from many patients, the data gets messy because of **batch effects** — technical differences that have nothing to do with biology:

| Source of Variation | Is It Biology? | Example |
|---|---|---|
| Disease status | Yes | Crohn's vs. Healthy |
| Cell type | Yes | T cell vs. B cell |
| Processing site | **No** (batch effect) | Lab in Boston vs. Lab in London |
| Sequencing date | **No** (batch effect) | Monday run vs. Friday run |
| Technician | **No** (batch effect) | Person A vs. Person B |

We need to **separate the real biology from the technical noise**.

---

## 1.3 What Existing Tools Do (And Why They Fall Short)

Before MrVI, scientists typically used one of these approaches:

### Approach 1: Pseudobulk (The Averaging Approach)

**What it does**: Take all cells from one patient of one cell type and average them together into a single measurement.

```
Patient 1, T cells: [cell1, cell2, cell3, ..., cell500] → Average → [one vector]
Patient 2, T cells: [cell1, cell2, cell3, ..., cell800] → Average → [one vector]
```

**Problem**: You lose all the interesting within-patient diversity! If Patient 1 has two subgroups of T cells (some activated, some resting), the averaging smashes them together.

### Approach 2: Neighborhood-Based Methods (like Milo)

**What it does**: Find groups (neighborhoods) of similar cells, then test if different patients have different amounts of cells in each neighborhood.

**Problem**: It requires you to pre-define the neighborhoods, and it cannot capture complex, nonlinear sample effects.

### Approach 3: Standard scVI (The Single-Sample Deep Learning Approach)

**What it does**: Uses a neural network (a type of AI) to learn a compact representation of each cell, correcting for batch effects.

**Problem**: scVI treats each cell independently. It doesn't directly model the **relationship between samples** (patients). It can't easily answer "how do Patient 1 and Patient 2 differ in their T cells?"

---

## 1.4 What MrVI Does Differently

**MrVI (Multi-resolution Variational Inference)** solves this by learning **two types of representations** for each cell:

### The Two Latent Spaces

| Representation | Name | What It Captures |
|---|---|---|
| **u** | Sample-unaware | Pure cell state (what type of cell is this?) — removes both batch and sample effects |
| **z** | Sample-aware | Cell state + sample-specific biology (what is this cell doing in this particular patient?) — removes only batch effects |

### The Key Innovation: Counterfactual Thinking

Here is the magical part. MrVI can ask:

> "If I take this T cell from Patient 1 and **imagine** it was in Patient 2, what would its gene expression look like?"

This is called a **counterfactual** — imagining what would happen under different conditions. By doing this for every cell across all patients, MrVI builds a **cell-specific map** of how patients differ.

### Visual Analogy

```
Traditional approach:
    Patient 1  ──average──>  [one point per cell type]
    Patient 2  ──average──>  [one point per cell type]
    Compare these few points

MrVI approach:
    For EACH cell in Patient 1:
        "What would this cell look like in Patient 2?"
        "What would this cell look like in Patient 3?"
        ...
    Build a detailed, cell-level picture of patient differences
```

---

## 1.5 What Can MrVI Actually Tell Us?

Once trained, MrVI enables several powerful analyses:

### 1. Sample Stratification (Grouping Patients)

MrVI can automatically group patients based on their molecular profiles — and it does this **separately for each cell type**. This means:
- In T cells, Patients A, B, C might cluster together
- In B cells, Patients A, D, E might cluster together
- This reveals **cell-type-specific** patient groupings that global methods miss

### 2. Differential Expression (Finding Changed Genes)

For any two groups of patients, MrVI can find which genes change and **in which cell types** they change, all without pre-aggregation.

### 3. Metadata Association

MrVI can test whether patient-level variables (age, disease severity, treatment) are associated with molecular changes, and again, it does this at single-cell resolution.

---

## 1.6 The Datasets Used in the Paper

The authors tested MrVI on several datasets. Here are the main ones we will work with:

| Dataset | Description | Cells | Samples | What It Tests |
|---|---|---|---|---|
| **SymSim (synthetic)** | Computer-generated data with known ground truth | ~50,000 | 32 | Can MrVI recover known sample groups? |
| **PBMC 68K (semi-synthetic)** | Real blood cells with artificially added sample structure | ~68,000 | 32 | Can MrVI find subtle programmed differences? |
| **Haniffa COVID-19** | Real immune cells from COVID patients and healthy controls | ~600,000 | 130+ | Real-world discovery of disease mechanisms |
| **SciPlex (drug perturbation)** | Cancer cells treated with different drugs at different doses | ~200,000 | 100+ | Can MrVI recover drug dose-response? |
| **Crohn's Disease** | Gut cells from Crohn's patients and healthy controls | ~300,000 | 50+ | Real-world inflammatory bowel disease analysis |

In this tutorial, we will primarily work with the **PBMC** (blood cells) dataset because it is well-characterized and manageable in size, plus we will show you how to apply MrVI to the Crohn's disease data.

---

## 1.7 Summary of Day 1

| Concept | Plain English |
|---|---|
| **scRNA-seq** | Technology that reads what genes are active in each individual cell |
| **Multi-sample experiments** | Studying cells from many patients at once |
| **Batch effects** | Technical noise that makes different runs look different |
| **Pseudobulk** | Averaging all cells per patient per cell type (loses detail) |
| **MrVI** | A deep learning model that learns cell-level, sample-aware representations |
| **u (sample-unaware)** | Representation of cell state that ignores which patient it came from |
| **z (sample-aware)** | Representation that includes patient-specific biology |
| **Counterfactual** | Asking "what would this cell look like in a different patient?" |

---

## What is Next?

Tomorrow (Day 2), we will learn the background concepts you need: what scRNA-seq data actually looks like, what a Variational Autoencoder (VAE) is, and what "latent space" means. All explained simply with analogies!

---

[Next: Day 2 - Background Concepts →](day02_background.md)
