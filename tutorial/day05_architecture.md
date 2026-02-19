# Day 5: Understanding the MrVI Architecture

Today we open the hood and look inside MrVI. We will understand every component of the model, piece by piece, with diagrams and analogies.

---

## 5.1 The Big Picture: MrVI's Two-Level Architecture

MrVI is not a simple VAE. It has a **two-level hierarchical structure** with two latent spaces. Here is the complete picture:

```
                    ┌─────────────────────────────────────────┐
                    │               MrVI Model                │
                    │                                         │
  Gene counts (x)   │   ┌──────────┐    ┌──────────────┐     │
  Sample ID (s)  ──►│   │ ENCODER  │──► │ u (cell state)│     │
  Batch ID (b)      │   │          │    │ "Who am I?"   │     │
                    │   └──────────┘    └───────┬───────┘     │
                    │                           │              │
                    │                   ┌───────▼───────┐     │
                    │   Sample ID (s)──►│ u → z mapping │     │
                    │                   │ "How does my   │     │
                    │                   │  sample change │     │
                    │                   │  me?"          │     │
                    │                   └───────┬───────┘     │
                    │                           │              │
                    │                   ┌───────▼───────┐     │
                    │                   │ z (cell + sample)│   │
                    │                   │ "Who am I in    │   │
                    │                   │  this patient?" │   │
                    │                   └───────┬───────┘     │
                    │                           │              │
                    │                   ┌───────▼───────┐     │
                    │   Batch ID (b)───►│   DECODER     │     │
                    │                   │ z → gene counts│     │
                    │                   └───────┬───────┘     │
                    │                           │              │
                    │                   ┌───────▼───────┐     │
                    │                   │ Reconstructed  │     │
                    │                   │ gene counts    │     │
                    │                   └───────────────┘     │
                    └─────────────────────────────────────────┘
```

### The Two Latent Variables

| Variable | Name | Dimension | What It Captures |
|---|---|---|---|
| **u** | Sample-unaware | 5-10D | Pure cell identity (cell type, cell state) — the same whether this cell is in Patient 1 or Patient 100 |
| **z** | Sample-aware | 30D | Cell identity PLUS sample-specific effects — what this cell actually looks like in its specific patient |

### Analogy: The Actor Analogy

Think of cells as actors in a play:
- **u** = The actor's identity (who they are: their training, their style)
- **z** = The actor's specific performance (how they play the role TODAY, influenced by the director/patient, the theater/batch, etc.)

The same actor (same u) might give a different performance (different z) depending on the director (sample/patient).

---

## 5.2 The Encoder: From Gene Counts to Cell Identity (u)

The encoder takes a cell's gene expression and maps it to the latent variable **u**.

### Architecture Details (From the Code)

```
Input: x (gene counts, log-transformed internally)
       s (sample index)

Step 1: x → log(1 + x)                          # Log-transform
Step 2: log(1+x) → Linear(n_genes, 128) → ReLU  # First feature layer
Step 3: → ConditionalBatchNorm(128, n_samples)    # Normalize per sample
Step 4: → Linear(128, 128) → ReLU                # Second feature layer  
Step 5: → ConditionalBatchNorm(128, n_samples)    # Normalize per sample again
Step 6: Concatenate [features, sample_embedding]  # Add sample info
Step 7: → Neural network → μ_u, σ_u              # Output mean and variance
Step 8: u = μ_u + σ_u × ε,  where ε ~ N(0,1)    # Reparameterization trick
```

### What is Conditional Batch Normalization?

Regular batch normalization normalizes data so it has mean 0 and variance 1. **Conditional** batch normalization does this **differently for each sample**:

```python
# Regular BatchNorm: Same normalization for all cells
output = (input - mean) / std * gamma + beta

# Conditional BatchNorm: Different gamma, beta PER SAMPLE
output = (input - mean) / std * gamma[sample_id] + beta[sample_id]
```

**Why?** This helps the encoder learn sample-specific scaling. Each sample gets its own normalization parameters, which helps disentangle sample effects from cell-state effects.

### What is the Reparameterization Trick?

The encoder does not output u directly. It outputs the **parameters of a distribution** (mean μ and variance σ²), then we **sample** from that distribution.

But sampling is not differentiable (we cannot compute gradients through random operations). The trick:

```
Instead of: u ~ Normal(μ, σ²)         ← can't backpropagate through this
Do this:    ε ~ Normal(0, 1)           ← sample from standard normal
            u = μ + σ × ε              ← deterministic function of μ, σ, ε
```

Now we CAN compute gradients with respect to μ and σ, because the randomness is isolated in ε.

---

## 5.3 Sample Embeddings: Learning What Makes Each Sample Unique

Each sample (patient) gets its own **embedding vector** — a small learned representation:

```python
# From the code:
self.sample_embeddings = nn.Embedding(n_sample, n_latent_sample)
# Example: 32 samples, each represented by a 2D vector
```

| Sample | Embedding (learned) |
|---|---|
| Patient_01 | [0.5, -0.3] |
| Patient_02 | [-0.1, 0.8] |
| Patient_03 | [0.4, -0.2] |
| ... | ... |

These embeddings are **learned during training**. Similar patients will end up with similar embeddings. The model discovers relationships between patients automatically.

### Analogy

Think of the sample embedding as a "patient profile" that the model creates. Initially, it is random. After training, it captures the key ways patients differ (e.g., one dimension might correlate with disease severity, another with age).

---

## 5.4 The u → z Mapping: Adding Sample-Specific Effects

This is the **key innovation** of MrVI. Given a cell's identity (u) and which sample it belongs to, compute the sample-aware representation (z):

### Linear Version (Used in the Paper's Archive Code)

```python
# For each sample s, there is a matrix A_s and offset b_s:
z = u + A_s @ u_detached + b_s
```

Translation: "Start with u (cell identity), then add a sample-specific transformation."

The `u_detached` means the gradient does not flow back through this path — this is a design choice to stabilize training.

### Attention-Based Version (Used in the Newer Code)

The latest version uses **multi-head attention** between the cell representation and the sample embedding:

```
z = u + f(u, sample_embedding)
```

Where f is a function learned by the network that tells it: "Given this cell state (u) in this sample (s), how should the representation change?"

### Why Two Separate Latent Spaces?

```
u alone:     "This is a CD4+ T cell"
z = u + Δ:   "This is a CD4+ T cell in a severe COVID patient,
              with elevated inflammatory genes"
```

The difference (Δ = z - u) captures the **sample-specific effect**. Different cells in the same sample might have different Δ values — that is the power! MrVI does not assume all cells in a sample are affected the same way.

---

## 5.5 The Decoder: From Latent Space to Gene Expression

The decoder takes z (sample-aware representation) and reconstructs the gene expression counts.

### Architecture (Linear Decoder)

```
Input: z (latent representation, 10-30D)
       batch_info (one-hot encoded batch)

Step 1: Concatenate [z, batch_one_hot]
Step 2: h_raw = A_main @ z                              # Main linear mapping
Step 3: h_batch = A_batch[batch_id] @ z_detach + offset  # Batch-specific adjustment
Step 4: h = softmax(h_raw + h_batch)                     # Normalize to proportions
Step 5: μ = h × library_size                             # Scale by total counts
Step 6: Output: NegativeBinomial(μ, θ)                   # Gene counts distribution
```

### Why a LINEAR Decoder?

The paper uses a mostly **linear** decoder (a single matrix multiplication from z to genes). This is intentional:

1. **Interpretability**: A linear mapping means each latent dimension corresponds to a specific "gene program"
2. **Identifiability**: The latent space is more meaningful and consistent
3. **Simplicity**: Fewer parameters, less overfitting
4. **The nonlinearity is in the encoder**: The encoder is nonlinear, so the model can still capture complex patterns

### How Batch Correction Works in the Decoder

The decoder accounts for batch effects by having **separate parameters for each batch**:

```
Gene expression = Main_signal(z) + Batch_adjustment(z, batch_id)
```

The main signal comes from z (biology), and the batch adjustment accounts for technical differences. During analysis, we use only the main signal.

---

## 5.6 The Prior: What Do We Expect Before Seeing Data?

In Bayesian statistics, the **prior** is what we believe before seeing data. MrVI uses:

### Prior on u (Sample-Unaware Representation)

**Mixture of Gaussians prior**:

```
p(u) = Σ_k  π_k × Normal(μ_k, Σ_k)
```

This is a mixture of K Gaussian distributions (the paper uses K=20). Each Gaussian component can represent a cell type or cell state.

**Why a mixture and not just a single Gaussian?** A single Gaussian would force all cells to cluster around one center. A mixture allows multiple centers — one for each cell type.

```
Single Gaussian prior:       Mixture of Gaussians prior:
    ○                           ○     ○
   ○○○                         ○○○   ○○○
  ○○○○○                      ○○○○○ ○○○○○
 All cells in one blob        Different cell types form different clusters
```

### Prior on z Given u

```
p(z | u) = Normal(u, I)
```

Given a cell's identity (u), its sample-aware representation (z) is expected to be close to u, with some deviation. The deviation captures the sample-specific effects.

---

## 5.7 The Complete Data Flow (Step by Step)

Let us trace what happens when a single cell goes through MrVI:

```
1. INPUT
   Cell_42 from Patient_05, processed at Site_B
   Gene counts: [0, 3, 0, 12, 0, 1, 8, ...]  (3000 values)

2. ENCODER (x → u)
   a. Log-transform: [0, 1.39, 0, 2.56, 0, 0.69, 2.20, ...]
   b. Feature extraction: [1.2, -0.5, 0.8, 0.3, ...]  (128 values)
   c. Conditional BatchNorm (using Patient_05 parameters)
   d. More feature extraction
   e. Concatenate with Patient_05 embedding: [1.2, -0.5, ..., 0.5, -0.3]
   f. Predict μ_u and σ_u
   g. Sample: u = [-0.3, 1.5, 0.2, -0.8, 0.6]  (5 values)

3. u → z MAPPING
   a. Get Patient_05's transformation matrix A_5
   b. z = u + A_5 @ u + offset_5
   c. z = [-0.1, 1.2, 0.5, -0.6, 0.8, ..., 0.3]  (30 values)

4. DECODER (z → gene counts)
   a. Concatenate z with batch one-hot: [z..., 0, 1]  (Site_B)
   b. h = softmax(A_main @ z + A_site_B @ z + offset_site_B)
   c. h = [0.001, 0.005, 0.0002, 0.02, ...]  (gene proportions)
   d. library_size = sum(original counts) = 2847
   e. μ = h × 2847 = [2.8, 14.2, 0.6, 57.0, ...]
   f. Distribution: NegativeBinomial(μ, θ) for each gene

5. LOSS
   a. Reconstruction: -log P(original counts | NegBinom(μ, θ))
   b. KL divergence: KL(q(u|x) || p(u))
   c. Total = Reconstruction + KL
```

---

## 5.8 MrVI vs. Standard scVI: Key Differences

| Feature | scVI | MrVI |
|---|---|---|
| Latent spaces | One (z) | Two (u and z) |
| Sample modeling | Treats sample as batch | Explicitly models sample effects |
| Sample comparisons | Not directly possible | Built-in counterfactual comparisons |
| Prior | Standard Normal | Mixture of Gaussians |
| Encoder | Standard MLP | Conditional BatchNorm + Sample embeddings |
| Key output | Cell embeddings | Cell embeddings + sample distance matrices |
| Main question answered | "What cells do I have?" | "How do my samples differ at cell level?" |

---

## 5.9 Code: Building MrVI Piece by Piece

Let us implement simplified versions of each component to understand them:

```python
import torch
import torch.nn as nn
import torch.distributions as dist

class SimplifiedEncoder(nn.Module):
    """
    Simplified version of MrVI's encoder.
    Maps gene counts + sample ID → u (cell state distribution)
    """
    def __init__(self, n_genes, n_samples, n_latent_u=5, n_hidden=128):
        super().__init__()
        self.sample_embeddings = nn.Embedding(n_samples, 2)
        self.feature_net = nn.Sequential(
            nn.Linear(n_genes, n_hidden),
            nn.ReLU(),
            nn.Linear(n_hidden, n_hidden),
            nn.ReLU(),
        )
        self.mu_layer = nn.Linear(n_hidden + 2, n_latent_u)
        self.var_layer = nn.Sequential(
            nn.Linear(n_hidden + 2, n_latent_u),
            nn.Softplus()  # Ensures variance is positive
        )

    def forward(self, x, sample_idx):
        x_log = torch.log1p(x)
        features = self.feature_net(x_log)
        sample_emb = self.sample_embeddings(sample_idx)
        combined = torch.cat([features, sample_emb], dim=-1)
        mu = self.mu_layer(combined)
        var = self.var_layer(combined) + 1e-5
        return dist.Normal(mu, var.sqrt())


class SimplifiedUtoZ(nn.Module):
    """
    Maps u (cell state) + sample → z (sample-aware state).
    Each sample has its own linear transformation.
    """
    def __init__(self, n_latent_u, n_samples, n_latent_z=10):
        super().__init__()
        self.transforms = nn.Parameter(
            torch.randn(n_samples, n_latent_u, n_latent_z) * 0.01
        )
        self.offsets = nn.Parameter(torch.zeros(n_samples, n_latent_z))

    def forward(self, u, sample_idx):
        A = self.transforms[sample_idx]
        offset = self.offsets[sample_idx]
        delta = torch.bmm(u.unsqueeze(1), A).squeeze(1) + offset
        z = u[..., :self.transforms.shape[-1]] + delta
        return z


class SimplifiedDecoder(nn.Module):
    """
    Maps z → gene count distributions.
    Uses a linear decoder with Negative Binomial output.
    """
    def __init__(self, n_latent_z, n_genes):
        super().__init__()
        self.linear = nn.Linear(n_latent_z, n_genes, bias=True)
        self.log_theta = nn.Parameter(torch.zeros(n_genes))

    def forward(self, z, library_size):
        h = torch.softmax(self.linear(z), dim=-1)
        mu = h * library_size.unsqueeze(-1)
        theta = self.log_theta.exp()
        return mu, theta


# Test the components
n_genes, n_samples = 3000, 16
batch_size = 32

encoder = SimplifiedEncoder(n_genes, n_samples)
u_to_z = SimplifiedUtoZ(5, n_samples, 10)
decoder = SimplifiedDecoder(10, n_genes)

# Fake data
x = torch.randint(0, 100, (batch_size, n_genes)).float()
sample_idx = torch.randint(0, n_samples, (batch_size,))
library = x.sum(dim=1)

# Forward pass
qu = encoder(x, sample_idx)        # Encode to u distribution
u = qu.rsample()                    # Sample u
z = u_to_z(u, sample_idx)          # Map u → z
mu, theta = decoder(z, library)     # Decode z → gene distributions

print(f"Input shape: {x.shape}")
print(f"u shape: {u.shape}")
print(f"z shape: {z.shape}")
print(f"Output (mu) shape: {mu.shape}")
print(f"Output (theta) shape: {theta.shape}")
```

---

## 5.10 Summary of Day 5

| Component | Input | Output | Purpose |
|---|---|---|---|
| **Encoder** | Gene counts + sample ID | Distribution over u | Find the cell's core identity |
| **Sample Embeddings** | Sample index | Low-dim vector | Learn what makes each sample unique |
| **u → z Mapping** | u + sample info | z | Add sample-specific biology to cell identity |
| **Decoder** | z + batch info | Gene count distribution | Reconstruct expression from latent space |
| **Cond. BatchNorm** | Features + sample ID | Normalized features | Sample-specific normalization in encoder |

### The Key Insight

MrVI's power comes from the **separation of u and z**:
- **u** tells you WHAT a cell is (invariant across samples)
- **z** tells you what a cell looks like IN A SPECIFIC SAMPLE
- The **difference** (z - u, loosely) captures sample-specific effects
- By computing z for different samples (counterfactuals), you can ask "how would this cell differ between Patient A and Patient B?"

---

## What is Next?

Tomorrow (Day 6), we dive into the math — the loss function, KL divergence, the Evidence Lower Bound (ELBO), and how MrVI is trained. All made simple with step-by-step derivations.

---

[← Day 4](day04_preprocessing.md) | [Day 6 →](day06_math.md)
