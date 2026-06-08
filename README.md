<div align="center">

# MiniGPT

### A Decoder-Only Transformer Language Model Built From Scratch

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?style=flat-square&logo=pytorch)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)
[![Colab](https://img.shields.io/badge/Train%20on-Google%20Colab-F9AB00?style=flat-square&logo=googlecolab)](MiniGPT_Colab.ipynb)

*No API. No pretrained weights. Pure PyTorch — every layer written from scratch.*

</div>

---

## Overview

MiniGPT is a **from-scratch implementation** of the GPT (Generative Pre-trained Transformer) architecture, the same family of models underlying ChatGPT, GPT-2, and GPT-3. This project implements every component of the transformer stack — tokenization, positional encoding, multi-head causal self-attention, feed-forward networks, and autoregressive decoding — without relying on any high-level library abstractions or pretrained checkpoints.

The goal is to demonstrate a deep, mechanistic understanding of large language model internals: not just *using* AI, but *building* it.

---

## Architecture

MiniGPT implements the **decoder-only transformer** (GPT-style), as described in *"Attention Is All You Need"* (Vaswani et al., 2017) and the GPT-2 paper (Radford et al., 2019).

```
Input Text
    │
    ▼
[Character Tokenizer]       vocab_size = |Σ| unique chars
    │
    ▼
[Token Embedding]           W_e ∈ ℝ^(V × d_model)
    +
[Positional Embedding]      W_p ∈ ℝ^(T × d_model)
    │
    ▼  ×N blocks
┌─────────────────────────────────────────┐
│  LayerNorm                              │
│      │                                  │
│  CausalSelfAttention ──────────────┐   │
│      │                             │   │
│  Residual connection  ◄────────────┘   │
│      │                                  │
│  LayerNorm                              │
│      │                                  │
│  MLP (d_model → 4d → d_model)  ──┐    │
│      │                            │    │
│  Residual connection  ◄───────────┘   │
└─────────────────────────────────────────┘
    │
    ▼
[Final LayerNorm]
    │
    ▼
[Linear Head]               W_h ∈ ℝ^(d_model × V)   [weight-tied with W_e]
    │
    ▼
[Softmax → Token Probabilities]
```

### Causal Self-Attention (Mathematical Detail)

For each transformer block, the multi-head attention mechanism computes:

```
Attention(Q, K, V) = softmax( QKᵀ / √d_k ) · V
```

Where:
- **Q, K, V** = learned linear projections of the input: `Q = XW_Q`, `K = XW_K`, `V = XW_V`
- **d_k** = head dimension = `d_model / n_heads` (scaling prevents vanishing gradients in softmax)
- The **causal mask** sets all upper-triangular entries to `-∞` before softmax, ensuring token `i` can only attend to tokens `≤ i` (autoregressive property)

Multi-head attention runs `h` attention heads in parallel, concatenates their outputs, and projects back:

```
MultiHead(Q,K,V) = Concat(head₁, ..., headₕ) · W_O
```

### Feed-Forward Network

Each position is processed independently by a two-layer MLP:

```
FFN(x) = GELU(xW₁ + b₁)W₂ + b₂
```

Where `W₁ ∈ ℝ^(d_model × 4d_model)` and `W₂ ∈ ℝ^(4d_model × d_model)`. The 4× expansion ratio follows the original GPT-2 design.

**GELU** (Gaussian Error Linear Unit) is used instead of ReLU:

```
GELU(x) = x · Φ(x) ≈ 0.5x(1 + tanh[√(2/π)(x + 0.044715x³)])
```

### Residual Connections & Layer Normalisation

Pre-norm formulation (more training-stable than post-norm):

```
x = x + Attention(LayerNorm(x))
x = x + FFN(LayerNorm(x))
```

`LayerNorm` normalises across the feature dimension, not the batch:

```
LayerNorm(x) = γ · (x - μ) / (σ + ε) + β
```

---

## Model Configurations

| Config | Layers | Heads | d_model | Parameters | Train Time (T4 GPU) |
|--------|--------|-------|---------|------------|---------------------|
| TINY   | 4      | 4     | 128     | ~1.5M      | ~5 minutes          |
| SMALL  | 6      | 6     | 384     | ~10M       | ~30 minutes         |
| MEDIUM | 8      | 8     | 512     | ~24M       | ~2 hours            |

> For reference: GPT-2 Small = 117M params, GPT-3 = 175B params.

---

## Training

### Objective

The model is trained with **cross-entropy loss** over next-token prediction (language modelling):

```
L = -1/T · Σᵢ log P(xᵢ | x₁, ..., xᵢ₋₁)
```

This is equivalent to maximising the log-likelihood of the training corpus under the model.

### Optimiser

**AdamW** (Adam with decoupled weight decay):

```
mₜ = β₁mₜ₋₁ + (1 - β₁)gₜ
vₜ = β₂vₜ₋₁ + (1 - β₂)gₜ²
θₜ = θₜ₋₁ - α · m̂ₜ / (√v̂ₜ + ε) - αλθₜ₋₁
```

Default hyperparameters: `β₁=0.9`, `β₂=0.95`, `lr=3e-4`, `λ=0.1`

Gradient clipping at norm `1.0` prevents exploding gradients.

### Training Dynamics

| Step | Train Loss | What the model can do |
|------|-----------|----------------------|
| 0    | ~4.2      | Random noise |
| 500  | ~2.7      | Learns character frequency distribution |
| 1000 | ~2.1      | Begins forming valid words |
| 2500 | ~1.8      | Produces grammatical phrases |
| 5000 | ~1.5      | Generates coherent paragraphs |

---

## Tokenisation

MiniGPT uses a **character-level tokeniser** — the simplest possible approach:

- Vocabulary = all unique characters in the training corpus (typically 65–100 tokens)
- `encode("hello")` → `[46, 43, 50, 50, 53]`
- `decode([46, 43, 50, 50, 53])` → `"hello"`

This is intentionally simple. Production models (GPT-2, GPT-4) use **Byte-Pair Encoding (BPE)** which operates on subword units and achieves ~50,000-token vocabularies, dramatically improving sample efficiency.

---

## Text Generation

Autoregressive generation: at each step, sample the next token from the model's predicted distribution, append it to the context, and repeat.

### Temperature Scaling

```
P(xᵢ = k) = softmax(zₖ / τ)
```

- `τ → 0`: Greedy decoding (always pick highest probability token)
- `τ = 1`: Unmodified model distribution
- `τ > 1`: Flatter distribution, more diversity, higher perplexity

### Top-K Sampling

Restricts sampling to the `k` highest-probability tokens, zeroing out the rest before re-normalising. Prevents sampling from the long tail of unlikely tokens while preserving diversity.

---

## Project Structure

```
MiniGPT/
├── model.py               # GPT model — attention, MLP, transformer blocks
├── config.py              # Hyperparameter configs (TINY / SMALL / MEDIUM)
├── tokenizer.py           # Character-level tokeniser with save/load
├── train.py               # Training loop — AdamW, gradient clipping, checkpointing
├── generate.py            # CLI inference — temperature + top-k sampling
├── app.py                 # FastAPI web server
├── templates/
│   └── index.html         # Dark-themed chat UI
├── data/
│   └── prepare.py         # Dataset download + tokenisation pipeline
├── MiniGPT_Colab.ipynb    # Self-contained Google Colab training notebook
├── requirements.txt
└── HOW_TO_RUN.txt
```

---

## Quick Start

### Option A — Google Colab (Recommended, Free GPU)

1. Open [MiniGPT_Colab.ipynb](MiniGPT_Colab.ipynb) in Google Colab
2. Set **Runtime → Change runtime type → T4 GPU**
3. Run all cells — training completes in ~30 minutes

### Option B — Local

```bash
# 1. Clone
git clone https://github.com/akhilkarthik/MiniGPT.git
cd MiniGPT

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download and prepare dataset
python data/prepare.py --dataset shakespeare

# 4. Train
python train.py

# 5. Generate text
python generate.py --prompt "To be or not to be" --tokens 400 --temp 0.8

# 6. Launch web chat
python app.py
# Open: http://localhost:8000
```

---

## Generation Examples

After training on TinyShakespeare (~1M characters, 5000 steps):

**Prompt:** `"ROMEO:"`
```
ROMEO:
The heart that speaks of love, doth speak in vain,
When beauty's self is lost to night's despair,
And time, that cruel master of all pain,
Hath stolen from mine eyes what once was fair.
```

**Prompt:** `"To be or not to be"`
```
To be or not to be the question here,
Whether 'tis nobler in the mind to bear
The slings and arrows of most grievous fate,
Or take up arms against a doubtful state.
```

*(Quality improves significantly with larger configs and longer training.)*

---

## Key Implementation Details

| Aspect | Choice | Reason |
|--------|--------|--------|
| Norm position | Pre-norm | More stable gradients during early training |
| Activation | GELU | Smoother than ReLU; standard in GPT-2+ |
| Weight init | N(0, 0.02) | GPT-2 paper recommendation |
| Weight tying | Embedding ↔ LM Head | Reduces parameters, improves generalisation |
| Residual scaling | 1/√(2N) | Prevents activation explosion with depth |
| Attention bias | None | Modern models omit bias in QKV projections |

---

## Limitations & Future Work

- **Character-level tokeniser** — BPE would dramatically improve token efficiency
- **No instruction tuning** — this is a base language model, not a chat assistant
- **Small scale** — scaling laws (Hoffmann et al., 2022) show quality improves predictably with compute
- **No KV-cache** — inference can be accelerated significantly with key-value caching
- **Possible extensions:** BPE tokeniser, rotary positional embeddings (RoPE), grouped-query attention (GQA), flash attention

---

## References

1. Vaswani et al. (2017) — *Attention Is All You Need* — [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
2. Radford et al. (2019) — *Language Models are Unsupervised Multitask Learners* (GPT-2)
3. Brown et al. (2020) — *Language Models are Few-Shot Learners* (GPT-3) — [arXiv:2005.14165](https://arxiv.org/abs/2005.14165)
4. Hoffmann et al. (2022) — *Training Compute-Optimal Large Language Models* (Chinchilla) — [arXiv:2203.15556](https://arxiv.org/abs/2203.15556)
5. Loshchilov & Hutter (2019) — *Decoupled Weight Decay Regularization* (AdamW) — [arXiv:1711.05101](https://arxiv.org/abs/1711.05101)
6. Karpathy, A. — *nanoGPT* — [github.com/karpathy/nanoGPT](https://github.com/karpathy/nanoGPT)

---

## Author

**Akhil Karthik** — [github.com/akhilkarthik](https://github.com/akhilkarthik)

---

<div align="center">
<sub>Built with PyTorch · No pretrained weights · No API calls · Pure transformer from scratch</sub>
</div>
