# miniGPT

A decoder-only transformer language model built from scratch in PyTorch, trained on the TinyShakespeare dataset for character-level text generation.

---

## Overview

This project implements a GPT-style transformer from the ground up without using any high-level abstractions. The goal was to develop a deep understanding of transformer architecture by implementing every component manually — from self-attention to positional embeddings to the autoregressive generation loop.

---

## Architecture

| Component | Details |
|---|---|
| Model type | Decoder-only transformer (GPT-style) |
| Tokenization | Character-level |
| Embedding dim | 128 |
| Attention heads | 4 (multi-head) |
| Transformer layers | 4 |
| Context length | 64 |
| Dataset | TinyShakespeare (~1M characters) |

### Components Implemented
- **Causal Self-Attention** — scaled dot-product attention with causal masking to prevent attending to future tokens
- **Multi-Head Attention** — parallel attention heads with learned projections, each attending to different aspects of the input
- **Transformer Block** — attention + MLP with residual connections and LayerNorm (Pre-LN architecture)
- **Positional Embeddings** — learned position embeddings added to token embeddings
- **Autoregressive Inference** — token-by-token generation with temperature scaling and top-k sampling

---

## Project Structure

```
transformer/
├── model.py              # MiniGPT model definition
├── attention.py          # Causal self-attention and multi-head attention
├── transformer_block.py  # Transformer block (attention + MLP + norms)
├── dataset.py            # Character-level dataset and tokenizer
├── train.py              # Training loop
├── generate.py           # Inference and text generation
├── shake_data.py         # TinyShakespeare data download script
└── input.txt             # Training data
```

---

## Training

The model was trained using:
- **Optimizer:** AdamW (lr=3e-4)
- **Loss:** Cross-entropy
- **Hardware:** Google Colab (T4 GPU)
- **Final loss:** ~1.4

---

## Sample Output

Prompt: `"To be or not to be"`

```
To be or not to be her fall them faistion-ficties live of I will lild and tilliot we with my notstand to she day firnger.

ALINGSTER:
I'll neay his carrvied for the surstiond a seake and me che sight than of you morres
```

---

## Getting Started

```bash
# Clone the repo
git clone https://github.com/Haddoww/miniGPT.git
cd miniGPT

# Install dependencies
pip install torch

# Download training data
python transformer/shake_data.py

# Train the model
python transformer/train.py

# Generate text
python transformer/generate.py
```

---

## What I Learned

- How attention scores are computed, scaled, and masked for causal language modeling
- Why residual connections and LayerNorm are critical for stable training in deep networks
- The relationship between embedding dimension, number of heads, and head dimension in multi-head attention
- How autoregressive generation works and how temperature and top-k affect output diversity
- The impact of context length and model capacity on output coherence

---

## Resume Bullets

- Built a decoder-only transformer language model from scratch in PyTorch, implementing causal self-attention, multi-head attention, positional embeddings, and autoregressive text generation without high-level abstractions
- Designed and trained a character-level GPT-style architecture on the TinyShakespeare dataset, iterating on model capacity and achieving a final cross-entropy loss of ~1.4
- Implemented a multi-head attention module with learned Q/K/V projections, causal masking via upper-triangular fill, and output projection, improving model expressiveness over single-head attention
- Developed an inference pipeline with temperature scaling and top-k sampling for controllable text generation
