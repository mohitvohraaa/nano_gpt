# NanoGPT

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/19EX6X_q_KbmjtFu2hfE7z_gqvOsVvMTA)

A minimal GPT language model implemented from scratch in PyTorch, designed to run in Google Colab with GPU acceleration. This notebook walks through every component of a transformer-based language model -- from character-level tokenization and token embeddings to causal self-attention and autoregressive text generation.

---

## Overview

This project is a hands-on implementation of a small GPT model trained on a custom text corpus. The entire model -- tokenization, architecture, training loop, and text generation -- is contained in a single Jupyter notebook. The goal is to provide a clear, self-contained reference for understanding how modern language models work at a fundamental level.

The model is trained on an algorithms dataset and learns to generate code-like text by predicting the next character in a sequence.

---

## Architecture

```
Input Characters
      |
 Character Encoding (stoi / itos mapping)
      |
 Token Embedding + Positional Embedding
      |
 Transformer Block x N
   |-- LayerNorm -> Multi-Head Self-Attention -> Residual
   |-- LayerNorm -> Feed-Forward Network      -> Residual
      |
 Final LayerNorm
      |
 Linear Head (vocab projection)
      |
 Output Logits
```

### Components

- **Head** -- Single self-attention head with learned Key, Query, and Value projections. Applies a causal mask to prevent attending to future positions.
- **MultiheadAttention** -- Concatenates multiple attention heads and projects the result back to the embedding dimension.
- **FeedForward** -- Two-layer MLP with ReLU activation and a 4x expansion factor, followed by dropout.
- **Block** -- Pre-LayerNorm transformer block combining multi-head attention and feed-forward with residual connections.
- **GPTLanguageModel** -- Assembles token and positional embeddings, stacks transformer blocks, applies final layer norm, and projects to vocabulary logits.

---

## Model Configuration

| Parameter        | Value   | Description                                  |
|------------------|---------|----------------------------------------------|
| `batch_size`     | 64      | Training batch size                          |
| `block_size`     | 256     | Context window length (max sequence length)  |
| `n_embed`        | 384     | Embedding dimension                          |
| `n_head`         | 6       | Number of attention heads                    |
| `n_layer`        | 6       | Number of transformer blocks                 |
| `dropout`        | 0.2     | Dropout rate                                 |
| `learning_rate`  | 3e-4    | AdamW learning rate                          |
| `max_iters`      | 2000    | Training iterations                          |
| `eval_interval`  | 500     | Steps between evaluation prints              |
| `eval_iters`     | 200     | Batches used for loss estimation             |

The resulting model has approximately 10.89 million parameters.

---

## Training Results

| Step  | Train Loss | Val Loss |
|-------|------------|----------|
| 0     | 5.2995     | 5.3069   |
| 500   | 1.8576     | 2.0235   |
| 1000  | 1.1734     | 1.3885   |
| 1500  | 0.9912     | 1.2585   |
| 1999  | 0.9094     | 1.1922   |

---

## Notebook Structure

The notebook is organized into the following sections:

1. **Setup** -- Imports and GPU configuration
2. **Data Loading** -- Reading and inspecting the training corpus
3. **Tokenization** -- Building a character-level encoder/decoder (`stoi`, `itos`)
4. **Dataset Splitting** -- 90/10 train/validation split
5. **Batch Generation** -- Sliding window sampling for training batches
6. **Loss Estimation** -- Evaluating model loss on train and validation sets
7. **Model Implementation** -- Building the transformer from scratch:
   - `Head` (single attention head)
   - `MultiheadAttention`
   - `FeedForward`
   - `Block` (transformer block)
   - `GPTLanguageModel`
8. **Training Loop** -- AdamW optimization with periodic evaluation
9. **Text Generation** -- Autoregressive sampling from the trained model
10. **GitHub Push** -- Instructions for saving the notebook to GitHub from Colab

---

## Running in Google Colab

Click the badge above or use this direct link: [Open in Colab](https://colab.research.google.com/drive/19EX6X_q_KbmjtFu2hfE7z_gqvOsVvMTA)

1. Ensure GPU runtime is enabled: `Runtime > Change runtime type > T4 GPU`
3. Upload your training data as `algorithms_dataset.txt` to the Colab environment
4. Run all cells sequentially

---

## Pushing to GitHub from Colab

The notebook includes cells for pushing directly to GitHub using a Personal Access Token:

1. Generate a PAT at `Settings > Developer settings > Personal access tokens`
2. Add it as a Colab secret named `GITHUB_TOKEN`
3. Configure your git email and username in the notebook
4. Run the commit and push cells

---

## Dependencies

| Library  | Purpose                           |
|----------|-----------------------------------|
| PyTorch  | Deep learning framework           |
| CUDA     | GPU acceleration (via Colab T4)   |

---

## How It Works

1. **Tokenization** -- Characters are mapped to integers using a simple dictionary-based encoder. This avoids the complexity of BPE tokenizers while still being effective for small datasets.

2. **Embedding** -- Token IDs are converted to dense vectors via learned token embeddings. Position information is added through learned positional embeddings.

3. **Attention** -- Each attention head computes weighted combinations of values based on the similarity of queries and keys. The causal mask ensures each position can only attend to past tokens.

4. **Training** -- The model is trained with cross-entropy loss to predict the next token at each position. Optimization uses AdamW with gradient-based updates.

5. **Generation** -- New text is generated by repeatedly sampling the next token from the model's output distribution and appending it to the context.

---

## Acknowledgments

- Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT) for the foundational approach to building GPT models from scratch.
- The original [Attention Is All You Need](https://arxiv.org/abs/1706.03762) paper by Vaswani et al. (2017).
- The [GPT-2 paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) by Radford et al. (2019).

---

## License

This project is available for educational and personal use.
