# Assignment 3 Report: Transformer is All You Need

## 1. Objective and Setup
- Implement a tiny Transformer language model for next-token prediction on Tiny Shakespeare.
- Framework: PyTorch.
- Reproducibility: include random seed and hardware used.

## 2. Data Preparation
- Dataset: Tiny Shakespeare corpus.
- Tokenizer: subword BPE tokenizer (vocab size <= 500).
- Sequence construction:
  - context length = `N` (default: 50)
  - input = first `N` tokens
  - target = shifted by one token
- Split: 80% train / 20% validation.

## 3. Model Architecture
- Token embedding + sinusoidal positional encoding.
- Transformer blocks:
  - causal multi-head self-attention
  - RMSNorm
  - feed-forward MLP
  - residual connections
- LM head projects hidden states to vocabulary logits.

## 4. Training Configuration
- Epochs:
- Batch size:
- Learning rate:
- Context length:
- Hidden size:
- Number of heads:
- Number of blocks:
- Optimizer:
- Loss: Cross-entropy.

## 5. Results
### 5.1 Learning Curves
- Insert `loss_curves.png`.
- Comment on train/validation trend and stability.

### 5.2 Validation Perplexity
- Report final validation CE loss:
- Report final validation PPL = exp(validation CE):

### 5.3 Attention Visualization
- Insert `attention_heatmap.png`.
- Discuss attention patterns (e.g., local dependencies, punctuation/line break behavior, diagonal dominance).

### 5.4 Sample Generation (Optional but recommended)
- Paste a short generated sample from `sample_generation.txt`.
- Briefly assess fluency/coherence.

## 6. Discussion and Reflection
- Which hyperparameters mattered most (learning rate, context length, model size)?
- How attention changed during training (if tracked at multiple epochs).
- Why positional encoding matters; what failed when removed (if ablated).
- Runtime/memory bottlenecks and practical constraints.

## 7. Conclusion
- Key takeaways on Transformer behavior in lightweight settings.
- What you would improve with more compute/time.

## 8. AI Tool Usage Disclosure (Required)
Use this section exactly and fill honestly:

> I used AI tools for: ____________________  
> I personally implemented/verified: ____________________  
> I personally analyzed/interpreted: ____________________
