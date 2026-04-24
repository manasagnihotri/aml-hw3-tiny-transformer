# AML HW3 — Tiny Transformer for Next-Token Prediction

Assignment 3 for **Applied Machine Learning (COMS 4995)**.

This repository contains a complete PyTorch implementation of a **decoder-only
Tiny Transformer** trained on the **Tiny Shakespeare** corpus for next-token
prediction, including:

- Subword **BPE tokenizer** (vocab = 500)
- **Sinusoidal positional encoding**
- **Causal multi-head self-attention**
- **RMSNorm** + residual MLP blocks
- Cross-entropy training with **validation perplexity** tracking
- Attention heatmap visualization across layers, heads, and epochs
- **Positional-encoding ablation** study
- Sample text generation

## Final Results

| Metric | Value |
|---|---|
| Validation perplexity (with pos. enc.) | **44.48** |
| Validation perplexity (no pos. enc.)   | 51.49 (+15.8%) |
| Parameters | 524K |
| Epochs | 12 |

See `AML_HW3_Report.pdf` for the full report.

## Quickstart

```bash
python3 -m pip install -r requirements.txt
python3 train_tiny_transformer.py --epochs 12 --context_len 64 \
    --d_model 128 --n_heads 4 --n_layers 2 --output_dir artifacts_main
python3 train_tiny_transformer.py --epochs 8 --context_len 64 \
    --d_model 128 --n_heads 4 --n_layers 2 \
    --disable_pos_enc --output_dir artifacts_no_pos
python3 build_report_assets.py
```

## Project Structure

```
train_tiny_transformer.py   # Model + training loop
build_report_assets.py      # Figure generation from experiment artifacts
report/report.tex           # LaTeX source of the report
report/figures/             # Generated figures
artifacts_main/             # Main run outputs (metrics, checkpoint, attention)
artifacts_no_pos/           # Ablation run outputs
AML_HW3_Report.pdf          # Final report
```

## Reproducibility

All runs use seed 42 and deterministic settings; the exact config used for each
experiment is saved alongside the results in `config_used.json`.
