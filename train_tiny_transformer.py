"""Tiny Transformer training pipeline for next-token prediction on Tiny Shakespeare.

Implements:
    * Byte-Pair Encoding subword tokenizer (vocab <= 500)
    * Sinusoidal positional encoding (optional for ablation)
    * Causal multi-head self-attention
    * RMSNorm + residual MLP Transformer blocks
    * Cross-entropy training with validation perplexity tracking
    * Attention snapshot export across training epochs
"""
import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer
from torch.utils.data import DataLoader, Dataset


TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def download_dataset(output_path: Path) -> None:
    if output_path.exists():
        return
    import urllib.request

    output_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(TINY_SHAKESPEARE_URL, str(output_path))


def train_or_load_bpe_tokenizer(
    text_path: Path, tokenizer_path: Path, vocab_size: int = 500
) -> Tokenizer:
    if tokenizer_path.exists():
        return Tokenizer.from_file(str(tokenizer_path))

    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"],
    )
    tokenizer.train(files=[str(text_path)], trainer=trainer)
    tokenizer.save(str(tokenizer_path))
    return tokenizer


class NextTokenDataset(Dataset):
    def __init__(self, token_ids: List[int], context_len: int, stride: Optional[int] = None):
        self.context_len = context_len
        self.stride = stride or context_len
        self.inputs: List[List[int]] = []
        self.targets: List[List[int]] = []
        limit = len(token_ids) - context_len
        for i in range(0, limit, self.stride):
            chunk = token_ids[i : i + context_len + 1]
            self.inputs.append(chunk[:-1])
            self.targets.append(chunk[1:])

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.tensor(self.inputs[idx], dtype=torch.long)
        y = torch.tensor(self.targets[idx], dtype=torch.long)
        return x, y


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return self.scale * (x / rms)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        bsz, seq_len, _ = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        def reshape_heads(t: torch.Tensor) -> torch.Tensor:
            return t.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        q = reshape_heads(q)
        k = reshape_heads(k)
        v = reshape_heads(v)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device), diagonal=1
        ).bool()
        scores = scores.masked_fill(causal_mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        out = self.out_proj(out)
        if return_attention:
            return out, attn
        return out, None


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_ratio: int, dropout: float):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.norm2 = RMSNorm(d_model)
        hidden = d_model * mlp_ratio
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        attn_out, attn = self.attn(self.norm1(x), return_attention=return_attention)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, attn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class TinyTransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_len: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        mlp_ratio: int,
        dropout: float,
        use_positional_encoding: bool = True,
    ):
        super().__init__()
        self.use_positional_encoding = use_positional_encoding
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_enc = PositionalEncoding(d_model, context_len)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(d_model, n_heads, mlp_ratio, dropout)
                for _ in range(n_layers)
            ]
        )
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        h = self.token_emb(x)
        if self.use_positional_encoding:
            h = self.pos_enc(h)
        h = self.dropout(h)
        collected_attn = []
        for block in self.blocks:
            h, attn = block(h, return_attention=return_attention)
            if return_attention:
                collected_attn.append(attn)
        h = self.norm(h)
        logits = self.lm_head(h)
        return logits, collected_attn


@dataclass
class Config:
    seed: int = 42
    vocab_size: int = 500
    context_len: int = 64
    stride: int = 32
    batch_size: int = 64
    epochs: int = 12
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 100
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    mlp_ratio: int = 4
    dropout: float = 0.1
    num_workers: int = 0
    data_path: str = "data/tiny_shakespeare.txt"
    tokenizer_path: str = "artifacts/tokenizer.json"
    output_dir: str = "artifacts"
    generate_tokens: int = 200
    generation_prompt: str = "ROMEO:"
    use_positional_encoding: bool = True
    attn_snapshot_epochs: List[int] = field(default_factory=lambda: [0, 5, 11])
    experiment_name: str = "main"


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits, _ = model(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), y.view(-1), reduction="sum"
            )
            total_loss += loss.item()
            total_tokens += y.numel()
    return total_loss / total_tokens


@torch.no_grad()
def capture_attention_snapshot(
    model: TinyTransformerLM,
    sample_ids: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """Return stacked attention tensor of shape (n_layers, n_heads, T, T)."""
    model.eval()
    x = sample_ids.unsqueeze(0).to(device)
    _, attn_layers = model(x, return_attention=True)
    stacked = torch.stack([a[0].cpu() for a in attn_layers], dim=0)  # (L, H, T, T)
    return stacked.numpy()


@torch.no_grad()
def generate_text(
    model: TinyTransformerLM,
    tokenizer: Tokenizer,
    prompt: str,
    cfg: Config,
    device: torch.device,
    temperature: float = 0.9,
    top_k: int = 40,
) -> str:
    model.eval()
    token_ids = tokenizer.encode(prompt).ids
    if not token_ids:
        token_ids = [tokenizer.token_to_id("[BOS]")]

    for _ in range(cfg.generate_tokens):
        x = torch.tensor(token_ids[-cfg.context_len :], dtype=torch.long, device=device).unsqueeze(0)
        logits, _ = model(x)
        next_logits = logits[0, -1] / max(1e-5, temperature)
        if top_k > 0:
            v, _ = torch.topk(next_logits, k=min(top_k, next_logits.size(-1)))
            next_logits[next_logits < v[-1]] = -float("inf")
        probs = F.softmax(next_logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1).item()
        token_ids.append(next_id)
    return tokenizer.decode(token_ids)


def train(cfg: Config) -> Dict:
    set_seed(cfg.seed)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "attention_snapshots").mkdir(parents=True, exist_ok=True)

    data_path = Path(cfg.data_path)
    tokenizer_path = Path(cfg.tokenizer_path)
    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)

    download_dataset(data_path)
    tokenizer = train_or_load_bpe_tokenizer(data_path, tokenizer_path, cfg.vocab_size)

    text = data_path.read_text(encoding="utf-8")
    token_ids = tokenizer.encode(text).ids

    split_idx = int(0.8 * len(token_ids))
    train_ids = token_ids[:split_idx]
    val_ids = token_ids[split_idx:]

    train_ds = NextTokenDataset(train_ids, cfg.context_len, stride=cfg.stride)
    val_ds = NextTokenDataset(val_ids, cfg.context_len, stride=cfg.context_len)
    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab_size = tokenizer.get_vocab_size()
    model = TinyTransformerLM(
        vocab_size=vocab_size,
        context_len=cfg.context_len,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        mlp_ratio=cfg.mlp_ratio,
        dropout=cfg.dropout,
        use_positional_encoding=cfg.use_positional_encoding,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{cfg.experiment_name}] Parameters: {n_params/1e3:.1f}K")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    steps_per_epoch = max(1, len(train_loader))
    total_steps = cfg.epochs * steps_per_epoch

    def lr_lambda(step: int) -> float:
        if step < cfg.warmup_steps:
            return (step + 1) / max(1, cfg.warmup_steps)
        progress = (step - cfg.warmup_steps) / max(1, total_steps - cfg.warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    train_losses, val_losses, val_ppls = [], [], []
    snapshot_sample_ids, _ = val_ds[0]
    epoch_times: List[float] = []

    for epoch in range(cfg.epochs):
        t0 = time.time()
        model.train()
        running_loss, total_tokens = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            batch_tokens = y.numel()
            running_loss += loss.item() * batch_tokens
            total_tokens += batch_tokens

        train_ce = running_loss / total_tokens
        val_ce = evaluate(model, val_loader, device)
        val_ppl = math.exp(val_ce)

        train_losses.append(train_ce)
        val_losses.append(val_ce)
        val_ppls.append(val_ppl)
        epoch_times.append(time.time() - t0)

        if epoch in cfg.attn_snapshot_epochs:
            attn = capture_attention_snapshot(model, snapshot_sample_ids, device)
            np.save(output_dir / "attention_snapshots" / f"epoch_{epoch:02d}.npy", attn)

        print(
            f"[{cfg.experiment_name}] Epoch {epoch + 1:02d}/{cfg.epochs} "
            f"| train CE={train_ce:.4f} | val CE={val_ce:.4f} "
            f"| val PPL={val_ppl:.2f} | {epoch_times[-1]:.1f}s"
        )

    # Final attention snapshot if not already captured.
    final_attn = capture_attention_snapshot(model, snapshot_sample_ids, device)
    np.save(output_dir / "attention_snapshots" / "final.npy", final_attn)
    np.save(output_dir / "attention_snapshots" / "sample_ids.npy", snapshot_sample_ids.numpy())

    torch.save(model.state_dict(), output_dir / "tiny_transformer.pt")
    generation = generate_text(model, tokenizer, cfg.generation_prompt, cfg, device)
    (output_dir / "sample_generation.txt").write_text(generation, encoding="utf-8")

    metrics = {
        "train_ce_per_epoch": train_losses,
        "val_ce_per_epoch": val_losses,
        "val_ppl_per_epoch": val_ppls,
        "train_ce_last": train_losses[-1],
        "val_ce_last": val_losses[-1],
        "val_ppl_last": val_ppls[-1],
        "n_params": n_params,
        "vocab_size_effective": vocab_size,
        "train_sequences": len(train_ds),
        "val_sequences": len(val_ds),
        "epoch_times": epoch_times,
        "avg_epoch_seconds": sum(epoch_times) / len(epoch_times),
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output_dir / "config_used.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    return metrics


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Train a tiny Transformer for next-token prediction.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--context_len", type=int, default=64)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--vocab_size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="artifacts")
    parser.add_argument("--experiment_name", type=str, default="main")
    parser.add_argument("--disable_pos_enc", action="store_true")
    args = parser.parse_args()
    return Config(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        context_len=args.context_len,
        stride=args.stride,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
        vocab_size=args.vocab_size,
        seed=args.seed,
        output_dir=args.output_dir,
        experiment_name=args.experiment_name,
        use_positional_encoding=not args.disable_pos_enc,
    )


if __name__ == "__main__":
    cfg = parse_args()
    metrics = train(cfg)
    print("\nFinal metrics:")
    print(f"val CE: {metrics['val_ce_last']:.4f}")
    print(f"val PPL: {metrics['val_ppl_last']:.2f}")
    print(f"avg epoch time: {metrics['avg_epoch_seconds']:.1f}s")
