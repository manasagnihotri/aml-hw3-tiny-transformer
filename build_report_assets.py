"""Build all figures, tables, and processed text needed for the LaTeX report."""
import json
import math
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches
from matplotlib.gridspec import GridSpec

from tokenizers import Tokenizer


ROOT = Path(__file__).parent
ART_MAIN = ROOT / "artifacts_main"
ART_NOPOS = ROOT / "artifacts_no_pos"
REPORT_DIR = ROOT / "report"
FIG_DIR = REPORT_DIR / "figures"
TOKENIZER_PATH = ROOT / "artifacts" / "tokenizer.json"


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def clean_bpe_tokens(tokens: List[str]) -> str:
    """Convert a list of ByteLevel BPE tokens to human-readable text."""
    text = "".join(tokens)
    text = text.replace("\u0120", " ")  # BPE space marker
    text = text.replace("\u010a", "\n")  # BPE newline marker
    return text


def decode_ids_readable(tokenizer: Tokenizer, ids: List[int]) -> str:
    tokens = [tokenizer.id_to_token(i) for i in ids]
    return clean_bpe_tokens(tokens)


def save_architecture_figure(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")

    blocks = [
        ("Input\nTokens", "#FFFFFF"),
        ("Token\nEmbedding\n(V x d)", "#FFFFFF"),
        ("Sinusoidal\nPositional\nEncoding", "#FFFFFF"),
        ("Transformer\nBlock #1\n(RMSNorm +\nCausal MHA +\nResidual + MLP)", "#FFFFFF"),
        ("Transformer\nBlock #2\n(RMSNorm +\nCausal MHA +\nResidual + MLP)", "#FFFFFF"),
        ("Final\nRMSNorm", "#FFFFFF"),
        ("Linear\nLM Head\n(d x V)", "#FFFFFF"),
        ("Next-Token\nLogits", "#FFFFFF"),
    ]

    widths = [0.8, 1.0, 1.1, 1.3, 1.3, 0.9, 1.0, 1.0]
    total = sum(widths) + 0.35 * (len(widths) - 1)
    start = (10 - total) / 2
    x = start
    centers = []
    for (label, color), w in zip(blocks, widths):
        rect = patches.FancyBboxPatch(
            (x, 1.3),
            w,
            1.5,
            boxstyle="round,pad=0.04,rounding_size=0.12",
            linewidth=1.1,
            edgecolor="#000000",
            facecolor=color,
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2,
            2.05,
            label,
            ha="center",
            va="center",
            fontsize=9.2,
        )
        centers.append((x + w / 2, x, x + w))
        x += w + 0.35

    for i in range(len(centers) - 1):
        x0 = centers[i][2]
        x1 = centers[i + 1][1]
        ax.annotate(
            "",
            xy=(x1 - 0.02, 2.05),
            xytext=(x0 + 0.02, 2.05),
            arrowprops={"arrowstyle": "->", "lw": 1.4, "color": "#000000"},
        )

    ax.text(5, 3.6, "Tiny Transformer Forward Pipeline", ha="center", fontsize=13, fontweight="bold", color="black")
    ax.text(5, 0.55, "Causal masking ensures each position only attends to itself and past positions", ha="center", fontsize=9.5, color="black", style="italic")

    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_loss_curves(metrics_main: dict, path: Path) -> None:
    train = metrics_main["train_ce_per_epoch"]
    val = metrics_main["val_ce_per_epoch"]
    epochs = np.arange(1, len(train) + 1)

    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    ax.plot(epochs, train, marker="o", color="#1F77B4", label="Train CE", linewidth=2)
    ax.plot(epochs, val, marker="s", color="#D62728", label="Validation CE", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("Training & Validation Loss (Main Model)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=True)
    ax.set_xticks(epochs)

    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def save_ppl_curve(metrics_main: dict, path: Path) -> None:
    ppls = metrics_main["val_ppl_per_epoch"]
    epochs = np.arange(1, len(ppls) + 1)

    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    ax.plot(epochs, ppls, marker="o", color="#2CA02C", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Perplexity")
    ax.set_title("Validation Perplexity per Epoch")
    ax.grid(alpha=0.3)
    ax.set_xticks(epochs)
    for e, v in zip(epochs, ppls):
        ax.annotate(f"{v:.1f}", (e, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def save_ablation_comparison(metrics_main: dict, metrics_nopos: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    ax = axes[0]
    ax.plot(np.arange(1, len(metrics_main["val_ce_per_epoch"]) + 1),
            metrics_main["val_ce_per_epoch"], marker="o", color="#1F77B4",
            linewidth=2, label="With Pos. Enc. (Main)")
    ax.plot(np.arange(1, len(metrics_nopos["val_ce_per_epoch"]) + 1),
            metrics_nopos["val_ce_per_epoch"], marker="s", color="#FF7F0E",
            linewidth=2, label="No Pos. Enc. (Ablation)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Cross-Entropy")
    ax.set_title("Validation CE: Positional Encoding Ablation")
    ax.grid(alpha=0.3)
    ax.legend(frameon=True)

    ax = axes[1]
    ax.plot(np.arange(1, len(metrics_main["val_ppl_per_epoch"]) + 1),
            metrics_main["val_ppl_per_epoch"], marker="o", color="#1F77B4",
            linewidth=2, label="With Pos. Enc. (Main)")
    ax.plot(np.arange(1, len(metrics_nopos["val_ppl_per_epoch"]) + 1),
            metrics_nopos["val_ppl_per_epoch"], marker="s", color="#FF7F0E",
            linewidth=2, label="No Pos. Enc. (Ablation)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Perplexity")
    ax.set_title("Validation PPL: Positional Encoding Ablation")
    ax.grid(alpha=0.3)
    ax.legend(frameon=True)

    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def readable_labels(tokenizer: Tokenizer, ids: np.ndarray) -> List[str]:
    labels = []
    for tid in ids:
        tok = tokenizer.id_to_token(int(tid))
        if tok is None:
            labels.append("?")
            continue
        tok = tok.replace("\u0120", "_").replace("\u010a", "\\n")
        if len(tok) > 8:
            tok = tok[:8]
        labels.append(tok)
    return labels


def save_attention_grid(tokenizer: Tokenizer, path: Path) -> None:
    attn = np.load(ART_MAIN / "attention_snapshots" / "final.npy")  # (L, H, T, T)
    sample_ids = np.load(ART_MAIN / "attention_snapshots" / "sample_ids.npy")
    labels = readable_labels(tokenizer, sample_ids)
    L, H, T, _ = attn.shape

    fig, axes = plt.subplots(L, H, figsize=(3.2 * H, 3.2 * L))
    if L == 1:
        axes = np.array([axes])
    fig.suptitle("Attention Patterns Across All Layers and Heads (Final Epoch)", fontsize=14, fontweight="bold")

    for li in range(L):
        for hi in range(H):
            ax = axes[li, hi]
            im = ax.imshow(attn[li, hi], cmap="magma", aspect="auto", vmin=0, vmax=attn[li, hi].max())
            ax.set_title(f"Layer {li + 1}, Head {hi + 1}", fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
            if hi == 0:
                ax.set_ylabel("Query pos.", fontsize=9)
            if li == L - 1:
                ax.set_xlabel("Key pos.", fontsize=9)

    fig.subplots_adjust(right=0.92, top=0.92, hspace=0.25, wspace=0.12)
    cax = fig.add_axes([0.94, 0.12, 0.012, 0.76])
    fig.colorbar(im, cax=cax, label="Attention weight")

    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_attention_with_labels(tokenizer: Tokenizer, path: Path, layer: int, head: int) -> None:
    attn = np.load(ART_MAIN / "attention_snapshots" / "final.npy")  # (L, H, T, T)
    sample_ids = np.load(ART_MAIN / "attention_snapshots" / "sample_ids.npy")
    labels = readable_labels(tokenizer, sample_ids)

    A = attn[layer, head]

    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(A, cmap="magma", aspect="auto")
    fig.colorbar(im, ax=ax, label="Attention weight", shrink=0.8)
    ax.set_title(f"Detailed Attention Heatmap — Layer {layer + 1}, Head {head + 1}")
    ax.set_xlabel("Key positions (tokens)")
    ax.set_ylabel("Query positions (tokens)")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=6.5)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def save_attention_evolution(tokenizer: Tokenizer, path: Path, layer: int, head: int) -> None:
    snapshot_dir = ART_MAIN / "attention_snapshots"
    snaps = sorted(snapshot_dir.glob("epoch_*.npy"))
    if not snaps:
        return
    sample_ids = np.load(snapshot_dir / "sample_ids.npy")
    _ = readable_labels(tokenizer, sample_ids)

    fig, axes = plt.subplots(1, len(snaps), figsize=(4.2 * len(snaps), 4.3))
    if len(snaps) == 1:
        axes = [axes]
    fig.suptitle(f"Attention Evolution Across Training — Layer {layer + 1}, Head {head + 1}", fontsize=13, fontweight="bold")

    vmaxes = []
    mats = []
    for snap in snaps:
        arr = np.load(snap)[layer, head]
        mats.append(arr)
        vmaxes.append(arr.max())
    vmax = max(vmaxes)

    for i, (snap, mat) in enumerate(zip(snaps, mats)):
        ax = axes[i]
        ax.imshow(mat, cmap="magma", aspect="auto", vmin=0, vmax=vmax)
        epoch_label = snap.stem.replace("epoch_", "Epoch ")
        ax.set_title(epoch_label, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        if i == 0:
            ax.set_ylabel("Query pos.", fontsize=10)
        ax.set_xlabel("Key pos.", fontsize=10)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(path, dpi=220)
    plt.close(fig)


def save_epoch_time_plot(metrics_main: dict, path: Path) -> None:
    times = metrics_main["epoch_times"]
    epochs = np.arange(1, len(times) + 1)

    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.bar(epochs, times, color="#6A5ACD", edgecolor="#3F2E9E")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Seconds")
    ax.set_title(f"Per-Epoch Wall-Clock Time (Avg: {np.mean(times):.1f}s)")
    ax.set_xticks(epochs)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def write_sample_generations(tokenizer: Tokenizer) -> None:
    for src in [ART_MAIN, ART_NOPOS]:
        raw = (src / "sample_generation.txt").read_text(encoding="utf-8")
        tokens = raw.strip().split()
        clean = clean_bpe_tokens(tokens)
        (src / "sample_generation_clean.txt").write_text(clean, encoding="utf-8")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    metrics_main = load_json(ART_MAIN / "metrics.json")
    metrics_nopos = load_json(ART_NOPOS / "metrics.json")
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))

    save_architecture_figure(FIG_DIR / "architecture.png")
    save_loss_curves(metrics_main, FIG_DIR / "loss_curves.png")
    save_ppl_curve(metrics_main, FIG_DIR / "ppl_curve.png")
    save_ablation_comparison(metrics_main, metrics_nopos, FIG_DIR / "ablation_comparison.png")
    save_attention_grid(tokenizer, FIG_DIR / "attention_grid.png")
    save_attention_with_labels(tokenizer, FIG_DIR / "attention_detailed_L2H1.png", layer=1, head=0)
    save_attention_with_labels(tokenizer, FIG_DIR / "attention_detailed_L1H1.png", layer=0, head=0)
    save_attention_evolution(tokenizer, FIG_DIR / "attention_evolution.png", layer=1, head=0)
    save_epoch_time_plot(metrics_main, FIG_DIR / "epoch_times.png")
    write_sample_generations(tokenizer)

    print("All figures saved to:", FIG_DIR)


if __name__ == "__main__":
    main()
