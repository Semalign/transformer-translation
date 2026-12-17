"""Presentation-quality figures: loss curves and labelled attention heatmaps."""
from pathlib import Path
from typing import List, Optional

import matplotlib

matplotlib.use("Agg")  # works on servers and in Colab without a display
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, GREY = "#1f5fa8", "#e8710a", "#9aa0a6"
plt.rcParams.update({"font.size": 11, "axes.titlesize": 14, "axes.titleweight": "bold", "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 120, "savefig.bbox": "tight"})


def plot_loss_curves(history: List[dict], path: str, title: str = "Training and validation loss") -> None:
    """Training and validation loss on the SAME chart; the best epoch is marked."""
    epochs = [h["epoch"] for h in history]
    train, val = [h["train_loss"] for h in history], [h["val_loss"] for h in history]
    best = int(np.argmin(val))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train, "-o", color=BLUE, lw=2, ms=5, label="Training loss")
    ax.plot(epochs, val, "-s", color=ORANGE, lw=2, ms=5, label="Validation loss")
    ax.axvline(epochs[best], color=GREY, ls="--", lw=1)
    ax.scatter([epochs[best]], [val[best]], s=160, marker="*", color="gold", edgecolor="black", zorder=5,
               label=f"Best validation (epoch {epochs[best]}, loss {val[best]:.2f})")
    ax.set(xlabel="Epoch", ylabel="Cross-entropy loss (per token)", title=title)
    ax.set_xticks(epochs if len(epochs) <= 20 else ax.get_xticks())
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.savefig(path)
    plt.close(fig)


def _draw_heatmap(ax, weights: np.ndarray, x_labels: List[str], y_labels: List[str], cmap: str = "Blues",
                  annotate: bool = True, mask_future: bool = False):
    im = ax.imshow(weights, cmap=cmap, vmin=0.0, vmax=max(float(weights.max()), 1e-6), aspect="auto")
    ax.set_xticks(range(len(x_labels)), x_labels, rotation=45, ha="right")
    ax.set_yticks(range(len(y_labels)), y_labels)
    if mask_future:  # grey hatched overlay on the blocked (future) cells
        future = np.triu(np.ones_like(weights, dtype=bool), k=1)
        ax.imshow(np.ma.masked_where(~future, np.ones_like(weights)), cmap="Greys", vmin=0, vmax=2, alpha=0.35,
                  aspect="auto")
        for i, j in zip(*np.where(future)):
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="///", edgecolor="#bbbbbb", lw=0))
    if annotate and weights.size <= 400:
        for i in range(weights.shape[0]):
            for j in range(weights.shape[1]):
                if mask_future and j > i:
                    continue
                v = weights[i, j]
                if v >= 0.05:
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if v > 0.55 * weights.max() else "black")
    return im


def plot_attention_heatmap(weights, x_labels: List[str], y_labels: List[str], title: str, xlabel: str, ylabel: str,
                           path: str, mask_future: bool = False, subtitle: Optional[str] = None) -> None:
    weights = np.asarray(weights)
    size = max(6.0, 0.55 * max(len(x_labels), len(y_labels)) + 3)
    fig, ax = plt.subplots(figsize=(size + 1, size))
    im = _draw_heatmap(ax, weights, x_labels, y_labels, mask_future=mask_future)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.set_title(title, pad=16 if subtitle else 10)
    if subtitle:
        ax.text(0.5, 1.01, subtitle, transform=ax.transAxes, ha="center", va="bottom", fontsize=10, color="#555555")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Attention weight")
    if mask_future:
        ax.text(0.98, 0.97, "hatched = future tokens\n(blocked by causal mask)", transform=ax.transAxes, ha="right",
                va="top", fontsize=9, bbox=dict(boxstyle="round", fc="white", ec=GREY))
    fig.savefig(path)
    plt.close(fig)


def plot_all_heads(weights, x_labels: List[str], y_labels: List[str], title: str, xlabel: str, ylabel: str,
                   path: str) -> None:
    """Grid with one small heatmap per attention head (bonus figure showing head specialisation)."""
    weights = np.asarray(weights)
    n_heads = weights.shape[0]
    cols = 4 if n_heads > 4 else n_heads
    rows = int(np.ceil(n_heads / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.0 * rows), squeeze=False)
    for h in range(rows * cols):
        ax = axes[h // cols][h % cols]
        if h >= n_heads:
            ax.axis("off")
            continue
        _draw_heatmap(ax, weights[h], x_labels, y_labels, annotate=False)
        ax.set_title(f"Head {h}", fontsize=11)
        ax.tick_params(labelsize=7)
    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.supxlabel(xlabel)
    fig.supylabel(ylabel)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
