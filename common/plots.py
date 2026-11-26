"""Matplotlib helpers. Every figure is saved at >= 2160 px wide so it stays sharp on Medium."""

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from common.paths import FIGURES  # noqa: E402

MIN_WIDTH_PX = 2160


def save(fig, name) -> Path:
    """name: file name inside results/figures/, or an absolute Path."""
    path = FIGURES / name
    width_in = fig.get_size_inches()[0]
    fig.savefig(path, dpi=max(150, math.ceil(MIN_WIDTH_PX / width_in)), bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")
    return path


def _to_hwc(img: torch.Tensor):
    img = img.detach().float().cpu().clamp(0, 1)
    return img[0].numpy() if img.shape[0] == 1 else img.permute(1, 2, 0).numpy()


def image_rows(rows, name, row_labels=None, col_titles=None, cell=1.2, label_size=9):
    """rows: list of (n,C,H,W) tensors in [0,1], one per figure row (same n)."""
    nr, nc = len(rows), rows[0].shape[0]
    fig, axes = plt.subplots(nr, nc, figsize=(cell * nc + (1.6 if row_labels else 0), cell * nr), squeeze=False)
    for r, batch in enumerate(rows):
        for c in range(nc):
            ax = axes[r, c]
            ax.imshow(_to_hwc(batch[c]), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0 and col_titles:
                ax.set_title(col_titles[c], fontsize=label_size)
        if row_labels:
            axes[r, 0].set_ylabel(row_labels[r], rotation=0, ha="right", va="center", fontsize=label_size)
    fig.tight_layout()
    return save(fig, name)


def image_grid(images, name, nrow=8, titles=None, cell=1.2):
    """images: (N,C,H,W) in [0,1] laid out nrow wide."""
    n = images.shape[0]
    rows = math.ceil(n / nrow)
    fig, axes = plt.subplots(rows, nrow, figsize=(cell * nrow, cell * rows), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < n:
            ax.imshow(_to_hwc(images[i]), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            if titles:
                ax.set_title(titles[i], fontsize=8)
    fig.tight_layout()
    return save(fig, name)


def line_plot(series: dict, name, xlabel="epoch", ylabel="loss", title=None, logy=False, xs=None):
    """series: {label: list_of_values}."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, ys in series.items():
        ax.plot(xs or range(1, len(ys) + 1), ys, marker="o" if len(ys) <= 25 else None, markersize=3, label=label)
    ax.set_xlabel(xlabel), ax.set_ylabel(ylabel)
    if logy:
        ax.set_yscale("log")
    if title:
        ax.set_title(title)
    ax.grid(alpha=0.3)
    if len(series) > 1:
        ax.legend()
    fig.tight_layout()
    return save(fig, name)


def confusion_matrix_plot(cm: torch.Tensor, class_names, name, title):
    cm = cm.cpu().float()
    norm = cm / cm.sum(1, keepdim=True).clamp(min=1)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("predicted"), ax.set_ylabel("true"), ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                int(cm[i, j]),
                ha="center",
                va="center",
                fontsize=8,
                color="white" if norm[i, j] > 0.5 else "black",
            )
    fig.colorbar(im, fraction=0.046, pad=0.04, label="row-normalised")
    fig.tight_layout()
    return save(fig, name)
