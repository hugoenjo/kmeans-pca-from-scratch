"""Figures for the experiment. Every function saves one PNG."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, GREY = "#2a6fdb", "#e8833a", "#8a8a8a"


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def explained_variance(ratio, path):
    cumulative = np.cumsum(ratio)
    k = np.arange(1, len(ratio) + 1)
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.bar(k, ratio, color=BLUE, alpha=0.6, label="per component")
    ax.plot(k, cumulative, color=ORANGE, lw=2, label="cumulative")
    for level in (0.9, 0.95):
        n = int(np.searchsorted(cumulative, level) + 1)
        ax.axhline(level, color=GREY, ls=":", lw=1)
        ax.annotate(f"{level:.0%} with {n} components", (n, level), xytext=(n + 3, level - 0.08),
                    arrowprops={"arrowstyle": "->", "color": GREY})
    ax.set(xlabel="principal component", ylabel="fraction of variance",
           title="Digits: how much variance each component keeps")
    ax.legend(loc="center right")
    ax.grid(alpha=0.3)
    _save(fig, path)


def projection_2d(z, labels, path):
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    scatter = ax.scatter(z[:, 0], z[:, 1], c=labels, cmap="tab10", s=8, alpha=0.8)
    for digit in range(10):
        cx, cy = np.median(z[labels == digit], axis=0)
        ax.text(cx, cy, str(digit), fontsize=15, weight="bold", ha="center", va="center",
                bbox={"boxstyle": "circle", "fc": "white", "alpha": 0.8, "lw": 0})
    ax.set(xlabel="PC 1", ylabel="PC 2", title="Digits projected on the first two components")
    fig.colorbar(scatter, ax=ax, ticks=range(10), label="true digit")
    _save(fig, path)


def reconstructions(originals, recon_by_k, path):
    """originals: (n, 64); recon_by_k: dict k -> (n, 64)."""
    rows = [("original", originals)] + [(f"{k} PCs", r) for k, r in recon_by_k.items()]
    n = len(originals)
    fig, axes = plt.subplots(len(rows), n, figsize=(n * 0.9, len(rows) * 0.95))
    for r, (title, images) in enumerate(rows):
        for c in range(n):
            ax = axes[r, c]
            ax.imshow(images[c].reshape(8, 8), cmap="gray_r", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[r, 0].set_ylabel(title, rotation=0, ha="right", va="center", fontsize=9)
    fig.suptitle("Reconstructing digits from k principal components", fontsize=11)
    _save(fig, path)


def choosing_k(ks, inertias, silhouettes, path):
    fig, ax1 = plt.subplots(figsize=(6.4, 4))
    ax1.plot(ks, inertias, "o-", color=BLUE)
    ax1.set_xlabel("number of clusters k")
    ax1.set_ylabel("inertia (lower is tighter)", color=BLUE)
    ax2 = ax1.twinx()
    ax2.plot(ks, silhouettes, "s--", color=ORANGE)
    ax2.set_ylabel("silhouette (higher is better)", color=ORANGE)
    ax1.axvline(10, color=GREY, ls=":", lw=1)
    ax1.set_title("Choosing k on digits (there are 10 real classes)")
    ax1.grid(alpha=0.3)
    _save(fig, path)


def centroids(centers, names, path):
    fig, axes = plt.subplots(1, len(centers), figsize=(len(centers) * 0.95, 1.4))
    for ax, center, name in zip(axes, centers, names):
        ax.imshow(center.reshape(8, 8), cmap="gray_r", vmin=0, vmax=1)
        ax.set_title(name, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("K-means centroids (k = 10), labelled with their most common digit", fontsize=10)
    _save(fig, path)


def init_comparison(results, path):
    """results: dict init -> {'inertia': [...], 'iterations': [...]}."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    names = list(results)
    colors = [BLUE, ORANGE]
    for ax, key, label in zip(axes, ("inertia", "iterations"),
                              ("final inertia", "iterations to converge")):
        parts = ax.boxplot([results[n][key] for n in names], patch_artist=True)
        ax.set_xticks([1, 2], names)
        for patch, color in zip(parts["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.5)
        ax.set_title(label)
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle("25-blob grid: k-means++ vs. random initialization (50 single runs each)", fontsize=11)
    _save(fig, path)


def quantization(original, images, path):
    """images: dict n_colors -> image."""
    panels = [("original", original)] + [(f"{k} colours", im) for k, im in images.items()]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 2.8))
    for ax, (title, im) in zip(axes, panels):
        ax.imshow(np.clip(im, 0, 1))
        ax.set_title(title)
        ax.axis("off")
    _save(fig, path)
