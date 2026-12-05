"""Run every experiment, then save results/metrics.json and the figures.

    PYTHONPATH=src python -m unsupervised.experiment

The digit labels are never used for fitting: only to judge the clusters afterwards.
"""

import json
import time
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans as SkKMeans
from sklearn.decomposition import PCA as SkPCA

from . import plots
from .data import digits, photo
from .kmeans import KMeans
from .metrics import adjusted_rand_index, cluster_accuracy, contingency_matrix, silhouette_score
from .pca import PCA

SEED = 42
RESULTS = Path("results")
FIGURES = RESULTS / "figures"


def timed(fn):
    start = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - start


def pca_experiments(x, y, metrics):
    pca = PCA().fit(x)
    ratio = pca.explained_variance_ratio_
    cumulative = np.cumsum(ratio)
    plots.explained_variance(ratio, FIGURES / "explained_variance.png")
    plots.projection_2d(PCA(2).fit_transform(x), y, FIGURES / "pca_2d.png")

    sample = x[[np.flatnonzero(y == d)[0] for d in range(10)]]
    recon, errors = {}, {}
    for k in (2, 5, 10, 20, 40):
        p = PCA(k).fit(x)
        recon[k] = p.inverse_transform(p.transform(sample))
        errors[str(k)] = float(np.mean((p.inverse_transform(p.transform(x)) - x) ** 2))
    plots.reconstructions(sample, recon, FIGURES / "reconstructions.png")

    sk = SkPCA(svd_solver="full").fit(x)
    metrics["pca"] = {
        "components_for_90pct": int(np.searchsorted(cumulative, 0.9) + 1),
        "components_for_95pct": int(np.searchsorted(cumulative, 0.95) + 1),
        "first_two_components_variance": float(cumulative[1]),
        "reconstruction_mse": errors,
        "max_abs_diff_vs_sklearn_variance_ratio":
            float(np.max(np.abs(ratio - sk.explained_variance_ratio_))),
    }
    print(f"PCA: {metrics['pca']['components_for_90pct']} components keep 90 % of the variance")


def choose_k(x, metrics):
    ks = list(range(2, 16))
    inertias, silhouettes = [], []
    for k in ks:
        model = KMeans(k, n_init=10, random_state=SEED).fit(x)
        inertias.append(model.inertia_)
        silhouettes.append(silhouette_score(x, model.labels_))
    plots.choosing_k(ks, inertias, silhouettes, FIGURES / "choosing_k.png")
    metrics["choosing_k"] = {str(k): {"inertia": i, "silhouette": s}
                             for k, i, s in zip(ks, inertias, silhouettes)}
    best = ks[int(np.argmax(silhouettes))]
    metrics["best_k_by_silhouette"] = best
    print(f"best k by silhouette: {best}")


def compare_with_sklearn(x, y, metrics):
    """Same k = 10 clustering, 10 seeds, from scratch vs. scikit-learn."""
    rows = {"from_scratch": [], "sklearn": []}
    for s in range(10):
        ours, t1 = timed(lambda: KMeans(10, n_init=10, random_state=s).fit(x))
        theirs, t2 = timed(lambda: SkKMeans(10, n_init=10, random_state=s).fit(x))
        for name, model, t in (("from_scratch", ours, t1), ("sklearn", theirs, t2)):
            rows[name].append({"inertia": model.inertia_,
                               "ari": adjusted_rand_index(y, model.labels_),
                               "accuracy": cluster_accuracy(y, model.labels_),
                               "seconds": t})
    summary = {}
    for name, runs in rows.items():
        summary[name] = {key: {"mean": float(np.mean([r[key] for r in runs])),
                               "std": float(np.std([r[key] for r in runs]))}
                         for key in runs[0]}
        s = summary[name]
        print(f"{name:13s} inertia {s['inertia']['mean']:.1f}  ARI {s['ari']['mean']:.3f}"
              f"  acc {s['accuracy']['mean']:.3f}  {s['seconds']['mean'] * 1000:.0f} ms")
    metrics["kmeans_k10_vs_sklearn_10_seeds"] = summary

    model = KMeans(10, n_init=10, random_state=SEED).fit(x)
    table = contingency_matrix(y, model.labels_)
    majority = table.argmax(axis=0)
    order = np.argsort(majority)
    plots.centroids(model.cluster_centers_[order], [str(d) for d in majority[order]],
                    FIGURES / "centroids.png")
    # Which digits share a cluster? (digits that are never the majority anywhere)
    metrics["kmeans_k10_majority_digits"] = sorted(int(d) for d in majority)
    metrics["kmeans_k10_digits_without_own_cluster"] = sorted(
        set(range(10)) - {int(d) for d in majority})


def grid_blobs(seed=SEED, side=5, n=40):
    """25 tight, well separated blobs on a 5 × 5 grid: an easy problem with many
    local minima, where a bad start leaves two centres in one blob."""
    rng = np.random.default_rng(seed)
    centers = np.array([(i, j) for i in range(side) for j in range(side)], dtype=float) * 4
    return np.repeat(centers, n, axis=0) + rng.normal(scale=0.5, size=(side * side * n, 2))


def init_comparison(x, metrics):
    datasets = {"digits (k = 10)": (x, 10), "25-blob grid (k = 25)": (grid_blobs(), 25)}
    summary, plotted = {}, {}
    for name, (data, k) in datasets.items():
        results = {}
        for init in ("k-means++", "random"):
            runs = [KMeans(k, init=init, n_init=1, random_state=s).fit(data) for s in range(50)]
            results[init] = {"inertia": [m.inertia_ for m in runs],
                             "iterations": [m.n_iter_ for m in runs]}
        best = min(min(r["inertia"]) for r in results.values())
        summary[name] = {
            init: {"mean_inertia": float(np.mean(r["inertia"])),
                   "worst_inertia": float(np.max(r["inertia"])),
                   "runs_within_1pct_of_best": int(sum(i <= best * 1.01 for i in r["inertia"])),
                   "mean_iterations": float(np.mean(r["iterations"]))}
            for init, r in results.items()}
        if k == 25:
            plotted = results
        for init, r in summary[name].items():
            print(f"{name:22s} {init:10s} mean inertia {r['mean_inertia']:.1f}"
                  f"  within 1 % of best {r['runs_within_1pct_of_best']}/50"
                  f"  iterations {r['mean_iterations']:.1f}")
    plots.init_comparison(plotted, FIGURES / "init_comparison.png")
    metrics["init_comparison_50_runs"] = summary


def pca_then_kmeans(x, y, metrics):
    """Cluster in a PCA space of k dimensions; averaged over 5 seeds because a
    single k-means run can land in a different local minimum."""
    rows = {}
    for k in (2, 5, 10, 20, 30, 64):
        z = PCA(k).fit_transform(x) if k < x.shape[1] else x
        aris, secs = [], []
        for s in range(5):
            model, seconds = timed(lambda: KMeans(10, n_init=10, random_state=s).fit(z))
            aris.append(adjusted_rand_index(y, model.labels_))
            secs.append(seconds)
        rows[str(k)] = {"ari_mean": float(np.mean(aris)), "ari_std": float(np.std(aris)),
                        "seconds": float(np.mean(secs))}
        print(f"PCA {k:2d} -> k-means: ARI {np.mean(aris):.3f} ± {np.std(aris):.3f}"
              f"  {np.mean(secs) * 1000:.0f} ms")
    metrics["pca_then_kmeans_5_seeds"] = rows


def colour_quantization(metrics):
    image = photo("china.jpg")
    pixels = image.reshape(-1, 3)
    rng = np.random.default_rng(SEED)
    sample = pixels[rng.choice(len(pixels), 10_000, replace=False)]   # fit on a sample
    images, errors = {}, {}
    for k in (4, 8, 16, 32):
        model = KMeans(k, n_init=3, random_state=SEED).fit(sample)
        images[k] = model.cluster_centers_[model.predict(pixels)].reshape(image.shape)
        errors[str(k)] = float(np.mean((images[k] - image) ** 2))
    plots.quantization(image, images, FIGURES / "colour_quantization.png")
    metrics["colour_quantization_mse"] = errors


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    x, y = digits()
    metrics = {"seed": SEED, "dataset": "digits (1,797 images, 8x8 = 64 features)"}
    pca_experiments(x, y, metrics)
    choose_k(x, metrics)
    compare_with_sklearn(x, y, metrics)
    init_comparison(x, metrics)
    pca_then_kmeans(x, y, metrics)
    colour_quantization(metrics)
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"saved {RESULTS / 'metrics.json'} and figures in {FIGURES}")


if __name__ == "__main__":
    main()
