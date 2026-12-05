"""Clustering metrics, implemented with NumPy."""

import numpy as np

from .kmeans import squared_distances


def silhouette_score(x, labels):
    """Mean over points of (b − a) / max(a, b), where a is the mean distance to
    the point's own cluster and b the mean distance to the nearest other cluster.
    Ranges from −1 (wrong cluster) to 1 (tight, well separated clusters)."""
    x = np.asarray(x, dtype=float)
    labels = np.asarray(labels)
    clusters = np.unique(labels)
    if not 2 <= len(clusters) <= len(x) - 1:
        raise ValueError("silhouette needs between 2 and n_samples - 1 clusters")
    dist = np.sqrt(squared_distances(x, x))
    one_hot = (labels[:, None] == clusters[None, :]).astype(float)
    sizes = one_hot.sum(axis=0)
    sums = dist @ one_hot                               # (n, n_clusters) distance sums
    own = np.argmax(one_hot, axis=1)
    own_size = sizes[own]

    a = sums[np.arange(len(x)), own] / np.maximum(own_size - 1, 1)
    mean_other = sums / sizes
    mean_other[np.arange(len(x)), own] = np.inf
    b = mean_other.min(axis=1)
    s = (b - a) / np.maximum(a, b)
    s[own_size == 1] = 0.0                              # convention for singletons
    return float(s.mean())


def contingency_matrix(labels_true, labels_pred):
    _, t = np.unique(labels_true, return_inverse=True)
    _, p = np.unique(labels_pred, return_inverse=True)
    matrix = np.zeros((t.max() + 1, p.max() + 1), dtype=np.int64)
    np.add.at(matrix, (t, p), 1)
    return matrix


def adjusted_rand_index(labels_true, labels_pred):
    """Agreement between two partitions over all pairs of points, corrected for
    chance: 1 = identical (up to renaming), about 0 = random."""
    m = contingency_matrix(labels_true, labels_pred)

    def pairs(v):
        return np.sum(v * (v - 1)) / 2

    n = m.sum()
    index = pairs(m)
    rows, cols = pairs(m.sum(axis=1)), pairs(m.sum(axis=0))
    expected = rows * cols / (n * (n - 1) / 2)
    maximum = (rows + cols) / 2
    if maximum == expected:
        return 1.0
    return float((index - expected) / (maximum - expected))


def cluster_accuracy(labels_true, labels_pred):
    """Accuracy after naming every cluster after its most common true label."""
    m = contingency_matrix(labels_true, labels_pred)
    return float(m.max(axis=0).sum() / m.sum())
