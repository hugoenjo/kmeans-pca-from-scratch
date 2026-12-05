"""K-means clustering with k-means++ initialization (Lloyd's algorithm).

K-means minimizes the inertia, the sum of squared distances from each point to
its nearest centroid. Lloyd's algorithm alternates two steps that can each only
lower the inertia, so it always converges, but only to a local minimum: hence
the careful k-means++ start (Arthur & Vassilvitskii, 2007) and several restarts.
"""

import numpy as np


def squared_distances(x, centers):
    """All squared Euclidean distances, using ||a − b||² = ||a||² − 2a·b + ||b||²."""
    d = (np.sum(x**2, axis=1)[:, None] - 2 * x @ centers.T
         + np.sum(centers**2, axis=1)[None, :])
    return np.maximum(d, 0.0)            # tiny negatives from rounding


def kmeans_plus_plus(x, k, rng):
    """Pick the first centre uniformly, then each next one with probability
    proportional to its squared distance from the nearest centre chosen so far."""
    n = len(x)
    centers = np.empty((k, x.shape[1]))
    centers[0] = x[rng.integers(n)]
    closest = squared_distances(x, centers[:1])[:, 0]
    for i in range(1, k):
        total = closest.sum()
        idx = rng.choice(n, p=closest / total) if total > 0 else rng.integers(n)
        centers[i] = x[idx]
        closest = np.minimum(closest, squared_distances(x, centers[i:i + 1])[:, 0])
    return centers


def random_init(x, k, rng):
    """Baseline: k distinct data points chosen uniformly at random."""
    return x[rng.choice(len(x), k, replace=False)].copy()


INITS = {"k-means++": kmeans_plus_plus, "random": random_init}


class KMeans:
    def __init__(self, n_clusters=8, init="k-means++", n_init=10, max_iter=300,
                 tol=1e-6, random_state=None):
        if init not in INITS:
            raise ValueError(f"init must be one of {sorted(INITS)}")
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, x):
        x = np.asarray(x, dtype=float)
        if len(x) < self.n_clusters:
            raise ValueError("need at least n_clusters samples")
        rng = np.random.default_rng(self.random_state)
        best = None
        for _ in range(self.n_init):
            run = self._single_run(x, rng)
            if best is None or run["inertia"] < best["inertia"]:
                best = run
        self.cluster_centers_ = best["centers"]
        self.labels_ = best["labels"]
        self.inertia_ = best["inertia"]
        self.n_iter_ = best["n_iter"]
        self.inertia_history_ = best["history"]
        return self

    def _single_run(self, x, rng):
        centers = INITS[self.init](x, self.n_clusters, rng)
        history = []
        for it in range(1, self.max_iter + 1):
            # Assignment step: each point joins its nearest centre.
            dist = squared_distances(x, centers)
            labels = np.argmin(dist, axis=1)
            history.append(float(dist[np.arange(len(x)), labels].sum()))

            # Update step: each centre moves to the mean of its points.
            new_centers = np.empty_like(centers)
            counts = np.bincount(labels, minlength=self.n_clusters)
            for j in range(self.n_clusters):
                if counts[j] > 0:
                    new_centers[j] = x[labels == j].mean(axis=0)
                else:
                    # Empty cluster: restart it at the point worst served so far.
                    far = np.argmax(dist[np.arange(len(x)), labels])
                    new_centers[j] = x[far]
                    dist[far] = 0.0
            shift = np.sum((new_centers - centers) ** 2)
            centers = new_centers
            if shift <= self.tol:
                break

        dist = squared_distances(x, centers)
        labels = np.argmin(dist, axis=1)
        inertia = float(dist[np.arange(len(x)), labels].sum())
        history.append(inertia)
        return {"centers": centers, "labels": labels, "inertia": inertia,
                "n_iter": it, "history": history}

    def predict(self, x):
        return np.argmin(squared_distances(np.asarray(x, dtype=float), self.cluster_centers_), axis=1)

    def fit_predict(self, x):
        return self.fit(x).labels_
